//! The thread that owns the GPU: loads the model for the first request, serves the jobs one at a time
//! on one decoder and one [`Session`] (prefix reuse, checkpoints, parked sequences), and frees the card
//! after `idle` without a request.
//!
//! After a GPU error the thread unloads and refuses every later request: a lost device usually means
//! an amdgpu reset, and the workload must not be repeated blindly from a desktop session.

use crate::rounds::write_rounds;
use crate::tower::{self, Tower, VisionOptions};
use crate::worker::{Failure, GenStats, Job};
use engine::decode::Decoder;
use engine::sample::{Mt19937, SampleParams};
use engine::spec::{self, Session};
use gpu::Gpu;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

pub struct Options {
    /// 65536, 131072 or 262144 (tiered K/V cache).
    pub ctx: u32,
    /// Q8_0 K/V cells (the serving format at 131072) instead of F16.
    pub kv_q8: bool,
    /// MTP drafts per round (0 = no speculation) and the margin gate of the second draft.
    pub depth: spec::Depth,
    /// Suffix drafts (TODO C3 / C4); `None` = off.
    pub suffix: Option<spec::suffix::SuffixPolicy>,
    /// Static draft-head shortlist size (0 = full head) on top of a ring of 8,192 recent tokens.
    pub shortlist: usize,
    /// Free the card after this long without a request (`None` = keep the model loaded).
    pub idle: Option<Duration>,
    /// Bytes that must stay free in each heap on top of the weights when loading.
    pub reserve: u64,
    /// Append one JSON line per generation round to this file (TODO B6); `None` = off.
    pub round_log: Option<std::path::PathBuf>,
    /// Image input (TODO V7): the mmproj file; `None` = text only, nothing of vision is built.
    pub vision: Option<VisionOptions>,
}

impl Options {
    /// The measured serving configuration (TODO 6.6 / 7.7): 131072 cells in Q8_0, depth 2 with the
    /// margin gate 0.5 / 1, shortlist 40,960.
    pub fn serving() -> Options {
        Options {
            ctx: 131072,
            kv_q8: true,
            depth: spec::Depth::SERVING,
            suffix: None,
            shortlist: 40960,
            idle: None,
            reserve: 1 << 30,
            round_log: None,
            vision: None,
        }
    }
}

/// The session a request runs on, and its checkpoint / parking settings (`cold` unused when
/// `cache_prompt`).
fn session_for<'a>(
    sess: &'a mut Session,
    dec: &mut Decoder,
    cache_prompt: bool,
    cold: &'a mut Session,
    cold_parked: &mut bool,
    cold_park_s: &mut f64,
) -> (&'a mut Session, usize, usize, usize) {
    if cache_prompt {
        return (
            sess,
            spec::Config::CKPT_EVERY,
            spec::Config::CKPT_GEN,
            spec::Config::PARK,
        );
    }
    // This request resets the decoder: park the live sequence first so a later
    // cache_prompt:true request resumes it instead of re-prefilling (SWAP_MIN gate inside).
    let t = Instant::now();
    *cold_parked = sess.park_live(dec, spec::Config::PARK);
    *cold_park_s = t.elapsed().as_secs_f64();
    sess.clear();
    // a cold session: no checkpoints, no parking
    (cold, 0, 0, 0)
}

/// What the sink reports of `g`: `parked` / `park_s` are the cache_prompt reset's.
#[allow(clippy::too_many_arguments)]
fn gen_stats(
    g: &spec::Generated,
    req: &crate::worker::GenRequest,
    load_s: f64,
    t_req: Instant,
    image_encoded: usize,
    image_s: f64,
    parked: bool,
    park_s: f64,
) -> GenStats {
    let s = &g.stats;
    GenStats {
        prompt_n: req.prompt.len() - s.reused,
        cache_n: s.reused,
        prompt_s: s.prompt_s,
        predicted_n: g.tokens.len(),
        predicted_s: s.gen_s,
        draft_n: s.drafted,
        draft_n_accepted: s.accepted,
        eog: g.eog,
        load_s,
        first_s: s.first_s,
        total_s: t_req.elapsed().as_secs_f64(),
        round_ms: s.round_s.iter().map(|x| x * 1e3).collect(),
        host_us: s.host.per_round_us(s.gen_s, s.rounds + s.plain_steps),
        short_miss: s.short_miss,
        image_n: req.images.len(),
        image_encoded,
        image_s,
        parked: s.parked || parked,
        unparked: s.unparked,
        swap_s: s.swap_s + park_s,
    }
}

fn failure(e: gpu::Error) -> Failure {
    match e {
        gpu::Error::OutOfBudget { .. } => Failure::Unavailable(format!("cannot load: {e}")),
        e => Failure::Internal(e.to_string()),
    }
}

/// Serves `rx` until every sender is gone. `eog` = the end-of-generation tokens, `special` = the
/// control tokens for the draft shortlist, `loaded` mirrors whether the model sits in VRAM.
pub fn run(
    rx: Receiver<Job>,
    w: Arc<model::Weights>,
    eog: Vec<u32>,
    special: Vec<u32>,
    opt: Options,
    loaded: Arc<AtomicBool>,
) {
    let mut broken: Option<String> = None;
    while let Ok(job) = rx.recv() {
        if let Some(why) = &broken {
            job.sink.finish(Err(Failure::Unavailable(format!(
                "the engine stopped after a GPU error ({why}); check the kernel log and restart the server"
            ))));
            continue;
        }
        if job.cancel.load(Ordering::Relaxed) {
            job.sink.finish(Ok(GenStats::default()));
            continue;
        }
        let mut next = Some(job);
        let r = serve(&rx, &mut next, &w, &eog, &special, &opt, &loaded);
        loaded.store(false, Ordering::Relaxed);
        if let Err(e) = r {
            eprintln!("engine: {e:?}");
            if let Failure::Internal(m) = &e {
                broken = Some(m.clone());
            }
            if let Some(j) = next.take() {
                j.sink.finish(Err(e));
            }
        }
    }
}

/// Loads, serves `next` and what follows, unloads. `Err` = a failure of the job still in `next`
/// (loading) — failures of a generation are reported to their job and returned as well.
fn serve(
    rx: &Receiver<Job>,
    next: &mut Option<Job>,
    w: &Arc<model::Weights>,
    eog: &[u32],
    special: &[u32],
    opt: &Options,
    loaded: &AtomicBool,
) -> Result<(), Failure> {
    let t_load = Instant::now();
    let g = Gpu::new().map_err(failure)?;
    let (dw, _) = engine::weights::load(&g, &w.model, opt.reserve).map_err(failure)?;
    let mut dec = match Decoder::with_vision(
        &g,
        &dw,
        opt.ctx,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        opt.kv_q8,
        engine::attn::kv_hot(opt.ctx, opt.kv_q8),
        opt.vision.is_some(),
    ) {
        Ok(d) => d,
        Err(e) => {
            dw.free(&g);
            return Err(failure(e));
        }
    };
    // Everything the decoder ever allocates on the device is allocated here, under the budget check:
    // the prefill scratch too, which otherwise comes with the first long prompt.
    let mut result = dec.prefill_alloc().map_err(failure);
    if result.is_ok() && opt.depth.drafts() > 0 && opt.shortlist > special.len() {
        let ids = spec::draft_vocab(special, opt.shortlist - special.len());
        result = dec.set_shortlist(&ids, 8192).map_err(failure);
    }
    // the tower's scratch is the prefill scratch: after it exists
    let mut tower: Option<Tower> = None;
    if let (Ok(()), Some(v)) = (&result, &opt.vision) {
        match Tower::load(&g, &dec, v) {
            Ok(t) => tower = Some(t),
            Err(e) => result = Err(e),
        }
    }
    let mut sess = Session::default();
    let mut load_s = t_load.elapsed().as_secs_f64();
    // TODO B6: a log that cannot be opened is reported, not fatal
    let mut round_log = opt.round_log.as_deref().and_then(crate::rounds::open);
    // While the model sits in VRAM the n-gram table stays in RAM: a row that memory pressure evicted
    // costs 0.4–1.0 ms per token (TODO L7). On its own thread: a cold table is 11.5 GB of reads.
    let mut pin = None;
    if result.is_ok() {
        loaded.store(true, Ordering::Relaxed);
        eprintln!("engine: model loaded in {load_s:.2} s");
        // TODO B9: what the load allocated, per buffer class and heap, against the heap budgets
        for l in dec.memory_report(&dw).lines() {
            eprintln!("engine: {l}");
        }
        let w = w.clone();
        pin = Some(std::thread::spawn(move || {
            let t = Instant::now();
            let r = w.model.lock(&w.ple_table.t);
            match &r {
                Ok(()) => eprintln!(
                    "engine: n-gram table locked in RAM after {:.1} s",
                    t.elapsed().as_secs_f64()
                ),
                Err(e) => eprintln!(
                    "engine: n-gram table not locked ({e}); raise LimitMEMLOCK for this service"
                ),
            }
            r.is_ok()
        }));
    }
    while result.is_ok() {
        let job = match next.take() {
            Some(j) => j,
            None => match opt.idle {
                Some(d) => match rx.recv_timeout(d) {
                    Ok(j) => j,
                    Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => break,
                },
                None => match rx.recv() {
                    Ok(j) => j,
                    Err(_) => break,
                },
            },
        };
        let Job {
            req,
            mut sink,
            cancel,
        } = job;
        if cancel.load(Ordering::Relaxed) {
            sink.finish(Ok(GenStats::default()));
            continue;
        }
        let seed = req.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.subsec_nanos() ^ d.as_secs() as u32)
        });
        let mut rng = Mt19937::new(seed);
        let t_req = std::time::Instant::now();
        // A cold request takes over the decoder. Older parked conversations
        // still own their host buffers and can be resumed by later requests.
        let mut cold = Session::default();
        let (mut cold_parked, mut cold_park_s) = (false, 0.0);
        let (session, ckpt_every, ckpt_gen, park) = session_for(
            &mut sess,
            &mut dec,
            req.cache_prompt,
            &mut cold,
            &mut cold_parked,
            &mut cold_park_s,
        );
        // images: embeddings from the tower (or its cache) before the prompt is fed
        let (rows, image_encoded, image_s) = match (&mut tower, req.images.is_empty()) {
            (_, true) => (Vec::new(), 0, 0.0),
            (Some(t), false) => match t.rows(&g, &mut dec, &req.images) {
                Ok(r) => r,
                Err(e) => {
                    let f = Failure::Internal(e.to_string());
                    sink.finish(Err(f.clone()));
                    result = Err(f);
                    break;
                }
            },
            (None, false) => {
                sink.finish(Err(Failure::Unavailable(
                    "the engine runs without a vision tower".into(),
                )));
                continue;
            }
        };
        let cells = tower::cells(&req.images, &rows);
        let params = SampleParams {
            temp: req.sampling.temp,
            top_k: req.sampling.top_k,
            top_p: req.sampling.top_p,
            min_p: req.sampling.min_p,
            repeat: req.sampling.repeat,
            freq: req.sampling.freq,
            present: req.sampling.present,
            n_hist: req.sampling.last_n.min(engine::sample::MAX_HIST as u32),
            ..SampleParams::bench()
        };
        let mut run = |prompt: &[u32], n: usize, on_tokens: &mut dyn FnMut(&[u32]) -> bool| {
            spec::generate_in(
                w,
                &mut dec,
                session,
                prompt,
                Some(&mut rng),
                spec::Config {
                    n,
                    depth: opt.depth,
                    suffix: opt.suffix,
                    images: &cells,
                    params,
                    eog,
                    tamper: None,
                    first_logits: false,
                    prompt_window: true,
                    prefill: true,
                    ckpt_every,
                    ckpt_gen,
                    park,
                    on_tokens: Some(on_tokens),
                    cancel: Some(&cancel),
                    round_log: round_log.is_some(),
                },
            )
        };
        let r = match &req.think_budget {
            Some(b) => {
                crate::budget::run(&req.prompt, b, req.max_tokens, &cancel, sink.as_mut(), run)
            }
            None => run(&req.prompt, req.max_tokens, &mut |t| sink.tokens(t)),
        };
        match r {
            Ok(g) => {
                if let Some(f) = round_log.as_mut() {
                    write_rounds(f, &req.prompt, seed, &g);
                }
                let (p, c) = (cold_parked, cold_park_s);
                sink.finish(Ok(gen_stats(
                    &g,
                    &req,
                    load_s,
                    t_req,
                    image_encoded,
                    image_s,
                    p,
                    c,
                )));
                load_s = 0.0;
            }
            Err(e) => {
                // the decoder's state is unknown: unload, and `run` refuses what follows
                let f = Failure::Internal(e.to_string());
                sink.finish(Err(f.clone()));
                result = Err(f);
            }
        }
    }
    sess.destroy(&mut dec);
    if let Some(t) = tower {
        t.destroy(&g);
    }
    dec.destroy();
    dw.free(&g);
    if pin.is_some_and(|h| h.join().unwrap_or(false)) {
        let _ = w.model.unlock(&w.ple_table.t);
    }
    result
}
