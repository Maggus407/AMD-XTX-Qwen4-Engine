//! The thread that owns the GPU: loads the model for the first request, serves the jobs one at a time
//! on one decoder and one [`Session`] (prefix reuse, checkpoints, parked sequences), and frees the card
//! after `idle` without a request.
//!
//! After a GPU error the thread unloads and refuses every later request: a lost device usually means
//! an amdgpu reset, and the workload must not be repeated blindly from a desktop session.

use crate::tower::{self, Tower, VisionOptions};
use crate::worker::{Failure, GenStats, Job, SessionTimes};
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
    /// `<|im_start|>`: a prompt's second one starts the first user turn, where the system message ends
    /// (TODO DC9: a checkpoint is kept there); `None` = unknown.
    pub turn_start: Option<u32>,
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
            turn_start: None,
        }
    }
}

/// One JSON line per round of `g` (TODO B6): request time (Unix seconds), prompt length, seed, then the
/// fields of [`spec::RoundLog`]. Write errors are reported once per request and otherwise ignored.
fn write_rounds(f: &mut impl std::io::Write, prompt: &[u32], seed: u32, g: &spec::Generated) {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    let r3 = |x: f32| (x as f64 * 1e3).round() / 1e3;
    let mut r = Ok(());
    for l in &g.stats.log {
        let line = serde_json::json!({
            "t": (t * 1e3).round() / 1e3, "prompt_n": prompt.len(), "seed": seed,
            "pos": l.pos, "source": l.source.as_str(),
            "drafted": l.drafted, "verified": l.verified, "accepted": l.accepted,
            "match_k": l.match_k, "region": l.region.map(|r| r.as_str()),
            "margins": l.margins.iter().map(|&m| (m as f64 * 1e4).round() / 1e4).collect::<Vec<_>>(),
            "short_miss": l.short_miss,
            "draft_ms": r3(l.draft_ms), "verify_ms": r3(l.verify_ms), "round_ms": r3(l.round_ms),
        });
        r = r.and_then(|_| writeln!(f, "{line}"));
    }
    if let Err(e) = r.and_then(|_| f.flush()) {
        eprintln!("engine: round log: {e}");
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
    let mut round_log = opt.round_log.as_ref().and_then(|p| {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(p)
            .map_err(|e| eprintln!("engine: round log {}: {e}", p.display()))
            .ok()
            .map(std::io::BufWriter::new)
    });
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
    // the slot cache's promotion counters after the last request (TODO DC2)
    let mut promoted_last = [0u64; 2];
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
        let mut on_tokens = |t: &[u32]| sink.tokens(t);
        // A cold request takes over the decoder. Older parked conversations
        // still own their host buffers and can be resumed by later requests.
        let mut cold = Session::default();
        let t_req = std::time::Instant::now();
        let (mut cold_parked, mut cold_park_s) = (false, 0.0);
        let (session, ckpt_every, ckpt_gen, park) = if req.cache_prompt {
            (
                &mut sess,
                spec::Config::CKPT_EVERY,
                spec::Config::CKPT_GEN,
                spec::Config::PARK,
            )
        } else {
            // This request resets the decoder: park the live sequence first so a later
            // cache_prompt:true request resumes it instead of re-prefilling (SWAP_MIN gate inside).
            let t = Instant::now();
            cold_parked = sess.park_live(&mut dec, spec::Config::PARK);
            cold_park_s = t.elapsed().as_secs_f64();
            sess.clear();
            (&mut cold, 0, 0, 0)
        };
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
        if let Some(t) = opt.turn_start {
            let at = req.prompt.iter().enumerate().filter(|e| *e.1 == t).nth(1);
            session.set_header(at.map_or(0, |e| e.0));
        }
        let tier0 = dec.tier_acc();
        let r = spec::generate_in(
            w,
            &mut dec,
            session,
            &req.prompt,
            Some(&mut rng),
            spec::Config {
                n: req.max_tokens,
                depth: opt.depth,
                suffix: opt.suffix,
                images: &cells,
                params: SampleParams {
                    temp: req.sampling.temp,
                    top_k: req.sampling.top_k,
                    top_p: req.sampling.top_p,
                    min_p: req.sampling.min_p,
                    repeat: req.sampling.repeat,
                    freq: req.sampling.freq,
                    present: req.sampling.present,
                    n_hist: req.sampling.last_n.min(engine::sample::MAX_HIST as u32),
                    ..SampleParams::bench()
                },
                eog,
                tamper: None,
                first_logits: false,
                prompt_window: true,
                prefill: true,
                ckpt_every,
                ckpt_gen,
                park,
                on_tokens: Some(&mut on_tokens),
                cancel: Some(&cancel),
                round_log: round_log.is_some(),
            },
        );
        // blocks promoted into the slot cache during this request (a failed read leaves it unknown)
        let promoted = match (dec.kv_hot().is_some(), dec.slot_promotions()) {
            (true, Ok(p)) => {
                let d = [0, 1].map(|g| p[g].saturating_sub(promoted_last[g]));
                promoted_last = p;
                Some(d)
            }
            _ => None,
        };
        let tier = dec.tier_acc();
        match r {
            Ok(g) => {
                let s = &g.stats;
                if let Some(f) = round_log.as_mut() {
                    write_rounds(f, &req.prompt, seed, &g);
                }
                let session = SessionTimes {
                    resume: s.resume.as_str(),
                    ckpt_n: s.ckpts,
                    ckpt_s: s.ckpt_s,
                    flip_n: tier.flips - tier0.flips,
                    flip_s: tier.flip_s - tier0.flip_s,
                    tier_s: tier.tier_s - tier0.tier_s,
                    pre_resume_s: s.pre_resume_s,
                    pre_short_s: s.pre_short_s,
                    pre_join_s: s.pre_join_s,
                    slot_promotions: promoted,
                };
                sink.finish(Ok(GenStats {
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
                    parked: s.parked || cold_parked,
                    unparked: s.unparked,
                    swap_s: s.swap_s + cold_park_s,
                    session,
                }));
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
