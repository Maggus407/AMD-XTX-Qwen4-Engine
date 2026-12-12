//! The thread that owns the GPU: loads the model for the first request, serves the jobs one at a time
//! on one decoder and one [`Session`] (prefix reuse, checkpoints, parked sequences), and frees the card
//! after `idle` without a request.
//!
//! After a GPU error the thread unloads and refuses every later request: a lost device usually means
//! an amdgpu reset, and the workload must not be repeated blindly from a desktop session.

use crate::rounds::write_rounds;
use crate::tower::{self, Tower};
use crate::worker::{Failure, GenStats, Job, SessionTimes};
use engine::decode::Decoder;
use engine::sample::{Mt19937, SampleParams};
use engine::spec::{self, Session};
use gpu::Gpu;
use request::{gen_stats, session_for};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Instant;

mod marks;
use marks::header_marks;
mod options;
pub use options::Options;
mod request;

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
    if opt.preload {
        // serves until the senders are gone or the card is freed (`idle`); later loads are lazy
        let r = serve(&rx, &mut None, &w, &eog, &special, &opt, &loaded);
        loaded.store(false, Ordering::Relaxed);
        match r {
            Ok(()) => {}
            Err(Failure::Internal(m)) => {
                eprintln!("engine: {m}");
                broken = Some(m);
            }
            // the card is busy or short of memory: the first request tries again and answers 503
            Err(e) => eprintln!("engine: preload: {e:?}"),
        }
    }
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
    sess.set_park_budget(opt.park_budget);
    let mut load_s = t_load.elapsed().as_secs_f64();
    let waited = next.is_some();
    // TODO B6: a log that cannot be opened is reported, not fatal
    let mut round_log = opt.round_log.as_deref().and_then(crate::rounds::open);
    // While the model sits in VRAM the n-gram table stays in RAM: a row that memory pressure evicted
    // costs 0.4–1.0 ms per token (TODO L7). On its own thread: a cold table is 11.5 GB of reads.
    let mut pin = None;
    if result.is_ok() {
        loaded.store(true, Ordering::Relaxed);
        eprintln!("engine: model loaded in {load_s:.2} s");
        if !waited {
            // loaded at start (`preload`): no request's `load_ms`
            load_s = 0.0;
        }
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
        let t_req = std::time::Instant::now();
        // A cold request takes over the decoder. Older parked conversations
        // still own their host buffers and can be resumed by later requests.
        let mut cold = Session::default();
        let (mut cold_parked, mut cold_park_s) = (false, 0.0);
        let (session, ckpt_every, ckpt_gen, park) = session_for(
            &mut sess,
            &mut dec,
            opt.park,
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
        if let Some(t) = opt.turn_start {
            session.set_headers(&header_marks(&req.prompt, t, opt.system_role));
        }
        let tier0 = dec.tier_acc();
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
                let image = (image_encoded, image_s);
                let (p, c) = (cold_parked, cold_park_s);
                let st = gen_stats(&g, &req, load_s, t_req, image, p, c, session);
                sink.finish(Ok(st));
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
