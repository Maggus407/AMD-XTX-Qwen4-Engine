//! The thread that owns the GPU: loads the model for the first request, serves the jobs one at a time
//! on one decoder and one [`Session`] (prefix reuse, checkpoints, parked sequences), and frees the card
//! after `idle` without a request.
//!
//! After a GPU error the thread unloads and refuses every later request: a lost device usually means
//! an amdgpu reset, and the workload must not be repeated blindly from a desktop session.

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
    // Dynamically reserve VRAM for KV caches (10 trunk + 1 MTP), prefill scratch, fixed decoder
    // buffers (~175 MiB), a MoeCache target (shared with KV slot planes when tiered),
    // and DEVICE_KEEP.
    // For ctx > 65536 without explicit KV_HOT, keep a 64K hot ring in VRAM so short-context
    // requests use full MoeCache capacity and only pay for KV slot planes above ~64K.
    let hot = if std::env::var_os("KV_HOT").is_some() {
        engine::attn::kv_hot(opt.ctx, opt.kv_q8)
    } else if opt.ctx > 65536 {
        65536
    } else {
        opt.ctx
    };
    let slots = if hot < opt.ctx {
        engine::attn::kv_slots(opt.ctx, hot)
    } else {
        0
    };
    let slot_head_bytes = if slots != 0 {
        engine::attn::AttnCache::slot_head_bytes(opt.ctx, slots) * 11
    } else {
        0
    };
    let slot_planes_bytes = if slots != 0 {
        engine::attn::AttnCache::slot_planes_bytes(opt.kv_q8, slots).next_multiple_of(256) * 11
    } else {
        0
    };
    let kv_bytes = engine::attn::AttnCache::bytes_hot(opt.ctx, opt.kv_q8, hot) * 11 + slot_head_bytes;
    let pf_bytes = Decoder::prefill_plan_bytes(opt.ctx);
    let moe_target = (900u64 << 20).max(slot_planes_bytes + (840 << 20));
    let dyn_reserve = kv_bytes + pf_bytes + (175 << 20) + moe_target + gpu::DEVICE_KEEP;
    let reserve = opt.reserve.max(dyn_reserve);
    let (dw, _) = engine::weights::load(&g, &w.model, reserve).map_err(failure)?;
    let mut dec = match Decoder::with_vision(
        &g,
        &dw,
        opt.ctx,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        opt.kv_q8,
        hot,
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
        let n_ring = dec.moe_cache_info().map_or(0, |x| x.3);
        let gdn_mode = if std::env::var_os("PF_GDN_WMMA").is_some_and(|v| v == "1") {
            "wmma"
        } else {
            "delta"
        };
        eprintln!(
            "engine: ctx {} | kv {} (hot {}, slots {}) | prefill ring {} | gdn {}",
            opt.ctx,
            if opt.kv_q8 { "q8" } else { "f16" },
            hot,
            slots,
            n_ring,
            gdn_mode,
        );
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
        let mut on_tokens = |t: &[u32]| sink.tokens(t);
        // A cold request takes over the decoder. Older parked conversations
        // still own their host buffers and can be resumed by later requests.
        let mut cold = Session::default();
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
            sess.park_live(&mut dec, spec::Config::PARK);
            sess.clear();
            (&mut cold, 0, 0, 0)
        };
        let t_req = std::time::Instant::now();
        // images: embeddings from the tower (or its cache) before the prompt is fed
        let (rows, image_encoded, image_s) = match (&mut tower, req.images.is_empty()) {
            (_, true) => (Vec::new(), 0, 0.0),
            (Some(t), false) => match t.rows(&g, &dec, session, &req.images) {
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
        let mc_before = dec.moe_cache_stats();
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
        if let (Some(b), Some(a)) = (mc_before, dec.moe_cache_stats()) {
            let d = a.delta(&b);
            let mut per_layer = String::new();
            for il in 0..40 {
                let tot = d.layer_hits[il] + d.layer_misses[il];
                if tot > 0 {
                    use std::fmt::Write;
                    let _ = write!(
                        per_layer,
                        " L{}:{:.0}%({}/{})",
                        il,
                        100.0 * d.layer_hits[il] as f64 / tot as f64,
                        d.layer_hits[il],
                        tot
                    );
                }
            }
            let slot_tag = if let Some((cur, max, kv_shared, _)) = dec.moe_cache_info() {
                format!(
                    " | slots {}/{} ({})",
                    cur,
                    max,
                    if kv_shared { "kv-shared" } else { "shallow" }
                )
            } else {
                String::new()
            };
            eprintln!(
                "moe_cache: hits {} misses {} ({:.1}% hit) | dma {:.1} MiB in {:.2} ms ({} miss runs / {} calls) | lookup {:.2} ms{} |{}",
                d.hits,
                d.misses,
                d.hit_rate() * 100.0,
                d.dma_bytes as f64 / (1024.0 * 1024.0),
                d.dma_s * 1000.0,
                d.miss_runs,
                d.ensure_calls,
                d.lookup_s * 1000.0,
                slot_tag,
                per_layer,
            );
        }
        match r {
            Ok(g) => {
                let s = &g.stats;
                let prompt_n = req.prompt.len() - s.reused;
                let gen_n = g.tokens.len();
                eprintln!(
                    "engine: prompt {} decoded / {} cached ({:.1}% hit, {:.1} tok/s) | gen {} ({:.1} tok/s)",
                    prompt_n,
                    s.reused,
                    if req.prompt.is_empty() {
                        0.0
                    } else {
                        100.0 * s.reused as f64 / req.prompt.len() as f64
                    },
                    if s.prompt_s > 0.0 {
                        prompt_n as f64 / s.prompt_s
                    } else {
                        0.0
                    },
                    gen_n,
                    if s.gen_s > 0.0 {
                        gen_n as f64 / s.gen_s
                    } else {
                        0.0
                    },
                );
                if let Some(f) = round_log.as_mut() {
                    write_rounds(f, &req.prompt, seed, &g);
                }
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
