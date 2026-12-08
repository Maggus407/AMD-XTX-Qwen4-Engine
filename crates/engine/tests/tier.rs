//! Tiered K/V cache against the plain one (TODO T2), bit for bit: one scenario through a decoder with
//! every cell on the card and through decoders whose K/V planes are rings of 4,096 and 8,192 cells with
//! the history in host memory (65536 context; Q8_0 cells, and F16 cells with the small ring). Every
//! logit row the scenario reads must be the same in all of them.
//!
//! Scenario A (trunk caches), on the long prompt: prefill of 6,000 tokens (the ring of 4,096 turns
//! over; cells older than the ring less 2,048 come from host memory); plain steps; 40 windows of 1–4
//! columns of which a prefix is accepted and the rest are wrong tokens; a checkpoint; 3,000 more
//! tokens; a restore of the checkpoint (the ring is refilled from host memory), whose next step must
//! repeat the one taken before; park, another sequence of 5,000 tokens in the same decoder, unpark and
//! restore. Scenario B (MTP cache): prefill of 5,120 tokens with MTP cells, then drafts of depth 2
//! between plain steps.
//!
//! `cargo test -p engine --release --test tier -- --ignored --nocapture`

use engine::decode::{Decoder, pf_max};
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;
use std::hash::{Hash, Hasher};
use std::path::Path;

const CTX: u32 = 65536;

fn hash(v: &[f32]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for x in v {
        x.to_bits().hash(&mut h);
    }
    h.finish()
}

/// Every logit row the scenario reads, as (what, hash).
fn scenario(dec: &mut Decoder, w: &model::Weights, ids: &[u32]) -> Vec<(String, u64)> {
    let greedy = SampleParams::greedy();
    let mut rec: Vec<(String, u64)> = Vec::new();
    let rows = model::ple::rows_for_sequence(&w.cfg, ids);
    let ples = |p: usize, n: usize| -> Vec<f32> {
        rows[p..p + n]
            .iter()
            .flat_map(|r| model::ple::embedding(w, r))
            .collect()
    };
    let prefill =
        |dec: &mut Decoder, toks: &[u32], pl: &dyn Fn(usize, usize) -> Vec<f32>, mtp: bool| {
            let mut pos = 0;
            while pos < toks.len() {
                let n = (toks.len() - pos).min(pf_max() as usize);
                dec.prefill(&toks[pos..pos + n], pos as u32, &pl(pos, n), mtp)
                    .unwrap();
                pos += n;
            }
        };
    let step = |dec: &mut Decoder, rec: &mut Vec<(String, u64)>, pos: usize, what: &str| {
        dec.step(ids[pos], pos as u32, &ples(pos, 1), &greedy)
            .unwrap();
        rec.push((format!("{what} {pos}"), hash(&dec.logits().unwrap())));
    };

    // ---- A: trunk caches
    dec.reset().unwrap();
    prefill(dec, &ids[..6000], &ples, false);
    let mut pos = 6000;
    for _ in 0..24 {
        step(dec, &mut rec, pos, "step");
        pos += 1;
    }
    for i in 0..40usize {
        let cols = 1 + i % 4;
        let keep = (i * 7) % (cols + 1);
        let mut toks = Vec::new();
        let mut pl = Vec::new();
        for c in 0..cols {
            if c < keep {
                toks.push(ids[pos + c]);
                pl.extend(ples(pos + c, 1));
            } else {
                // a wrong token after the tokens before it in the window
                let t = ids[(pos + c + 4321) % ids.len()];
                let prev = |k: usize| {
                    (pos + c >= k).then(|| {
                        toks.get(c.wrapping_sub(k))
                            .copied()
                            .unwrap_or(ids[pos + c - k])
                    })
                };
                pl.extend(model::ple::embedding(
                    w,
                    &model::ple::rows(&w.cfg, t, [prev(1), prev(2)]),
                ));
                toks.push(t);
            }
        }
        dec.window(&toks, pos as u32, &pl, &vec![greedy; cols])
            .unwrap();
        for c in 0..keep {
            rec.push((
                format!("window {i} column {c} at {}", pos + c),
                hash(&dec.window_logits(c as u32).unwrap()),
            ));
        }
        dec.accept(keep as u32);
        pos += keep;
    }
    step(dec, &mut rec, pos, "step after the windows");
    pos += 1;
    let p1 = pos;
    dec.checkpoint(p1 as u32, None).unwrap();
    step(dec, &mut rec, p1, "step at the checkpoint");
    pos += 1;
    {
        let (from, n) = (pos, 3000);
        let pl = |p: usize, k: usize| ples(from + p, k);
        let mut at = 0;
        while at < n {
            let k = (n - at).min(pf_max() as usize);
            dec.prefill(
                &ids[from + at..from + at + k],
                (from + at) as u32,
                &pl(at, k),
                false,
            )
            .unwrap();
            at += k;
        }
        pos += n;
    }
    step(dec, &mut rec, pos, "step 3,000 tokens on");
    dec.restore(p1 as u32).unwrap();
    step(dec, &mut rec, p1, "step at the checkpoint");
    let n = rec.len();
    assert_eq!(
        rec[n - 1].1,
        rec[n - 3].1,
        "the step after the restore differs from the step taken there before"
    );
    pos = p1 + 1;
    for _ in 0..8 {
        step(dec, &mut rec, pos, "step after the restore");
        pos += 1;
    }
    dec.checkpoint(pos as u32, None).unwrap();
    let parked = dec.park(pos as u32).unwrap();
    {
        // another sequence in the same decoder
        let other = &ids[9000..14000];
        let orows = model::ple::rows_for_sequence(&w.cfg, other);
        let opl = |p: usize, n: usize| -> Vec<f32> {
            orows[p..p + n]
                .iter()
                .flat_map(|r| model::ple::embedding(w, r))
                .collect()
        };
        dec.reset().unwrap();
        prefill(dec, &other[..4999], &opl, false);
        dec.step(other[4999], 4999, &opl(4999, 1), &greedy).unwrap();
        rec.push((
            "other sequence, step 4999".into(),
            hash(&dec.logits().unwrap()),
        ));
    }
    dec.unpark(parked).unwrap();
    dec.restore(pos as u32).unwrap();
    step(dec, &mut rec, pos, "step after unpark");

    // ---- B: MTP cache
    dec.reset().unwrap();
    prefill(dec, &ids[..5120], &ples, true);
    for pos in 5120..5136 {
        dec.draft(ids[pos], pos as u32, 2).unwrap();
        for i in 0..2 {
            let o = dec.draft_out(i);
            rec.push((
                format!("draft {i} at {pos}: token {}", o.token),
                u64::from(o.margin.to_bits()),
            ));
        }
        step(dec, &mut rec, pos, "step between drafts");
    }
    rec
}

#[test]
#[ignore = "needs the GPU"]
fn tier_equals_plain() {
    let mp = Path::new(env!("HOME")).join("Downloads/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf");
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let text =
        std::fs::read_to_string(Path::new(env!("HOME")).join("Tiel/prompts/long.txt")).unwrap();
    let ids: Vec<u32> = tok.encode(&text, true);
    assert!(ids.len() >= 14000, "prompt too short: {}", ids.len());
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    for (q8, rings) in [(true, &[4096u32, 8192][..]), (false, &[4096][..])] {
        let run = |hot: u32| {
            let t = std::time::Instant::now();
            let mut dec = Decoder::with_tier(
                &g,
                &dw,
                CTX,
                w.cfg.rms_eps,
                w.cfg.rope_freq_base as f32,
                false,
                q8,
                hot,
            )
            .unwrap();
            assert_eq!(dec.kv_hot(), (hot < CTX).then_some(hot));
            let rec = scenario(&mut dec, &w, &ids);
            dec.destroy();
            (rec, t.elapsed().as_secs_f64())
        };
        let (want, ts) = run(CTX);
        let cells = if q8 { "Q8_0" } else { "F16" };
        println!(
            "tier: {cells} cells, every cell on the card: {} rows, {ts:.1} s",
            want.len()
        );
        for &hot in rings {
            let (got, ts) = run(hot);
            assert_eq!(got.len(), want.len());
            for (a, b) in got.iter().zip(&want) {
                assert!(
                    a == b,
                    "{cells} cells, ring of {hot}: `{}` differs from the plain cache (`{}`)",
                    a.0,
                    b.0
                );
            }
            println!(
                "tier: {cells} cells, ring of {hot} cells = plain, bit for bit on {} rows, {ts:.1} s",
                got.len()
            );
        }
    }
    dw.free(&g);
}

/// TODO T3: at 262144 with the default ring, the plain kernels below the shallow limit (`attn_prep`,
/// `attn_sparse`, `pf_attn_q8` with `HOT` = 0, `attn_topk` over score arrays 65,536 blocks apart, a
/// score grid of 32,768 blocks) against the ring forms with the sliced top-k at every depth
/// (`KV_SHALLOW=0`): the same rows. The scenario stays below the limit, so nothing is cold in either.
#[test]
#[ignore = "needs the GPU"]
fn shallow_equals_ring() {
    const CTX: u32 = 262144;
    let mp = Path::new(env!("HOME")).join("Downloads/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf");
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let text =
        std::fs::read_to_string(Path::new(env!("HOME")).join("Tiel/prompts/long.txt")).unwrap();
    let ids: Vec<u32> = tok.encode(&text, true);
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let hot = engine::attn::kv_hot(CTX, true);
    assert!(hot < CTX && engine::attn::shallow_limit(hot) > 20_000);
    let run = |shallow: bool| {
        // SAFETY: this test is the only thread of its process that reads or writes the environment.
        unsafe {
            if shallow {
                std::env::remove_var("KV_SHALLOW");
            } else {
                std::env::set_var("KV_SHALLOW", "0");
            }
        }
        let t = std::time::Instant::now();
        let (eps, rope) = (w.cfg.rms_eps, w.cfg.rope_freq_base as f32);
        let mut dec = Decoder::with_tier(&g, &dw, CTX, eps, rope, false, true, hot).unwrap();
        let rec = scenario(&mut dec, &w, &ids);
        dec.destroy();
        (rec, t.elapsed().as_secs_f64())
    };
    let (want, ts) = run(false);
    println!(
        "shallow: ring forms at {CTX}, ring of {hot}: {} rows, {ts:.1} s",
        want.len()
    );
    let (got, ts) = run(true);
    assert_eq!(got.len(), want.len());
    for (a, b) in got.iter().zip(&want) {
        assert!(a == b, "`{}` differs from the ring forms (`{}`)", a.0, b.0);
    }
    println!(
        "shallow: plain forms = ring forms, bit for bit on {} rows, {ts:.1} s",
        got.len()
    );
    dw.free(&g);
}
