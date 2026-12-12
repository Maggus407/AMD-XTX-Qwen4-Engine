//! Window timing experiments (TODO K6): shape configs interleaved in one process, and the cost of every
//! kernel family per column count by ablation. GPU time of the whole window (timestamps at its start and
//! end only), ≈ 1.6K … 7K tokens of context (16 rounds), 65536 F16 K/V.
//! `cargo test -p engine --release --test window_ab -- --ignored --nocapture`
//!
//! 1. A/B: `ROUNDS` rounds; in each, every config in turn runs 1 + `N` windows of 1, 2, 3 and 4 columns
//!    on the prompt's next tokens (all accepted; the first window after a switch is not counted). Per
//!    config and column count: median over all windows, and the median over the rounds of (round median
//!    − base's round median) — the drift of the desktop and of the context depth is common to a round.
//!    Configs: base = the process's shapes; `lanes` = the Q8_0 skeleton with K 2048 at 8 lanes (8192
//!    rows) and 16 lanes (512 rows) — other result bits, here only for its time; `w64` = `mvd_q5_k` and
//!    `mvd_q8_0` at wave64; `q8` = `mvd_q8_0` at 8 rows / 128 threads / wave64; `all` = lanes + w64 with
//!    q8's shape; `shared` = the shared expert read (`MVR_DEDUP=1`). That is `AB_SET=k6`; the default
//!    set is TODO K5's: base = the process's shapes; `hc_xp` = the first forms of the fused mixer kernels
//!    (`HC_XP=1`); `rpg4` / `rpg5` = the new part A at 4 / 5 rows per workgroup (7 and 8 spill at 4 columns); `narrowA` / `narrowB` =
//!    `MV_NARROW` from 4 columns on with the lists in `AB_NARROW_A` / `AB_NARROW_B` (defaults below). All
//!    K5 configs give base's bits. `AB_SET=k5b` (K5's second run): base, `hc_xp`, `rpg3`, `narrowA`,
//!    `narrowB`, base being whatever `HC_DOWN_RPG` the process runs with.
//!    `AB_SET=k10` (TODO K10, run with base = byte table + Q4_K bytes, before `MVR_LUT=1` became the
//!    default): base; `old` = both routed decoders in their first forms (`MVR_LUT=0`, `MVR_Q4B=0`); `lut1` =
//!    the codebook in shared memory, one nibble per lookup; `lut` = only the byte table (`MVR_LUT=2`,
//!    `MVR_Q4B=0`); `q4b` = only the Q4_K byte conversion; `lut2` = byte table + Q4_K bytes (that run's
//!    base). All give base's bits. `AB_ROUNDS` = rounds.
//!    `AB_SET=z1` (TODO Z1, 4th-column cost of the switches that lost at 3 columns): base; `w64` = as k6;
//!    `wave64` = every mat-vec at wave64 (`MV_WAVE=64`); `shared` = `MVR_DEDUP=1`; `w64sh` = both;
//!    `wave4` = every mat-vec at wave64 in 4-column windows only (`MV_WAVE4=64`, TODO Z4).
//! 2. Ablation (`Decoder::set_skip`, as `examples/round_profile.rs`): windows behind the sequence that
//!    are never accepted, every family left out in turn; family cost = full − without it.

use engine::decode::Decoder;
use engine::hc::HcShape;
use engine::matvec::{Rule, Shapes, parse_rules};
use engine::sample::SampleParams;
use engine::weights::load;
use gguf::GgmlType;
use gpu::Gpu;

const CTX: u32 = 65536;
/// Rounds of the A/B (`AB_ROUNDS` overrides).
const ROUNDS: usize = 8;
const N: usize = 5;
const REPS: usize = 16;
const FAMILIES: [&str; 8] = [
    "mixers", "gdn", "attn", "ple", "routed", "shared", "head", "sampler",
];

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

#[test]
#[ignore = "needs the GPU"]
fn window_ab() {
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let text = gguf::locate::prompt("long");
    let set = std::env::var("AB_SET").unwrap_or_default();
    let depth = match set.as_str() {
        "sparse" | "route" => 4096,
        "score" | "topk" => 65536,
        _ => 0,
    };
    let prompt = tok.encode(&text, true);
    assert!(prompt.len() >= 12000, "prompt too short");
    let ids: Vec<u32> = prompt.into_iter().cycle().take(depth + 12000).collect();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        if depth == 0 { CTX } else { 131072 },
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let greedy = SampleParams::greedy();
    let rows = model::ple::rows_for_sequence(&w.cfg, &ids);
    let ples = |q: usize, cols: usize| {
        let mut p = Vec::with_capacity(cols * 2048);
        for r in &rows[q..q + cols] {
            p.extend(model::ple::embedding(&w, r));
        }
        p
    };
    let pos = std::cell::Cell::new(0usize);
    let run = |dec: &mut Decoder, cols: usize| {
        let p = pos.get();
        let pl = ples(p, cols);
        let (_, t) = dec
            .window(&ids[p..p + cols], p as u32, &pl, &vec![greedy; cols])
            .unwrap();
        dec.accept(cols as u32);
        pos.set(p + cols);
        t.map_or(0.0, |t| t.total_us)
    };
    #[cfg(feature = "kernel-tuning")]
    let select: fn(&mut Decoder<'_>, &str) -> gpu::Result<()> = if set == "route" {
        |dec, name| dec.set_route(name)
    } else {
        |dec, name| dec.set_attention_grid(name)
    };
    #[cfg(feature = "kernel-tuning")]
    let shapes = std::env::var(if depth == 0 {
        "GDN_WIN_SHAPES"
    } else {
        "DECODE_GRIDS"
    })
    .unwrap_or_default();
    #[cfg(feature = "kernel-tuning")]
    if set == "delta" {
        assert!(!shapes.is_empty(), "use tools/tune.sh --only delta");
        check_delta(&mut dec, &ids, &ples, &shapes);
    } else if depth > 0 {
        assert!(!shapes.is_empty(), "use tools/tune.sh with a decode family");
        select(&mut dec, "base").unwrap();
        for p in (0..depth).step_by(2048) {
            dec.prefill(&ids[p..p + 2048], p as u32, &ples(p, 2048), false)
                .unwrap();
        }
        pos.set(depth);
        // Complete one more block to exercise partial score tiles, then compare
        // all four widths on exactly the same state and position.
        run(&mut dec, 4);
        dec.flush().unwrap();
        check_grid(&mut dec, &ids, &ples, &shapes, pos.get(), select);
    }
    #[cfg(not(feature = "kernel-tuning"))]
    assert!(set != "delta" && depth == 0, "build with kernel-tuning");
    for _ in 0..400 {
        run(&mut dec, 4);
    }
    dec.set_span(true).unwrap();
    let base = dec.mv_shapes();
    let mut rules = [None; 8];
    rules[0] = Some(Rule {
        ty: GgmlType::Q8_0,
        k: 2048,
        rows: 8192,
        lpr: 8,
        wg: 256,
    });
    rules[1] = Some(Rule {
        ty: GgmlType::Q8_0,
        k: 2048,
        rows: 512,
        lpr: 16,
        wg: 64,
    });
    let w64 = [Some(64), Some(64)];
    let hc = dec.hc_shape();
    let k6: Vec<(&str, Shapes, HcShape)> = vec![
        ("base", base, hc),
        ("lanes", Shapes { rules, ..base }, hc),
        (
            "w64",
            Shapes {
                mvd_wave: w64,
                ..base
            },
            hc,
        ),
        (
            "q8",
            Shapes {
                mvd8: (8, 128),
                mvd_wave: [None, Some(64)],
                ..base
            },
            hc,
        ),
        (
            "all",
            Shapes {
                rules,
                mvd8: (8, 128),
                mvd_wave: w64,
                ..base
            },
            hc,
        ),
        (
            "shared",
            Shapes {
                dedup: true,
                ..base
            },
            hc,
        ),
    ];
    let narrow = |var: &str, default: &str| Shapes {
        narrow: parse_rules(&std::env::var(var).unwrap_or_else(|_| default.to_string())),
        narrow_cols: 4,
        ..base
    };
    let k5: Vec<(&str, Shapes, HcShape)> = vec![
        ("base", base, hc),
        ("hc_xp", base, HcShape { xp: true, ..hc }),
        ("rpg4", base, HcShape { down_rpg: 4, ..hc }),
        ("rpg5", base, HcShape { down_rpg: 5, ..hc }),
        (
            "narrowA",
            narrow("AB_NARROW_A", "q8_0/2048/8192=8x256,q8_0/2048/512=16x64"),
            hc,
        ),
        (
            "narrowB",
            narrow(
                "AB_NARROW_B",
                "q8_0/2048/8192=4x256,q8_0/2048/512=8x64,q8_0/512/2048=4x256",
            ),
            hc,
        ),
    ];
    // K5 second run: base = the process's mixer shape (run with HC_DOWN_RPG=4), 3 rows per workgroup
    let k5b: Vec<(&str, Shapes, HcShape)> = vec![
        k5[0],
        k5[1],
        ("rpg3", base, HcShape { down_rpg: 3, ..hc }),
        k5[4],
        k5[5],
    ];
    let mvr = |lut: u32, q4b: bool| Shapes {
        mvr_lut: lut,
        mvr_q4b: q4b,
        ..base
    };
    let k10: Vec<(&str, Shapes, HcShape)> = vec![
        ("base", base, hc),
        ("old", mvr(0, false), hc),
        ("lut1", mvr(1, true), hc),
        ("lut", mvr(2, false), hc),
        ("lut2", mvr(2, true), hc),
        ("q4b", mvr(0, true), hc),
    ];
    // TODO Z1: the switches that looked like losses at 3 columns, for their 4th-column cost; `MVR_AHEAD`
    // and `ATTN_SCORE_WIN` are per process, so the script runs this set under each of them
    let z1: Vec<(&str, Shapes, HcShape)> = vec![
        ("base", base, hc),
        (
            "w64",
            Shapes {
                mvd_wave: w64,
                ..base
            },
            hc,
        ),
        ("wave64", Shapes { wave: 64, ..base }, hc),
        (
            "shared",
            Shapes {
                dedup: true,
                ..base
            },
            hc,
        ),
        (
            "w64sh",
            Shapes {
                mvd_wave: w64,
                dedup: true,
                ..base
            },
            hc,
        ),
        (
            "wave4",
            Shapes {
                wave4: Some(64),
                ..base
            },
            hc,
        ),
    ];
    let mut configs = match set.as_str() {
        // Interleave distinct shapes from the single-sequence sets in one load.
        "tune" => {
            let mut merged = Vec::new();
            for cfg in k6.into_iter().chain(k5).chain(k5b).chain(k10).chain(z1) {
                if !merged
                    .iter()
                    .any(|&(_, mv, mix)| (mv, mix) == (cfg.1, cfg.2))
                {
                    merged.push(cfg);
                }
            }
            merged
        }
        #[cfg(feature = "kernel-tuning")]
        "delta" | "score" | "sparse" | "route" | "topk" => std::iter::once("base")
            .chain(shapes.split(','))
            .map(|name| (name, base, hc))
            .collect(),
        "z1" => z1,
        "k10" => k10,
        "k6" => k6,
        "k5b" => k5b,
        _ => k5,
    };
    if let Ok(skip) = std::env::var("TUNE_AB_SKIP") {
        configs.retain(|(name, _, _)| *name == "base" || !skip.split(',').any(|s| s == *name));
    }
    let rounds: usize =
        std::env::var("AB_ROUNDS").map_or(ROUNDS, |v| v.parse().expect("AB_ROUNDS"));
    let n_cfg = configs.len();
    assert!(rounds > 0 && rounds <= (ids.len() - pos.get()) / (60 * n_cfg));
    // t[config][cols - 1][round] = that round's windows
    let mut t = vec![vec![vec![Vec::new(); rounds]; 4]; n_cfg];
    for round in 0..rounds {
        // the context grows by 60 tokens per config: every other round runs them in reverse order
        let mut order: Vec<usize> = (0..n_cfg).collect();
        if round % 2 == 1 {
            order.reverse();
        }
        for ci in order {
            #[cfg(feature = "kernel-tuning")]
            if set == "delta" {
                dec.set_window_delta(configs[ci].0).unwrap();
            } else if depth > 0 {
                select(&mut dec, configs[ci].0).unwrap();
            }
            dec.set_mv_shapes(configs[ci].1).unwrap();
            dec.set_hc_shape(configs[ci].2).unwrap();
            for cols in 1..=4usize {
                run(&mut dec, cols);
                for _ in 0..N {
                    t[ci][cols - 1][round].push(run(&mut dec, cols));
                }
            }
        }
    }
    dec.set_mv_shapes(base).unwrap();
    dec.set_hc_shape(hc).unwrap();
    println!(
        "A/B, GPU µs per window: median of {} windows; (median over {rounds} rounds of the difference to base in the same round)",
        rounds * N
    );
    println!(
        "config        1 col            2 col            3 col            4 col            4th column"
    );
    for ci in 0..n_cfg {
        let mut line = format!("AB {:<8}", configs[ci].0);
        let mut med = [0f64; 4];
        for c in 0..4 {
            med[c] = median(t[ci][c].concat());
            let d: Vec<f64> = (0..rounds)
                .map(|r| median(t[ci][c][r].clone()) - median(t[0][c][r].clone()))
                .collect();
            line += &format!("  {:7.0} ({:+5.0})", med[c], median(d));
        }
        println!("{line}  {:7.0}", med[3] - med[2]);
    }
    let pos = pos.get();
    println!("context at the end of the A/B: {pos} tokens");

    if set == "delta" || depth > 0 {
        dec.destroy();
        dw.free(&g);
        return;
    }
    // 2. ablation
    dec.flush().unwrap();
    let all = FAMILIES.join(",");
    let skips: Vec<(&str, &str)> = [("full", "")]
        .into_iter()
        .chain(FAMILIES.iter().map(|f| (*f, *f)))
        .chain([("all", all.as_str())])
        .collect();
    let mut cost = vec![[0f64; 4]; skips.len()];
    for cols in 1..=4usize {
        let mut v: Vec<Vec<f64>> = vec![Vec::new(); skips.len()];
        for i in 0..REPS {
            let q = pos - 4 * (i + 1);
            let pl = ples(q, cols);
            for (j, (_, skip)) in skips.iter().enumerate() {
                dec.set_skip(skip).unwrap();
                let (_, tm) = dec
                    .window(&ids[q..q + cols], q as u32, &pl, &vec![greedy; cols])
                    .unwrap();
                dec.accept(0);
                v[j].push(tm.unwrap().total_us);
            }
        }
        for (j, v) in v.into_iter().enumerate() {
            cost[j][cols - 1] = median(v);
        }
    }
    dec.set_skip("").unwrap();
    println!(
        "ablation, GPU µs per window (median of {REPS}): family = full − window without it; `all` = what stays with every family out"
    );
    println!("family        1 col    2 col    3 col    4 col   2nd col  3rd col  4th col");
    for (j, (name, _)) in skips.iter().enumerate() {
        let c: [f64; 4] = std::array::from_fn(|i| {
            if j == 0 || *name == "all" {
                cost[j][i]
            } else {
                cost[0][i] - cost[j][i]
            }
        });
        println!(
            "ABL {name:<8} {:7.0}  {:7.0}  {:7.0}  {:7.0}   {:7.0}  {:7.0}  {:7.0}",
            c[0],
            c[1],
            c[2],
            c[3],
            c[1] - c[0],
            c[2] - c[1],
            c[3] - c[2]
        );
    }
    dec.destroy();
    dw.free(&g);
}

/// Every setting must reproduce every output bit before the timed rounds. Exercise
/// rejected columns, a zero commit, each accepted length, and a standalone flush.
#[cfg(feature = "kernel-tuning")]
fn check_delta(
    dec: &mut Decoder,
    ids: &[u32],
    ples: &impl Fn(usize, usize) -> Vec<f32>,
    shapes: &str,
) {
    let mut reference = Vec::new();
    for shape in std::iter::once("base").chain(shapes.split(',')) {
        dec.reset().unwrap();
        dec.set_window_delta(shape).unwrap();
        let mut bits = Vec::new();
        let mut pos = 0;
        for (width, accepted) in [(4, 0), (1, 1), (3, 2), (4, 3), (4, 4), (2, 1), (1, 1)] {
            dec.window(
                &ids[pos..pos + width],
                pos as u32,
                &ples(pos, width),
                &vec![SampleParams::greedy(); width],
            )
            .unwrap();
            for c in 0..width as u32 {
                for values in [
                    dec.window_residual(c).unwrap(),
                    dec.window_logits(c).unwrap(),
                ] {
                    assert!(values.iter().all(|v| v.is_finite()));
                    bits.extend(values.into_iter().map(f32::to_bits));
                }
            }
            dec.accept(accepted);
            pos += accepted as usize;
            if width == 2 {
                dec.flush().unwrap();
            }
        }
        if shape == "base" {
            reference = bits;
        } else {
            assert!(reference == bits, "GDN window output mismatch at {shape}");
            println!("DELTA_BITS {shape} {}", bits.len());
        }
    }
    dec.reset().unwrap();
    dec.set_window_delta("base").unwrap();
}

#[cfg(feature = "kernel-tuning")]
fn check_grid(
    dec: &mut Decoder,
    ids: &[u32],
    ples: &impl Fn(usize, usize) -> Vec<f32>,
    shapes: &str,
    pos: usize,
    select: fn(&mut Decoder, &str) -> gpu::Result<()>,
) {
    let mut reference = Vec::new();
    for shape in std::iter::once("base").chain(shapes.split(',')) {
        select(dec, shape).unwrap();
        let mut bits = Vec::new();
        for width in 1..=4 {
            dec.window(
                &ids[pos..pos + width],
                pos as u32,
                &ples(pos, width),
                &vec![SampleParams::greedy(); width],
            )
            .unwrap();
            for c in 0..width as u32 {
                for values in [
                    dec.window_residual(c).unwrap(),
                    dec.window_logits(c).unwrap(),
                ] {
                    assert!(values.iter().all(|v| v.is_finite()));
                    bits.extend(values.into_iter().map(f32::to_bits));
                }
            }
            dec.accept(0);
        }
        if shape == "base" {
            reference = bits;
        } else {
            assert!(reference == bits, "decode mismatch at {shape} depth {pos}");
            println!("GRID_BITS {shape} {pos} {}", bits.len());
        }
    }
    select(dec, "base").unwrap();
}
