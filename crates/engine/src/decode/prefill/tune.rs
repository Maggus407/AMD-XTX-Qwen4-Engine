//! KT2/KT3. Compare GEMM, sort and GDN variants in a complete serving chunk, using the same
//! decoder, token positions, PLE rows and cache format. No timed readbacks.
use super::{Decoder, gemm};
use crate::weights::load;
use gpu::Gpu;

#[test]
#[ignore = "needs the GPU"]
fn chunk_ab() {
    compare(Trial::Gemm);
}

/// Same 32-lane reductions and eight state rows per wave. Measure only how
/// the 16 waves of a value head are grouped on the card.
#[test]
#[ignore = "needs the GPU"]
fn gdn_ab() {
    compare(Trial::Gdn);
}

#[test]
#[ignore = "needs the GPU"]
fn sort_ab() {
    compare(Trial::Sort);
}

#[derive(Clone, Copy, PartialEq)]
enum Trial {
    Gemm,
    Gdn,
    Sort,
}

fn compare(trial: Trial) {
    const N: usize = 2048;
    let weights = model::Weights::open(gguf::locate::model_path()).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&weights.model).unwrap();
    let tokens = tok.encode(&gguf::locate::prompt("long"), true);
    let ids = &tokens[..N];
    let ple: Vec<_> = model::ple::rows_for_sequence(&weights.cfg, ids)
        .iter()
        .flat_map(|r| model::ple::embedding(&weights, r))
        .collect();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &weights.model, 1 << 30).unwrap();
    let mut dec = Decoder::with_kv(
        &g,
        &dw,
        131072,
        weights.cfg.rms_eps,
        weights.cfg.rope_freq_base as f32,
        false,
        true,
    )
    .unwrap();
    dec.prefill_alloc().unwrap();
    dec.set_span(true).unwrap();
    let forms = [gemm::Form::default(), gemm::Form::from_env()];
    let mut variants = vec![];
    if trial == Trial::Gdn {
        let skip = std::env::var("GDN_WG_SKIP").unwrap_or_default();
        for wg in [32, 64, 256, 512] {
            if skip.split(',').any(|w| w == wg.to_string()) {
                continue;
            }
            let kernel = g
                .kernel("pf_gdn_delta", gpu::kernels::XP_PF_GDN_DELTA, 32, &[wg])
                .unwrap();
            variants.push((wg, kernel));
        }
    } else if trial == Trial::Sort {
        let skip = std::env::var("SORT_WG_SKIP").unwrap_or_default();
        for wg in [256, 512, 1024] {
            if skip.split(',').any(|w| w == wg.to_string()) {
                continue;
            }
            let kernel = g
                .kernel("pf_moe_sort", gpu::kernels::XP_PF_MOE_SORT, 32, &[wg])
                .unwrap();
            sort::check(&g, &kernel);
            variants.push((wg, kernel));
        }
    }
    let count = if trial == Trial::Gemm {
        2
    } else {
        1 + variants.len()
    };
    assert!(count >= 2, "no variants left");
    let mut reference = Vec::new();
    for round in 0..=8 {
        let mut us = vec![0.0; count];
        for j in 0..count {
            let i = if round % 2 == 0 { j } else { count - 1 - j };
            dec.reset().unwrap();
            let pf = dec.pf.as_mut().unwrap();
            assert!(!pf.gemm.split, "use PF_F16=1");
            if trial == Trial::Gemm {
                pf.gemm.form.set(forms[i]);
            } else if i > 0 {
                let (wg, candidate) = &mut variants[i - 1];
                if trial == Trial::Sort {
                    std::mem::swap(&mut pf.sort, candidate);
                } else {
                    pf.delta_groups = 512 / *wg;
                    std::mem::swap(&mut pf.delta, candidate);
                }
            }
            us[i] = dec.prefill(ids, 0, &ple, true).unwrap().unwrap().total_us;
            if trial != Trial::Gemm && i > 0 {
                let pf = dec.pf.as_mut().unwrap();
                if trial == Trial::Sort {
                    std::mem::swap(&mut pf.sort, &mut variants[i - 1].1);
                } else {
                    std::mem::swap(&mut pf.delta, &mut variants[i - 1].1);
                    pf.delta_groups = 4;
                }
            }
            if round == 0 {
                // All h_nextn rows occupy one contiguous range (prefill_residual).
                let pf = dec.pf.as_ref().unwrap();
                assert_eq!(dec.pf_last.0 as usize, N);
                let mut bytes = vec![0; N * 8192 * 4];
                g.download(&pf.buf, dec.pf_last.1 - pf.buf.addr, &mut bytes)
                    .unwrap();
                assert!(bytes.iter().any(|&v| v != 0));
                if i == 0 {
                    reference = bytes;
                } else {
                    assert!(bytes == reference, "full chunk residual bits differ");
                }
            }
        }
        if round > 0 && trial != Trial::Gemm {
            let label = if trial == Trial::Sort { "SORT" } else { "GDN" };
            for (i, (wg, _)) in variants.iter().enumerate() {
                println!("{label} {wg} {round} {:.3} {:.3}", us[0], us[i + 1]);
            }
        } else if round > 0 {
            println!("CHUNK {round} {:.3} {:.3}", us[0], us[1]);
        }
    }
    for (_, kernel) in variants {
        g.destroy_kernel(kernel);
    }
    dec.destroy();
    dw.free(&g);
}

mod sort;
