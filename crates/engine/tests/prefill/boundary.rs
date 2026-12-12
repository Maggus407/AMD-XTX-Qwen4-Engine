//! A query at the end of a chunk must give the same answer when one
//! more token follows it. Keep the allocation and all previous chunks fixed.
use super::*;

#[test]
#[ignore = "needs the GPU and model"]
fn q8_causal_prefix() {
    let c = setup(2150);
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &c.w.model, 1 << 30).unwrap();
    let mut dec = Decoder::with_kv(
        &g,
        &dw,
        131072,
        c.w.cfg.rms_eps,
        c.w.cfg.rope_freq_base as f32,
        false,
        true,
    )
    .unwrap();
    dec.set_pf_sel_dump(true).unwrap();
    let run = |dec: &mut Decoder, len: usize| {
        dec.reset().unwrap();
        for (start, n) in [(0, 1024), (1024, 1024), (2048, len)] {
            dec.prefill(
                &c.ids[start..start + n],
                start as u32,
                &c.ples(start, n),
                false,
            )
            .unwrap();
        }
        let rows: Vec<_> = (0..101).map(|i| dec.prefill_residual(i).unwrap()).collect();
        (rows, dec.pf_sel().unwrap())
    };
    let (alone, a) = run(&mut dec, 101);
    let (paired, b) = run(&mut dec, 102);
    dec.destroy();
    dw.free(&g);
    let selected = &a[100][0];
    assert_eq!(selected, &b[100][0]);
    assert_eq!(selected.len(), 512);
    // Reconstruct the original paired shader's block order at layer 3.
    // Positions 2148 and 2149 have a common partial tail block.
    let mut union = selected.clone();
    union.extend(&b[101][0]);
    union.sort_unstable();
    union.dedup();
    let shifted = selected
        .iter()
        .enumerate()
        .filter(|(i, block)| union.binary_search(block).unwrap() / 32 != i / 32)
        .count();
    println!(
        "position 2148: {} selected, {} in union before tail, {shifted} cross a 128-cell partial",
        selected.len(),
        union.len()
    );
    assert!(shifted > 0, "fixture must exercise different block groups");
    for (i, (x, y)) in alone.iter().zip(paired).enumerate() {
        let different = x
            .iter()
            .zip(y)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            different,
            0,
            "residual words changed at position {}",
            2048 + i
        );
    }
}
