//! Cold K/V read cost (TODO T0): `attn_sparse` on a Q8_0 cache of 131072 cells that lies in host memory
//! (GTT, read by the shader through its device address, over PCIe) against the same cells on the card.
//! Same partials bit for bit; then µs per dispatch for 1–4 columns with (a) 512 blocks drawn evenly from
//! the whole depth, a different draw for every dispatch of the chain, and (b) the 512 most recent blocks;
//! then the copy rates card → host (the mirror of completed cells) and host → card (a ring refill).
//! Synthetic cells, no model file.
//! `cargo test -p engine --release --test kv_host -- --ignored --nocapture`

use engine::attn::{AttnKernels, N_CHUNKS, TOP_BLOCKS};
use gpu::{Gpu, Heap, Staging};
use reference::ops::f32_to_f16;
use std::time::Instant;

const C: u64 = 4;
const CELLS: u64 = 131072;
/// Bytes of one plane: Q8_0, 272 B per (cell, kv head).
const PLANE: u64 = CELLS * 544;
/// Dispatches per timing chain, each with its own selection.
const REPS: usize = 20;
/// Position of column 0: 32,766 whole blocks before it, 1 … 4 tail cells over the columns.
const POS: u32 = 131064;

#[test]
#[ignore = "needs the GPU"]
fn kv_host_vs_device() {
    let k = TOP_BLOCKS as usize;
    let nch = N_CHUNKS as usize;
    let g = Gpu::new().unwrap();
    let ak = AttnKernels::with_forms(&g, false, false).unwrap();
    let mut st = Staging::new(&g, 1 << 22).unwrap();
    let mut ar = g.arena(Heap::Bar, 8 << 20).unwrap();
    let mut a = |n: u64| ar.alloc(n).unwrap().addr;
    let step = a(256);
    let sel_words = C * (k as u64 + 4);
    let sels: Vec<u64> = (0..REPS + 1).map(|_| a(sel_words * 4)).collect();
    let q = a(C * 4096 * 4);
    let part_n = C as usize * 16 * nch * 258;
    let part = a(part_n as u64 * 4);
    let base = ar.buffer.addr;

    let mut seed = 7u32;
    let mut rnd = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    // K plane then V plane: 8 f16 scales, 256 i8 per (cell, kv head)
    let mut cells = Vec::with_capacity(2 * PLANE as usize);
    for _ in 0..2 * CELLS * 2 {
        for _ in 0..8 {
            cells.extend(f32_to_f16(0.004 + rnd() * 0.03).to_le_bytes());
        }
        cells.extend((0..256).map(|_| (rnd() * 256.0) as u8));
    }
    let dev = g.buffer(Heap::Device, 2 * PLANE).unwrap();
    let mut host = g.buffer(Heap::Host, 2 * PLANE).unwrap();
    st.upload(&g, &dev, 0, &cells).unwrap();
    st.flush(&g).unwrap();
    unsafe { host.bytes_mut() }.copy_from_slice(&cells);
    drop(cells);

    let put = |st: &mut Staging, at: u64, b: &[u8]| {
        st.upload(&g, &ar.buffer, at - base, b).unwrap();
        st.flush(&g).unwrap();
    };
    let words = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let qv: Vec<f32> = (0..C as usize * 4096)
        .map(|_| (rnd() - 0.5) * 6.0)
        .collect();
    put(
        &mut st,
        q,
        &qv.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
    );
    put(&mut st, step, &POS.to_le_bytes());
    // selections of every column: 512 ascending blocks, drawn evenly below the column's block count
    // (`recent` = false) or the last 512
    let mut selection = |recent: bool| -> Vec<u32> {
        let mut sv = vec![0u32; sel_words as usize];
        for c in 0..C as usize {
            let nv = (POS as usize + c + 1) / 4;
            let mut ids: Vec<u32> = if recent {
                (nv as u32 - k as u32..nv as u32).collect()
            } else {
                let mut all: Vec<u32> = (0..nv as u32).collect();
                for i in 0..k {
                    let j = i + (rnd() * (nv - i) as f32) as usize;
                    all.swap(i, j.min(nv - 1));
                }
                all.truncate(k);
                all
            };
            ids.sort_unstable();
            sv[c * (k + 4)..][..k].copy_from_slice(&ids);
            sv[c * (k + 4) + k] = k as u32;
        }
        sv
    };
    let caches = [("card", dev.addr), ("host", host.addr)];
    let sparse = |rec: &mut gpu::Recorder<'_>, sel: u64, at: u64, cols: u32| {
        ak.record_sparse(
            rec,
            step,
            sel,
            sel + k as u64 * 4,
            q,
            (at, at + PLANE, true),
            part,
            cols,
        );
    };

    // 1. the same bits from either memory
    for recent in [false, true] {
        put(&mut st, sels[0], &words(&selection(recent)));
        for cols in 1..=C as u32 {
            let run = |at: u64| {
                let mut rec = g.record(false).unwrap();
                rec.fill(&ar.buffer, part - base, part_n as u64 * 4, 0);
                rec.barrier();
                sparse(&mut rec, sels[0], at, cols);
                rec.barrier_host();
                g.run(&rec.finish().unwrap()).unwrap();
                let mut b = vec![0u8; part_n * 4];
                g.download(&ar.buffer, part - base, &mut b).unwrap();
                b
            };
            let (want, got) = (run(caches[0].1), run(caches[1].1));
            assert!(
                want.iter().any(|&x| x != 0),
                "the partials of the card cache are empty"
            );
            assert!(
                got == want,
                "recent {recent} cols {cols}: host cells give other partials than card cells"
            );
        }
    }
    println!(
        "kv_host: partials from host memory = from the card, bit for bit (even / recent × 1–4 columns)"
    );

    // 2. µs per dispatch
    let min_of = |c: &gpu::Commands, n: usize| {
        let mut v: Vec<f64> = (0..n)
            .map(|_| g.run(c).unwrap().unwrap().total_us)
            .collect();
        v.sort_by(f64::total_cmp);
        v[0]
    };
    // bytes one column reads: 2,048 selected cells + its tail, both kv heads, K and V
    let col_bytes = |c: u32| (k as u64 * 4 + (POS as u64 + c as u64 + 1) % 4) * 2 * 272 * 2;
    for pass in 0..3 {
        for recent in [false, true] {
            for s in &sels[1..] {
                put(&mut st, *s, &words(&selection(recent)));
            }
            let mut us = [[0f64; C as usize]; 2];
            for (ci, (_, at)) in caches.iter().enumerate() {
                for cols in 1..=C as u32 {
                    let mut rec = g.record_span().unwrap();
                    for s in &sels[1..] {
                        sparse(&mut rec, *s, *at, cols);
                        rec.barrier();
                    }
                    let c = rec.finish().unwrap();
                    us[ci][cols as usize - 1] = min_of(&c, 7) / REPS as f64;
                }
            }
            for (ci, (name, _)) in caches.iter().enumerate() {
                let mut line = format!(
                    "pass {pass} {} blocks, cells on the {name}, us per dispatch:",
                    if recent { "recent" } else { "even  " }
                );
                for (i, u) in us[ci].iter().enumerate() {
                    line += &format!("  {}: {u:.1}", i + 1);
                }
                println!("{line}");
            }
            let mut line =
                "       host − card, us per column | GB/s of the extra time:".to_string();
            for cols in 1..=C as u32 {
                let d = us[1][cols as usize - 1] - us[0][cols as usize - 1];
                let bytes: u64 = (0..cols).map(col_bytes).sum();
                line += &format!(
                    "  {cols}: {:.1} | {:.1}",
                    d / cols as f64,
                    bytes as f64 / 1e3 / d.max(1e-9)
                );
            }
            println!("{line}");
        }
    }

    // 3. copies: the mirror of completed cells (card → host) and a ring refill (host → card)
    for mib in [1u64, 12, 64] {
        let n = mib << 20;
        let wall = |f: &dyn Fn()| {
            (0..5)
                .map(|_| {
                    let t = Instant::now();
                    f();
                    t.elapsed().as_secs_f64()
                })
                .fold(f64::MAX, f64::min)
        };
        let out = wall(&|| g.once(|r| r.copy(&dev, 0, &host, 0, n)).unwrap());
        let back = wall(&|| g.once(|r| r.copy(&host, 0, &dev, 0, n)).unwrap());
        println!(
            "copy {mib:>2} MiB: card → host {:.0} us ({:.1} GB/s), host → card {:.0} us ({:.1} GB/s)",
            out * 1e6,
            n as f64 / 1e9 / out,
            back * 1e6,
            n as f64 / 1e9 / back
        );
    }

    st.destroy(&g);
    ak.destroy(&g);
    g.free(dev);
    g.free(host);
    g.free(ar.buffer);
}
