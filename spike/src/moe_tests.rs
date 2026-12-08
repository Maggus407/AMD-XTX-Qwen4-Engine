//! C1/C2/C3: MoE FFN block for one decode token, unfused (7 launches) vs fused (3 launches),
//! chained over 40 layers that cycle through 8 distinct weight sets (3.6 GB, larger than the 96 MB Infinity Cache).
use crate::common::{f16_to_f32, row, stats};
use crate::hip::{ck, Hip, Ptr};
use crate::kargs;
use crate::spv;
use crate::vk::{as_bytes, Buf, Vk};
use ash::vk as avk;
use std::ptr::null_mut;

const D: usize = 2048;
const FF: usize = 512;
const NE: usize = 256;
const TOPK: usize = 8;
const SETS: usize = 8;
const LAYERS: usize = 40;
const SAMPLES: usize = 7;

struct MatH { nib: Vec<u8>, sc: Vec<u16>, k: usize }
struct Set { r: MatH, gu: MatH, dn: MatH }

fn splitmix(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

fn mat(rows: usize, k: usize, seed: u64, sc_exp: u16) -> MatH {
    let mut nib = vec![0u8; rows * k / 2];
    let chunks: Vec<&mut [u8]> = nib.chunks_mut(32 << 20).collect();
    std::thread::scope(|s| {
        for (i, c) in chunks.into_iter().enumerate() {
            s.spawn(move || {
                let mut st = seed ^ ((i as u64 + 1) * 0x9E37_79B9);
                for w in c.chunks_mut(8) { let r = splitmix(&mut st).to_le_bytes(); w.copy_from_slice(&r[..w.len()]); }
            });
        }
    });
    let mut st = seed.wrapping_mul(31);
    let sc = (0..rows * k / 32).map(|_| (sc_exp << 10) | (splitmix(&mut st) as u16 & 1023)).collect();
    MatH { nib, sc, k }
}

fn make_sets() -> Vec<Set> {
    let t = std::time::Instant::now();
    let v: Vec<Set> = (0..SETS as u64).map(|s| Set {
        r: mat(NE, D, 1000 + s, 7),
        gu: mat(NE * 2 * FF, D, 2000 + s, 7),
        dn: mat(NE * D, FF, 3000 + s, 8),
    }).collect();
    let bytes: usize = v.iter().map(|s| s.r.nib.len() + s.gu.nib.len() + s.dn.nib.len() + 2 * (s.r.sc.len() + s.gu.sc.len() + s.dn.sc.len())).sum();
    eprintln!("moe data: {SETS} sets, {:.2} GB, {:.1} s", bytes as f64 / 1e9, t.elapsed().as_secs_f64());
    v
}

fn x0() -> Vec<f32> {
    let mut s = 99u64;
    let x: Vec<f32> = (0..D).map(|_| ((splitmix(&mut s) % 2001) as f32 - 1000.0) / 1000.0).collect();
    let r = (x.iter().map(|v| v * v).sum::<f32>() / D as f32 + 1e-6).sqrt();
    x.iter().map(|v| v / r).collect()
}

fn dot(m: &MatH, row: usize, x: &[f32]) -> f32 {
    let k = m.k;
    let mut acc = 0f64;
    for b in 0..k / 32 {
        let s = f16_to_f32(m.sc[row * k / 32 + b]) as f64;
        let mut part = 0f64;
        for j in 0..16 {
            let byte = m.nib[row * k / 2 + b * 16 + j];
            part += ((byte & 15) as f64 - 8.0) * x[b * 32 + 2 * j] as f64 + ((byte >> 4) as f64 - 8.0) * x[b * 32 + 2 * j + 1] as f64;
        }
        acc += s * part;
    }
    acc as f32
}

/// CPU reference of one layer: returns (selected experts, new x).
fn cpu_layer(s: &Set, x: &[f32]) -> (Vec<usize>, Vec<f32>) {
    let logits: Vec<f32> = (0..NE).map(|r| dot(&s.r, r, x)).collect();
    let mut idx: Vec<usize> = (0..NE).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap().then(a.cmp(&b)));
    let sel: Vec<usize> = idx[..TOPK].to_vec();
    let m = logits[sel[0]];
    let e: Vec<f32> = sel.iter().map(|&i| (logits[i] - m).exp()).collect();
    let sum: f32 = e.iter().sum();
    let w: Vec<f32> = e.iter().map(|v| v / sum).collect();
    let mut y = x.to_vec();
    for (k, &ex) in sel.iter().enumerate() {
        let h: Vec<f32> = (0..FF).map(|j| {
            let g = dot(&s.gu, ex * 2 * FF + 2 * j, x);
            let u = dot(&s.gu, ex * 2 * FF + 2 * j + 1, x);
            g / (1.0 + (-g).exp()) * u
        }).collect();
        for d in 0..D { y[d] += w[k] * dot(&s.dn, ex * D + d, &h); }
    }
    let r = 1.0 / (y.iter().map(|v| v * v).sum::<f32>() / D as f32 + 1e-6).sqrt();
    (sel, y.iter().map(|v| v * r).collect())
}

fn compare(name: &str, got: &[f32], sel_got: &[i32], want: &(Vec<usize>, Vec<f32>)) -> bool {
    let mut gs: Vec<usize> = sel_got.iter().map(|&v| v as usize).collect();
    let mut ws = want.0.clone();
    gs.sort(); ws.sort();
    let maxerr = got.iter().zip(&want.1).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let ok = gs == ws && maxerr < 1e-3;
    eprintln!("{name}: experts {} max abs err {maxerr:.2e} {}", if gs == ws { "match" } else { "DIFFER" }, if ok { "OK" } else { "FAIL" });
    ok
}

fn layer_bytes(s: &Set) -> f64 {
    let rb = s.r.nib.len() + s.r.sc.len() * 2;
    let gub = (s.gu.nib.len() + s.gu.sc.len() * 2) / NE * TOPK;
    let dnb = (s.dn.nib.len() + s.dn.sc.len() * 2) / NE * TOPK;
    (rb + gub + dnb) as f64
}

// ---------------- HIP ----------------
static MOE_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/moe.hsaco"));
#[repr(C)] #[derive(Clone, Copy)] struct MatD { nib: Ptr, sc: Ptr }

pub fn hip() {
    let h = Hip::new();
    let m = h.module(MOE_HSACO);
    let sets = make_sets();
    let up = |mh: &MatH| -> MatD {
        let n = h.malloc(mh.nib.len()); h.h2d(n, &mh.nib);
        let s = h.malloc(mh.sc.len() * 2); h.h2d(s, &mh.sc);
        MatD { nib: n, sc: s }
    };
    let dsets: Vec<(MatD, MatD, MatD)> = sets.iter().map(|s| (up(&s.r), up(&s.gu), up(&s.dn))).collect();
    let x = h.malloc(D * 4);
    let logits = h.malloc(NE * 4);
    let sel = h.malloc(64);
    let wts = h.malloc(64);
    let gu = h.malloc(TOPK * 2 * FF * 4);
    let hh = h.malloc(TOPK * FF * 4);
    let dn = h.malloc(TOPK * D * 4);
    let y = h.malloc(D * 4);
    let ctr = h.malloc(64);
    unsafe { ck((h.a.hipMemsetAsync)(ctr, 0, 64, h.stream), "ms") };
    let f = |n: &str| h.func(m, n);
    let (c1r, c1t, c1g, c1s, c1d, c1c, c1n) = (f("c1_router"), f("c1_topk"), f("c1_gateup"), f("c1_silu"), f("c1_down"), f("c1_combine"), f("c1_norm"));
    let (c2a, c2b, c2c) = (f("c2_router_topk"), f("c2_gateup_silu"), f("c2_down_combine_norm"));
    let xs = x0();

    let c1 = |l: usize| {
        let (r, g, d) = dsets[l % SETS];
        h.launch(c1r, (NE / 8) as u32, 256, &mut kargs!(r, x, logits));
        h.launch(c1t, 1, 256, &mut kargs!(logits, sel, wts));
        h.launch(c1g, (TOPK * 2 * FF / 8) as u32, 256, &mut kargs!(g, sel, x, gu));
        h.launch(c1s, (TOPK * FF / 256) as u32, 256, &mut kargs!(gu, hh));
        h.launch(c1d, (TOPK * D / 16) as u32, 256, &mut kargs!(d, sel, hh, dn));
        h.launch(c1c, (D / 256) as u32, 256, &mut kargs!(x, dn, wts, y));
        h.launch(c1n, 1, 256, &mut kargs!(y, x));
    };
    let c2 = |l: usize| {
        let (r, g, d) = dsets[l % SETS];
        h.launch(c2a, (NE / 8) as u32, 256, &mut kargs!(r, x, logits, sel, wts, ctr));
        h.launch(c2b, (TOPK * FF / 8) as u32, 256, &mut kargs!(g, sel, x, hh));
        h.launch(c2c, (D / 16) as u32, 256, &mut kargs!(d, sel, wts, hh, x, y, ctr));
    };
    let want = cpu_layer(&sets[0], &xs);
    let bytes: f64 = (0..LAYERS).map(|l| layer_bytes(&sets[l % SETS])).sum();
    let (e0, e1) = (h.event(), h.event());
    for (name, launches, run) in [("C1 unfused", 7, &c1 as &dyn Fn(usize)), ("C2 fused", 3, &c2 as &dyn Fn(usize))] {
        h.h2d(x, &xs);
        run(0);
        h.sync();
        let mut got = vec![0f32; D]; h.d2h(&mut got, x);
        let mut sg = vec![0i32; TOPK]; h.d2h(&mut sg, sel);
        let ok = compare(&format!("hip {name}"), &got, &sg, &want);
        let mut v = vec![];
        for s in 0..SAMPLES + 5 {
            h.h2d(x, &xs);
            h.record(e0);
            for l in 0..LAYERS { run(l); }
            h.record(e1);
            let us = h.elapsed_ms(e0, e1) * 1e3 / LAYERS as f64;
            if s >= 5 { v.push(us); }
        }
        let st = stats(&mut v);
        row("C", "hip", &format!("{name} ({launches} launches/block){}", if ok { "" } else { " WRONG" }), "us/block", &st);
        println!("C\thip\t{name} effective\tGB/s\t{:.0}\t{:.0}\t{:.0}", bytes / LAYERS as f64 / (st.max * 1e-6) / 1e9, bytes / LAYERS as f64 / (st.med * 1e-6) / 1e9, bytes / LAYERS as f64 / (st.min * 1e-6) / 1e9);
    }

    // C3: grid barriers
    let fa = f("c3_atomic_barrier");
    let fg = f("c3_grid_sync");
    let iters: i32 = 10000;
    for grid in [96u32, 192] {
        unsafe { ck((h.a.hipMemsetAsync)(ctr, 0, 64, h.stream), "ms") };
        let mut v = vec![];
        for _ in 0..5 {
            unsafe { ck((h.a.hipMemsetAsync)(ctr, 0, 64, h.stream), "ms") };
            h.record(e0);
            h.launch(fa, grid, 256, &mut kargs!(ctr, iters));
            h.record(e1);
            v.push(h.elapsed_ms(e0, e1) * 1e3 / iters as f64);
        }
        row("C3", "hip", &format!("atomic grid barrier, {grid} blocks"), "us/barrier", &stats(&mut v));
        let mut v = vec![];
        let mut okc = true;
        for _ in 0..5 {
            h.record(e0);
            let mut ar = kargs!(iters, ctr);
            let e = unsafe { (h.a.hipModuleLaunchCooperativeKernel)(fg, grid, 1, 1, 256, 1, 1, 0, h.stream, ar.as_mut_ptr()) };
            if e != 0 { eprintln!("cooperative launch error {e}"); okc = false; break; }
            h.record(e1);
            v.push(h.elapsed_ms(e0, e1) * 1e3 / iters as f64);
        }
        if okc { row("C3", "hip", &format!("cooperative grid.sync, {grid} blocks"), "us/barrier", &stats(&mut v)); }
    }
    let _ = null_mut::<u8>();
}

// ---------------- Vulkan ----------------
pub fn vulkan() {
    let v = Vk::new();
    let sets = make_sets();
    let up = |mh: &MatH| -> (Buf, Buf) {
        let n = v.buffer(mh.nib.len() as u64, false); v.upload(&n, &mh.nib);
        let s = v.buffer((mh.sc.len() * 2) as u64, false); v.upload(&s, as_bytes(&mh.sc));
        (n, s)
    };
    let dsets: Vec<[(Buf, Buf); 3]> = sets.iter().map(|s| [up(&s.r), up(&s.gu), up(&s.dn)]).collect();
    let addr: Vec<[(u64, u64); 3]> = dsets.iter().map(|m| [(v.addr(&m[0].0), v.addr(&m[0].1)), (v.addr(&m[1].0), v.addr(&m[1].1)), (v.addr(&m[2].0), v.addr(&m[2].1))]).collect();
    let mk = |bytes: usize| v.buffer(bytes as u64, false);
    let (x, logits, sel, wts, gu, hh, dn, y, ctr) = (mk(D * 4), mk(NE * 4), mk(64), mk(64), mk(TOPK * 2 * FF * 4), mk(TOPK * FF * 4), mk(TOPK * D * 4), mk(D * 4), mk(64));
    let a = |b: &Buf| v.addr(b);
    let (ax, alog, asel, awts, agu, ah, adn, ay, actr) = (a(&x), a(&logits), a(&sel), a(&wts), a(&gu), a(&hh), a(&dn), a(&y), a(&ctr));
    macro_rules! p { ($n:literal) => { v.pipe(spv!($n), 0, 72, 32, None, &[]) }; }
    let st = [p!("moe1"), p!("moe2"), p!("moe3"), p!("moe4"), p!("moe5"), p!("moe6"), p!("moe7"), p!("moe8"), p!("moe9"), p!("moe10"), p!("moe11")];
    let cb = v.cmd();
    let fence = v.fence();
    let xs = x0();
    let want = cpu_layer(&sets[0], &xs);
    let bytes: f64 = (0..LAYERS).map(|l| layer_bytes(&sets[l % SETS])).sum();

    let disp = |cb: avk::CommandBuffer, i: usize, groups: usize, args: &[u64]| {
        let mut a9 = [0u64; 9];
        a9[..args.len()].copy_from_slice(args);
        v.bind(cb, &st[i]);
        v.push_u64(cb, &st[i], &a9);
        v.dispatch(cb, groups as u32);
        v.barrier_cs(cb);
    };
    let c1 = |cb: avk::CommandBuffer, l: usize| {
        let [(rn, rs), (gn, gs), (dnn, dns)] = addr[l % SETS];
        disp(cb, 0, NE / 8, &[rn, rs, ax, alog]);
        disp(cb, 1, 1, &[alog, asel, awts]);
        disp(cb, 2, TOPK * 2 * FF / 8, &[gn, gs, asel, ax, agu]);
        disp(cb, 3, TOPK * FF / 256, &[agu, ah]);
        disp(cb, 4, TOPK * D / 16, &[dnn, dns, asel, ah, adn]);
        disp(cb, 5, D / 256, &[ax, adn, awts, ay]);
        disp(cb, 6, 1, &[ay, ax]);
    };
    let c2 = |cb: avk::CommandBuffer, l: usize| {
        let [(rn, rs), (gn, gs), (dnn, dns)] = addr[l % SETS];
        disp(cb, 7, NE / 8, &[rn, rs, ax, alog, asel, awts, actr]);
        disp(cb, 8, TOPK * FF / 8, &[gn, gs, asel, ax, ah]);
        disp(cb, 9, D / 16, &[dnn, dns, asel, awts, ah, ax, ay, actr]);
    };
    // zero counter
    v.begin(cb); unsafe { v.dev.cmd_fill_buffer(cb, ctr.buf, 0, avk::WHOLE_SIZE, 0) }; v.end(cb); v.run(cb);
    let xs_b = as_bytes(&xs).to_vec();
    for (name, launches, run) in [("C1 unfused", 7, &c1 as &dyn Fn(avk::CommandBuffer, usize)), ("C2 fused", 3, &c2 as &dyn Fn(avk::CommandBuffer, usize))] {
        v.upload(&x, &xs_b);
        v.begin(cb); run(cb, 0); v.end(cb); v.run(cb);
        let mut got = vec![0f32; D];
        v.download(&x, unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, D * 4) });
        let mut sg = vec![0i32; TOPK];
        v.download(&sel, unsafe { std::slice::from_raw_parts_mut(sg.as_mut_ptr() as *mut u8, TOPK * 4) });
        let ok = compare(&format!("vk {name}"), &got, &sg, &want);
        // timed: 40 layers in one command buffer
        v.begin(cb);
        v.ts_reset(cb);
        v.ts(cb, 0);
        for l in 0..LAYERS { run(cb, l); }
        v.ts(cb, 1);
        v.end(cb);
        let mut s = vec![];
        for i in 0..SAMPLES + 5 {
            v.upload(&x, &xs_b);
            v.submit(&[cb], fence); v.wait_spin(fence);
            let ts = v.ts_read(2);
            if i >= 5 { s.push(v.ts_us(ts[0], ts[1]) / LAYERS as f64); }
        }
        let stt = stats(&mut s);
        row("C", "vk", &format!("{name} ({launches} dispatches/block){}", if ok { "" } else { " WRONG" }), "us/block", &stt);
        println!("C\tvk\t{name} effective\tGB/s\t{:.0}\t{:.0}\t{:.0}", bytes / LAYERS as f64 / (stt.max * 1e-6) / 1e9, bytes / LAYERS as f64 / (stt.med * 1e-6) / 1e9, bytes / LAYERS as f64 / (stt.min * 1e-6) / 1e9);
    }
    // C3: atomic grid barrier
    let iters = 10000u64;
    for grid in [96usize, 192] {
        v.begin(cb);
        unsafe { v.dev.cmd_fill_buffer(cb, ctr.buf, 0, avk::WHOLE_SIZE, 0) };
        v.barrier_all(cb);
        v.ts_reset(cb);
        v.ts(cb, 0);
        let mut a9 = [0u64; 9]; a9[0] = actr; a9[1] = iters;
        v.bind(cb, &st[10]); v.push_u64(cb, &st[10], &a9); v.dispatch(cb, grid as u32);
        v.ts(cb, 1);
        v.end(cb);
        let mut s = vec![];
        for _ in 0..5 { v.submit(&[cb], fence); v.wait_spin(fence); let ts = v.ts_read(2); s.push(v.ts_us(ts[0], ts[1]) / iters as f64); }
        row("C3", "vk", &format!("atomic grid barrier, {grid} workgroups"), "us/barrier", &stats(&mut s));
    }
}
