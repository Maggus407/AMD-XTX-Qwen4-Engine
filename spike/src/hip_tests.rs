//! HIP side of the spike: A1–A5, B1–B4.
use crate::common::*;
use crate::hip::*;
use crate::kargs;
use std::ffi::c_void;
use std::ptr::null_mut;
use std::time::Instant;

static HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spike.hsaco"));
const SAMPLES: usize = 7;

pub fn run(which: &str) {
    let h = Hip::new();
    let m = h.module(HSACO);
    let all = which == "all";
    if all || which == "a" { launch_tests(&h, m); }
    if all || which == "a5" { copy_tests(&h); }
    if all || which == "b1" { bandwidth(&h, m); }
    if all || which == "b" { matvec(&h, m); }
    if all || which == "d" { wmma(&h, m); }
}

fn launch_tests(h: &Hip, m: Ptr) {
    let fe = h.func(m, "k_empty");
    let fc = h.func(m, "k_chain");
    let (e0, e1) = (h.event(), h.event());
    // warm-up
    for _ in 0..20000 { h.launch(fe, 1, 32, &mut []); }
    h.sync();

    // A1: 10,000 back-to-back launches, one sync at the end
    let n = 10_000;
    let (mut host, mut gpu) = (vec![], vec![]);
    for _ in 0..SAMPLES {
        h.sync();
        let t = Instant::now();
        h.record(e0);
        for _ in 0..n { h.launch(fe, 1, 32, &mut []); }
        h.record(e1);
        let th = t.elapsed().as_secs_f64();
        h.sync();
        host.push(th * 1e6 / n as f64);
        gpu.push(h.elapsed_ms(e0, e1) * 1e3 / n as f64);
    }
    row("A1", "hip", "empty host-enqueue", "us/launch", &stats(&mut host));
    row("A1", "hip", "empty gpu", "us/launch", &stats(&mut gpu));

    // A2: launch + sync round trip
    let mut rt = vec![];
    for _ in 0..2000 {
        let t = Instant::now();
        h.launch(fe, 1, 32, &mut []);
        h.sync();
        rt.push(t.elapsed().as_secs_f64() * 1e6);
    }
    let s = stats(&mut rt);
    println!("A2\thip\tround trip\tus (min/med/p99)\t{:.2}\t{:.2}\t{:.2}", s.min, s.med, s.p99);

    // A3: graph of 1,000 empty launches
    let graph_of = |f: &mut dyn FnMut()| -> Ptr {
        unsafe {
            ck((h.a.hipStreamBeginCapture)(h.stream, 0), "capture");
            f();
            let mut g = null_mut();
            ck((h.a.hipStreamEndCapture)(h.stream, &mut g), "endcap");
            let mut ge = null_mut();
            ck((h.a.hipGraphInstantiate)(&mut ge, g, null_mut(), null_mut(), 0), "inst");
            ge
        }
    };
    let ge = graph_of(&mut || for _ in 0..1000 { h.launch(fe, 1, 32, &mut []); });
    let mut gpu = vec![];
    let mut host = vec![];
    for _ in 0..3 { unsafe { ck((h.a.hipGraphLaunch)(ge, h.stream), "gl") }; }
    h.sync();
    for _ in 0..SAMPLES {
        let t = Instant::now();
        h.record(e0);
        for _ in 0..10 { unsafe { ck((h.a.hipGraphLaunch)(ge, h.stream), "gl") }; }
        h.record(e1);
        h.sync();
        host.push(t.elapsed().as_secs_f64() * 1e6 / 10000.0);
        gpu.push(h.elapsed_ms(e0, e1) * 1e3 / 10000.0);
    }
    row("A3", "hip", "graph empty wall", "us/launch", &stats(&mut host));
    row("A3", "hip", "graph empty gpu", "us/launch", &stats(&mut gpu));

    // A4: dependent chain (ping-pong buffers), stream order only
    let a = h.malloc(256);
    let b = h.malloc(256);
    unsafe { ck((h.a.hipMemsetAsync)(a, 0, 256, h.stream), "ms"); ck((h.a.hipMemsetAsync)(b, 0, 256, h.stream), "ms"); }
    let mut chain = || {
        for i in 0..1000 {
            let (src, dst) = if i % 2 == 0 { (a, b) } else { (b, a) };
            let mut ar = kargs!(src, dst);
            h.launch(fc, 1, 32, &mut ar);
        }
    };
    let mut gpu = vec![];
    for _ in 0..SAMPLES {
        h.sync();
        h.record(e0);
        chain();
        h.record(e1);
        h.sync();
        gpu.push(h.elapsed_ms(e0, e1) * 1e3 / 1000.0);
    }
    row("A4", "hip", "chain stream", "us/launch", &stats(&mut gpu));
    let mut out = [0u32; 1];
    h.d2h(&mut out, a);
    eprintln!("A4 chain value check: {} (expect multiple of 1000)", out[0]);
    let ge = graph_of(&mut chain);
    let mut gpu = vec![];
    for _ in 0..SAMPLES {
        h.record(e0);
        unsafe { ck((h.a.hipGraphLaunch)(ge, h.stream), "gl") };
        h.record(e1);
        h.sync();
        gpu.push(h.elapsed_ms(e0, e1) * 1e3 / 1000.0);
    }
    row("A4", "hip", "chain graph", "us/launch", &stats(&mut gpu));
}

fn copy_tests(h: &Hip) {
    for &sz in &[4096usize, 1 << 20] {
        let hp = h.host_malloc(sz);
        let dp = h.malloc(sz);
        for (dir, name) in [(H2D, "h2d"), (D2H, "d2h")] {
            let mut v = vec![];
            for i in 0..1100 {
                let t = Instant::now();
                unsafe {
                    if dir == H2D { ck((h.a.hipMemcpyAsync)(dp, hp, sz, H2D, h.stream), "cpy") }
                    else { ck((h.a.hipMemcpyAsync)(hp, dp, sz, D2H, h.stream), "cpy") }
                }
                h.sync();
                if i >= 100 { v.push(t.elapsed().as_secs_f64() * 1e6); }
            }
            let s = stats(&mut v);
            println!("A5\thip\tmemcpyAsync {name} {} pinned\tus (min/med/p99)\t{:.2}\t{:.2}\t{:.2}",
                     if sz == 4096 { "4KiB" } else { "1MiB" }, s.min, s.med, s.p99);
        }
    }
}

fn bandwidth(h: &Hip, m: Ptr) {
    let f = h.func(m, "k_bw");
    let bytes: usize = N_ROWS * ROW_BYTES;
    let p = h.malloc(bytes);
    unsafe { ck((h.a.hipMemsetAsync)(p, 1, bytes, h.stream), "ms") };
    let out = h.malloc(1 << 20);
    let n16 = bytes / 16;
    let (e0, e1) = (h.event(), h.event());
    for &grid in &[96u32 * 4, 96 * 8, 96 * 16, 96 * 32, 96 * 64] {
        let mut ar = kargs!(p, n16, out);
        let t = Instant::now();
        while t.elapsed().as_secs_f64() < 1.0 { h.launch(f, grid, 256, &mut ar); h.sync(); }
        let mut v = vec![];
        for _ in 0..SAMPLES {
            h.record(e0);
            h.launch(f, grid, 256, &mut ar);
            h.record(e1);
            v.push(bytes as f64 / (h.elapsed_ms(e0, e1) * 1e-3) / 1e9);
        }
        row("B1", "hip", &format!("stream-sum grid={grid}"), "GB/s", &stats(&mut v));
    }
    unsafe { (h.a.hipFree)(p); (h.a.hipFree)(out); }
}

fn matvec(h: &Hip, m: Ptr) {
    let d = make_data(N_ROWS);
    let nib = h.malloc(d.nib.len());
    let sc = h.malloc(d.sc.len() * 2);
    let x = h.malloc(K * 4);
    let xq = h.malloc(K);
    let xs = h.malloc(K / 32 * 4);
    let xsum = h.malloc(K / 32 * 4);
    let y = h.malloc(N_ROWS * 4);
    h.h2d(nib, &d.nib);
    h.h2d(sc, &d.sc);
    h.h2d(x, &d.x);
    h.h2d(xq, &d.xq);
    h.h2d(xs, &d.xs);
    h.h2d(xsum, &d.xsum);
    let bytes = (N_ROWS * ROW_BYTES) as f64;
    let (e0, e1) = (h.event(), h.event());
    let mut yh = vec![0f32; N_ROWS];
    let nrows = N_ROWS as u32;

    let mut best: (f64, String) = (0.0, String::new());
    for (kind, tprs) in [("f32", &[8u32, 16, 32, 64][..]), ("i8", &[16u32, 32, 64][..])] {
        for &tpr in tprs {
            let name = format!("k_mv_{kind}_t{tpr}");
            let f = h.func(m, &name);
            let rpb = 256 / tpr;
            let launch = |row0: u32, rows: u32| {
                let grid = rows.div_ceil(rpb);
                let end = row0 + rows;
                if kind == "f32" {
                    let mut ar = kargs!(nib, sc, x, y, row0, end);
                    h.launch(f, grid, 256, &mut ar);
                } else {
                    let mut ar = kargs!(nib, sc, xq, xs, xsum, y, row0, end);
                    h.launch(f, grid, 256, &mut ar);
                }
            };
            unsafe { ck((h.a.hipMemsetAsync)(y, 0, N_ROWS * 4, h.stream), "ms") };
            launch(0, nrows);
            h.sync();
            h.d2h(&mut yh, y);
            let ok = check_rows(&name, &yh, &d, kind == "i8");
            let t = Instant::now();
            while t.elapsed().as_secs_f64() < 1.0 { launch(0, nrows); h.sync(); }
            let mut v = vec![];
            for _ in 0..SAMPLES {
                h.record(e0);
                launch(0, nrows);
                h.record(e1);
                v.push(bytes / (h.elapsed_ms(e0, e1) * 1e-3) / 1e9);
            }
            let s = stats(&mut v);
            row(if kind == "f32" { "B2" } else { "B3" }, "hip", &format!("{name}{}", if ok { "" } else { " WRONG" }), "GB/s", &s);
            if s.med > best.0 && kind == "f32" { best = (s.med, name.clone()); }

            // B4: same work split into 800 launches
            let per = (N_ROWS / N_SPLIT) as u32;
            let mut v = vec![];
            for _ in 0..SAMPLES {
                h.sync();
                h.record(e0);
                for i in 0..N_SPLIT as u32 {
                    let r0 = i * per;
                    let rows = if i == N_SPLIT as u32 - 1 { nrows - r0 } else { per };
                    launch(r0, rows);
                }
                h.record(e1);
                v.push(bytes / (h.elapsed_ms(e0, e1) * 1e-3) / 1e9);
            }
            row("B4", "hip", &format!("{name} x800 stream"), "GB/s", &stats(&mut v));
            // B4 graph variant
            let ge = unsafe {
                ck((h.a.hipStreamBeginCapture)(h.stream, 0), "capture");
                for i in 0..N_SPLIT as u32 {
                    let r0 = i * per;
                    let rows = if i == N_SPLIT as u32 - 1 { nrows - r0 } else { per };
                    launch(r0, rows);
                }
                let mut g = null_mut();
                ck((h.a.hipStreamEndCapture)(h.stream, &mut g), "endcap");
                let mut ge: *mut c_void = null_mut();
                ck((h.a.hipGraphInstantiate)(&mut ge, g, null_mut(), null_mut(), 0), "inst");
                ge
            };
            let mut v = vec![];
            for _ in 0..SAMPLES {
                h.record(e0);
                unsafe { ck((h.a.hipGraphLaunch)(ge, h.stream), "gl") };
                h.record(e1);
                v.push(bytes / (h.elapsed_ms(e0, e1) * 1e-3) / 1e9);
            }
            row("B4", "hip", &format!("{name} x800 graph"), "GB/s", &stats(&mut v));
        }
    }
    // B4 alt: alternate two different kernels (t16 / t32) every launch
    for kind in ["f32", "i8"] {
        let fa = h.func(m, &format!("k_mv_{kind}_t16"));
        let fb = h.func(m, &format!("k_mv_{kind}_t32"));
        let per = (N_ROWS / N_SPLIT) as u32;
        let mut v = vec![];
        for s in 0..SAMPLES + 3 {
            h.sync();
            h.record(e0);
            for i in 0..N_SPLIT as u32 {
                let (f, rpb) = if i % 2 == 0 { (fa, 16u32) } else { (fb, 8u32) };
                let r0 = i * per;
                let end = if i == N_SPLIT as u32 - 1 { nrows } else { r0 + per };
                if kind == "f32" { let mut ar = kargs!(nib, sc, x, y, r0, end); h.launch(f, (end - r0).div_ceil(rpb), 256, &mut ar); }
                else { let mut ar = kargs!(nib, sc, xq, xs, xsum, y, r0, end); h.launch(f, (end - r0).div_ceil(rpb), 256, &mut ar); }
            }
            h.record(e1);
            let g = bytes / (h.elapsed_ms(e0, e1) * 1e-3) / 1e9;
            if s >= 3 { v.push(g); }
        }
        row("B4", "hip", &format!("k_mv_{kind} t16/t32 alternating x800 stream"), "GB/s", &stats(&mut v));
    }
    eprintln!("best f32 mat-vec: {} at {:.0} GB/s", best.1, best.0);
}

fn wmma(h: &Hip, m: Ptr) {
    let (e0, e1) = (h.event(), h.event());
    let out = h.malloc(1024);
    // peak issue rate
    for (name, ops_per) in [("k_wmma_peak_f16", 2.0 * 16.0 * 16.0 * 16.0), ("k_wmma_peak_iu8", 2.0 * 16.0 * 16.0 * 16.0), ("k_wmma_peak_iu4", 2.0 * 16.0 * 16.0 * 16.0)] {
        let f = h.func(m, name);
        let iters: i32 = 20000;
        let grid = 96 * 2 * 8u32; // 8 blocks of 8 waves per SIMD pair
        let mut ar = kargs!(out, iters);
        h.launch(f, grid, 256, &mut ar); h.sync();
        let mut v = vec![];
        for _ in 0..SAMPLES {
            h.record(e0); h.launch(f, grid, 256, &mut ar); h.record(e1);
            let t = h.elapsed_ms(e0, e1) * 1e-3;
            v.push(ops_per * 4.0 * iters as f64 * (grid as f64 * 8.0) / t / 1e12);
        }
        row(if name.contains("f16") { "D2" } else { "D4" }, "hip", &format!("{name} (register only)"), "TFLOPS/TOPS", &stats(&mut v));
    }
    // GEMM 512x8192x2048
    let g = make_gemm();
    let a = h.malloc(g.a.len() * 2);
    let b = h.malloc(g.b.len() * 2);
    let c = h.malloc(GM * GN * 4);
    h.h2d(a, &g.a);
    h.h2d(b, &g.b);
    let f = h.func(m, "k_wmma_gemm");
    let (mm, nn, kk) = (GM as i32, GN as i32, GK as i32);
    let mut ar = kargs!(a, b, c, mm, nn, kk);
    unsafe { ck((h.a.hipModuleLaunchKernel)(f, (GN / 64) as u32, (GM / 64) as u32, 1, 128, 1, 1, 0, h.stream, ar.as_mut_ptr(), null_mut()), "gemm") };
    h.sync();
    let mut ch = vec![0f32; GM * GN];
    h.d2h(&mut ch, c);
    let ok = check_gemm("hip", &ch, &g);
    let mut v = vec![];
    for _ in 0..SAMPLES + 3 {
        h.record(e0);
        unsafe { ck((h.a.hipModuleLaunchKernel)(f, (GN / 64) as u32, (GM / 64) as u32, 1, 128, 1, 1, 0, h.stream, ar.as_mut_ptr(), null_mut()), "gemm") };
        h.record(e1);
        v.push(2.0 * (GM * GN * GK) as f64 / (h.elapsed_ms(e0, e1) * 1e-3) / 1e12);
    }
    let mut v = v.split_off(3);
    row("D2", "hip", &format!("k_wmma_gemm 512x8192x2048 no-LDS{}", if ok { "" } else { " WRONG" }), "TFLOPS", &stats(&mut v));
}
