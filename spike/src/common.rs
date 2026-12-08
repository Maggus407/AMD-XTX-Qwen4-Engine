//! Shared data generation, CPU reference and statistics.
use std::time::Instant;

pub const K: usize = 2048;
pub const ROW_NIB: usize = K / 2; // 1024 B
pub const ROW_SC: usize = K / 32; // 64 scales (f16) = 128 B
pub const ROW_BYTES: usize = ROW_NIB + ROW_SC * 2; // 1152 B
pub const N_ROWS: usize = 2_340_000; // ~2.70 GB, like one decoded token
pub const N_SPLIT: usize = 800;

pub struct Data {
    pub nib: Vec<u8>,
    pub sc: Vec<u16>,
    pub x: Vec<f32>,
    pub xq: Vec<i8>,
    pub xs: Vec<f32>,
    pub xsum: Vec<i32>,
}

fn splitmix(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 31) as u32;
    let m = (h & 1023) as u32;
    let bits = if e == 0 {
        if m == 0 { s << 31 } else {
            // subnormal
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 1024 == 0 { m2 <<= 1; e2 -= 1; }
            (s << 31) | ((e2 as u32) << 23) | ((m2 & 1023) << 13)
        }
    } else if e == 31 { (s << 31) | 0x7f80_0000 | (m << 13) } else { (s << 31) | ((e + 112) << 23) | (m << 13) };
    f32::from_bits(bits)
}

pub fn make_data(n_rows: usize) -> Data {
    let t = Instant::now();
    let mut nib = vec![0u8; n_rows * ROW_NIB];
    // parallel fill with std threads
    let chunks: Vec<&mut [u8]> = nib.chunks_mut(64 << 20).collect();
    std::thread::scope(|sc| {
        for (i, c) in chunks.into_iter().enumerate() {
            sc.spawn(move || {
                let mut s = 0x1234_5678_u64 ^ (i as u64 * 0x1000_0001);
                for w in c.chunks_mut(8) {
                    let r = splitmix(&mut s).to_le_bytes();
                    w.copy_from_slice(&r[..w.len()]);
                }
            });
        }
    });
    let mut s = 42u64;
    // scales in [~0.001, ~0.03]: exponent 5..9 (f16 bias 15), random mantissa
    let sc: Vec<u16> = (0..n_rows * ROW_SC)
        .map(|_| { let r = splitmix(&mut s); (((5 + (r % 5)) as u16) << 10) | ((r >> 8) as u16 & 1023) })
        .collect();
    let x: Vec<f32> = (0..K).map(|_| ((splitmix(&mut s) % 2001) as f32 - 1000.0) / 1000.0).collect();
    // int8 activations per 32-block
    let mut xq = vec![0i8; K];
    let mut xs = vec![0f32; K / 32];
    let mut xsum = vec![0i32; K / 32];
    for b in 0..K / 32 {
        let m = x[b * 32..b * 32 + 32].iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-8);
        xs[b] = m / 127.0;
        for j in 0..32 {
            let q = (x[b * 32 + j] / xs[b]).round().clamp(-127.0, 127.0) as i8;
            xq[b * 32 + j] = q;
            xsum[b] += q as i32;
        }
    }
    eprintln!("data: {} rows, {:.2} GB, made in {:.1} s", n_rows, (n_rows * ROW_BYTES) as f64 / 1e9, t.elapsed().as_secs_f64());
    Data { nib, sc, x, xq, xs, xsum }
}

/// CPU reference of one row (f32 activations).
pub fn ref_row(d: &Data, row: usize) -> f32 {
    let mut acc = 0f64;
    for b in 0..K / 32 {
        let s = f16_to_f32(d.sc[row * ROW_SC + b]) as f64;
        let mut part = 0f64;
        for j in 0..16 {
            let byte = d.nib[row * ROW_NIB + b * 16 + j];
            part += ((byte & 15) as f64 - 8.0) * d.x[b * 32 + 2 * j] as f64;
            part += ((byte >> 4) as f64 - 8.0) * d.x[b * 32 + 2 * j + 1] as f64;
        }
        acc += s * part;
    }
    acc as f32
}

/// CPU reference of one row with int8-quantised activations (what the integer kernel computes).
pub fn ref_row_i8(d: &Data, row: usize) -> f32 {
    let mut acc = 0f64;
    for b in 0..K / 32 {
        let s = f16_to_f32(d.sc[row * ROW_SC + b]) as f64 * d.xs[b] as f64;
        let mut part = 0i64;
        for j in 0..16 {
            let byte = d.nib[row * ROW_NIB + b * 16 + j];
            part += ((byte & 15) as i64 - 8) * d.xq[b * 32 + 2 * j] as i64;
            part += ((byte >> 4) as i64 - 8) * d.xq[b * 32 + 2 * j + 1] as i64;
        }
        acc += s * part as f64;
    }
    acc as f32
}

pub fn check_rows(name: &str, y: &[f32], d: &Data, int8: bool) -> bool {
    let rows = [0usize, 1, 2, 31, 32, 1000, y.len() / 2, y.len() - 1];
    let mut worst = 0f32;
    for &r in &rows {
        let want = if int8 { ref_row_i8(d, r) } else { ref_row(d, r) };
        let err = (y[r] - want).abs() / want.abs().max(1e-3);
        worst = worst.max(err);
    }
    let ok = worst < 1e-3;
    if !ok {
        eprintln!("CHECK FAIL {name}: worst rel err {worst:e}  y0={} ref0={}", y[0], if int8 { ref_row_i8(d, 0) } else { ref_row(d, 0) });
    }
    ok
}

pub struct Stats { pub min: f64, pub med: f64, pub max: f64, pub p99: f64 }
pub fn stats(v: &mut [f64]) -> Stats {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    Stats { min: v[0], med: v[n / 2], max: v[n - 1], p99: v[((n as f64 * 0.99) as usize).min(n - 1)] }
}

/// Print one result row: test, backend, variant, metric value triple.
pub fn row(test: &str, backend: &str, variant: &str, unit: &str, s: &Stats) {
    println!("{test}\t{backend}\t{variant}\t{unit}\t{:.3}\t{:.3}\t{:.3}", s.min, s.med, s.max);
}

/// f32 -> f16 for values exactly representable (small multiples of 1/8); no rounding needed.
pub fn f32_to_f16_exact(v: f32) -> u16 {
    if v == 0.0 { return 0; }
    let b = v.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = ((b >> 13) & 0x3ff) as u16;
    s | ((e as u16) << 10) | m
}

pub const GM: usize = 512;
pub const GN: usize = 8192;
pub const GK: usize = 2048;

pub struct Gemm { pub a: Vec<u16>, pub b: Vec<u16>, pub af: Vec<f32>, pub bf: Vec<f32> }
pub fn make_gemm() -> Gemm {
    let mut s = 7u64;
    let af: Vec<f32> = (0..GM * GK).map(|_| ((splitmix(&mut s) % 17) as f32 - 8.0) / 8.0).collect();
    let bf: Vec<f32> = (0..GN * GK).map(|_| ((splitmix(&mut s) % 17) as f32 - 8.0) / 8.0).collect();
    Gemm { a: af.iter().map(|&v| f32_to_f16_exact(v)).collect(), b: bf.iter().map(|&v| f32_to_f16_exact(v)).collect(), af, bf }
}
pub fn check_gemm(name: &str, c: &[f32], g: &Gemm) -> bool {
    let mut ok = true;
    for &(m, n) in &[(0usize, 0usize), (1, 17), (100, 4000), (GM - 1, GN - 1), (255, 63), (37, 8100)] {
        let want: f64 = (0..GK).map(|k| g.af[m * GK + k] as f64 * g.bf[n * GK + k] as f64).sum();
        if (c[m * GN + n] as f64 - want).abs() > 1e-3 * want.abs().max(1.0) { ok = false; eprintln!("GEMM CHECK FAIL {name} ({m},{n}) got {} want {want}", c[m * GN + n]); }
    }
    ok
}
