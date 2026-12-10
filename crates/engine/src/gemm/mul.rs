//! The product itself: whole, or with K cut into segments.

use super::*;

impl Gemm {
    /// `c[t][0 .. pad(rows)] = A · b[t]` for `t < pad(n)`: `a` = decoded weight tiles, `b` = packed
    /// activations, `c` f32 with `c_stride ≥ pad(rows)` floats per token (rows beyond `rows` come out 0).
    #[allow(clippy::too_many_arguments)]
    pub fn record_mul(
        &self,
        r: &mut Recorder<'_>,
        a: u64,
        rows: u32,
        k: u32,
        b: u64,
        b_lo: u64,
        n: u32,
        c: u64,
        c_stride: u32,
    ) {
        self.record_mul_seg(r, a, rows, k, b, b_lo, n, c, c_stride, 1, 0);
    }

    /// [`Gemm::record_mul`] with K cut into `segs` equal segments that run in parallel: segment `z` writes
    /// its partial product at `c + z · c_seg` floats, and the reader adds the segments (in order, so the
    /// result does not depend on scheduling). For products with a long K and few rows, which otherwise
    /// run K / 16 serial steps on a handful of waves (mixer down, 260 × 8192: 162 → 60 µs with 4).
    #[allow(clippy::too_many_arguments)]
    pub fn record_mul_seg(
        &self,
        r: &mut Recorder<'_>,
        a: u64,
        rows: u32,
        k: u32,
        b: u64,
        b_lo: u64,
        n: u32,
        c: u64,
        c_stride: u32,
        segs: u32,
        c_seg: u32,
    ) {
        assert!(!self.split || b_lo != 0, "split GEMM needs the lo tiles");
        assert!(segs >= 1 && (k / 16).is_multiple_of(segs));
        let (m, np) = (pad(rows), pad(n));
        assert!(segs == 1 || c_seg as u64 >= (np as u64 - 1) * c_stride as u64 + m as u64);
        assert!(c_stride >= m, "c_stride {c_stride} < padded rows {m}");
        let split = self.split && !self.hi_only.get();
        let (tm, tn) = self
            .tile_override
            .get()
            .unwrap_or_else(|| wave_tile(m * segs, np, split));
        let correction = self.correction.get().specialization(split);
        let form = self.form.get();
        let wm = form.wm.max(1);
        assert!(
            WAVES.is_multiple_of(wm),
            "gemm form: {wm} of {WAVES} waves along the rows"
        );
        // the straight blocks are written for one product per step and whole blocks of K
        let steps = k / 16 / segs;
        let ahead = if correction == 0 && form.ahead != 0 && steps.is_multiple_of(form.ahead) {
            form.ahead
        } else {
            0
        };
        let shape = MulVariant {
            tm,
            tn,
            correction,
            wm,
            xrows: form.xrows,
            ahead,
        };
        let mut ks = self.mul.borrow_mut();
        let idx = match ks.iter().position(|e| e.0 == shape) {
            Some(i) => i,
            None => {
                let k = r
                    .gpu()
                    .kernel(
                        "gemm_f16",
                        kernels::GEMM_F16,
                        32,
                        &[32 * WAVES, tm, tn, correction, wm, form.xrows as u32, ahead],
                    )
                    .expect("gemm pipeline");
                ks.push((shape, k));
                ks.len() - 1
            }
        };
        let (row_blocks, token_blocks) = (
            (m / (16 * tm)).div_ceil(wm),
            (np / (16 * tn)).div_ceil(WAVES / wm),
        );
        r.dispatch(
            &ks[idx].1,
            if form.xrows {
                [row_blocks, token_blocks, segs]
            } else {
                [token_blocks, row_blocks, segs]
            },
            &MulArgs {
                a,
                b,
                c,
                m,
                n: np,
                k,
                c_stride,
                a_lo: a + w_bytes(rows, k),
                b_lo,
                kseg: if segs == 1 { 0 } else { k / 16 / segs },
                c_seg,
            },
        );
    }
}
