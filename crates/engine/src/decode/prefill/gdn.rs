//! Gated delta-net layer of a chunk.

use super::*;

impl<'g> Decoder<'g> {
    /// GDN layer of a chunk: `mixed` → `out`; the state and the conv window advance by the `nr` real
    /// tokens (the first of the chunk's `n`).
    pub(super) fn pf_gdn(
        &self,
        r: &mut Recorder<'g>,
        pf: &Prefill,
        w: &GdnW,
        state: u64,
        n: u32,
        nr: u32,
    ) {
        let a = &pf.a;
        let (s, bytes) = gdn_s(a.fam, pf_max() as u64, a.wbig, pf.exp_split);
        assert!(bytes <= a.fam_bytes);
        let g = &pf.gemm;
        let w_ba = a.wbig + pf.gemm.w_scratch(12288, 2048);
        let mixed = |role, ty, w, rows, wt, c, cs| Prod {
            role,
            ty,
            w,
            k: 2048,
            rows,
            wt,
            x16: a.mixed16,
            x16_lo: a.mixed16_lo,
            x32: a.mixed,
            xs: 2048,
            c,
            cs,
        };
        let qkvz = mixed(
            "gemm_f16:qkvz",
            w.qkvz_ty,
            w.qkvz,
            12288,
            a.wbig,
            s.qkvz,
            12288,
        );
        let ba = mixed("gemm_f16:ba", w.ba_ty, w.ba, 64, w_ba, s.ba, 64);
        let out = Prod {
            role: "gemm_f16:ssm_out",
            ty: w.out_ty,
            w: w.out,
            k: 4096,
            rows: 2048,
            wt: a.wbig,
            x16: s.y16,
            x16_lo: s.y16_lo,
            x32: s.y,
            xs: 4096,
            c: a.out,
            cs: 2048,
        };
        self.pf_dec2(r, pf, &qkvz, n);
        self.pf_dec(r, pf, &ba);
        r.barrier();
        self.pf_mul2(r, pf, &qkvz, n);
        self.pf_mul(r, pf, &ba, n);
        r.barrier();
        let win = GdnState::win(state);
        r.dispatch(
            &pf.conv,
            [64, n, 1],
            &ConvArgs {
                qkv: s.qkvz,
                w: w.conv,
                win,
                outv: s.qkv,
                eps: self.eps,
                stride: 12288,
            },
        );
        self.pf_dec(r, pf, &out);
        r.barrier();
        // the conv window becomes the raw projections of the last three tokens of [window | chunk]
        // (oldest first; a row that stays in the window moves down before its place is written)
        let st = &self.states.buffer;
        for i in 0..3u64 {
            let dst = win + i * 8192 * 4 - st.addr;
            match (i + nr as u64).checked_sub(3) {
                Some(t) => r.copy(
                    &pf.buf,
                    s.qkvz + t * 12288 * 4 - pf.buf.addr,
                    st,
                    dst,
                    8192 * 4,
                ),
                None => {
                    // the next copy writes the row this one reads: without a barrier the two can
                    // run out of order (chunks of 1 or 2 tokens diverged in 5 of 14 runs, 2026-12-06)
                    r.copy(st, dst + nr as u64 * 8192 * 4, st, dst, 8192 * 4);
                    r.barrier();
                }
            }
        }
        let use_wmma = std::env::var("PF_GDN_WMMA").is_ok_and(|v| v == "1")
            && !std::env::var("PF_EXACT").is_ok_and(|v| v == "1");
        if nr >= 16 && use_wmma {
            let n_chunks = nr.div_ceil(16);
            r.dispatch(
                &pf.gdn_prep,
                [16, n_chunks, 1],
                &GdnPrepArgs {
                    qkv: s.qkv,
                    ba: s.ba,
                    dt_bias: w.dt_bias,
                    a: w.a,
                    tp: s.tp,
                    n: nr,
                    ba_stride: 64,
                },
            );
            r.barrier();
            r.dispatch(
                &pf.gdn_scan,
                [32, 1, 1],
                &GdnScanArgs {
                    s: state,
                    qkv: s.qkv,
                    ba: s.ba,
                    dt_bias: w.dt_bias,
                    a: w.a,
                    tp: s.tp,
                    o: s.o,
                    n: nr,
                    ba_stride: 64,
                    n_all: n,
                    pad: 0,
                },
            );
        } else {
            r.dispatch(
                &pf.delta,
                [4, 32, 1],
                &DeltaArgs {
                    s: state,
                    qkv: s.qkv,
                    ba: s.ba,
                    dt_bias: w.dt_bias,
                    a: w.a,
                    o: s.o,
                    n: nr,
                    ba_stride: 64,
                    n_all: n,
                    pad: 0,
                },
            );
        }
        r.barrier();
        r.dispatch(
            &self.k.gdn.norm,
            [32, n, 1],
            &GnormArgs {
                o: s.o,
                z: s.qkvz + 8192 * 4,
                gamma: w.norm,
                y: s.y,
                eps: self.eps,
                zs: 12288,
                qkv: 0,
                ba: 0,
                st_qkv: 0,
                st_ba: 0,
            },
        );
        r.barrier();
        g.record_pack(r, s.y, 4096, 4096, n, s.y16, s.y16_lo);
        r.barrier();
        self.pf_mul(r, pf, &out, n);
    }
}
