//! GDN kernels and their recording (step, window).

use super::*;

pub struct GdnKernels {
    pub(crate) conv: Kernel,
    pub(crate) delta: Kernel,
    pub(crate) norm: Kernel,
    pub(crate) conv_win: Kernel,
    pub(crate) delta_win: Kernel,
}

impl GdnKernels {
    pub fn new(gpu: &Gpu) -> Result<GdnKernels> {
        Ok(GdnKernels {
            conv: gpu.kernel("gdn_conv", kernels::GDN_CONV, 32, &[])?,
            delta: gpu.kernel("gdn_delta", kernels::GDN_DELTA, 32, &[])?,
            norm: gpu.kernel("gdn_gnorm", kernels::GDN_GNORM, 32, &[])?,
            conv_win: gpu.kernel("gdn_conv_win", kernels::GDN_CONV_WIN, 32, &[])?,
            delta_win: gpu.kernel("gdn_delta_win", kernels::GDN_DELTA_WIN, 32, &[])?,
        })
    }

    /// Records one GDN layer for one token: reads `x` [2048], advances the state block at `state`,
    /// writes `out` [2048]. Ends with the `out` write; the caller places the barrier before consumers.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &GdnW,
        s: &GdnScratch,
        eps: f32,
        state: u64,
        x: u64,
        out: u64,
    ) {
        assert_eq!(state % 16, 0);
        mv.record(r, w.qkvz_ty, w.qkvz, 2048, 12288, x, s.qkvz);
        mv.record(r, w.ba_ty, w.ba, 2048, 64, x, s.ba);
        r.barrier();
        r.dispatch(
            &self.conv,
            [64, 1, 1],
            &ConvArgs {
                qkv: s.qkvz,
                w: w.conv,
                win: GdnState::win(state),
                out: s.qkv,
                eps,
                pad: 0,
            },
        );
        r.barrier();
        r.dispatch(
            &self.delta,
            [4, 32, 1],
            &DeltaArgs {
                s: state,
                qkv: s.qkv,
                ba: s.ba,
                dt_bias: w.dt_bias,
                a: w.a,
                o: s.o,
            },
        );
        r.barrier();
        r.dispatch(
            &self.norm,
            [32, 1, 1],
            &NormArgs {
                o: s.o,
                z: s.qkvz + 8192 * 4,
                gamma: w.norm,
                y: s.y,
                eps,
                zs: 0,
                qkv: 0,
                ba: 0,
                st_qkv: 0,
                st_ba: 0,
            },
        );
        r.barrier();
        mv.record(r, w.out_ty, w.out, 4096, 2048, s.y, out);
    }

    /// Records one GDN layer for a verify window of `cols` columns (1..=4, TODO 6.3 / 6.4): `x` / `out`
    /// are [cols][2048], the scratch buffers hold `cols` copies back to back. The state block is not
    /// advanced by this window: the kernels first commit the first `step word 2` columns of the previous
    /// window from `store` (lazy commit of the accepted prefix, one state read + write per layer and
    /// round), then run this window's columns on top in registers and leave their inputs in `store`.
    /// Each column is bit-identical to decoding the tokens one by one.
    #[allow(clippy::too_many_arguments)]
    pub fn record_window(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &GdnW,
        s: &GdnScratch,
        eps: f32,
        state: u64,
        store: &GdnStore,
        step: u64,
        x: u64,
        out: u64,
        cols: u32,
    ) {
        use crate::matvec::Batch;
        assert!((1..=4).contains(&cols), "1..=4 columns");
        assert_eq!(state % 16, 0);
        let bt = |rows: u32, k: u32| Batch::cols(cols, k, rows);
        mv.record_batch(
            r,
            w.qkvz_ty,
            w.qkvz,
            2048,
            12288,
            x,
            s.qkvz,
            &bt(12288, 2048),
        );
        mv.record_batch(r, w.ba_ty, w.ba, 2048, 64, x, s.ba, &bt(64, 2048));
        r.barrier();
        r.dispatch(
            &self.conv_win,
            [64, 1, 1],
            &ConvWinArgs {
                step,
                qkv: s.qkvz,
                w: w.conv,
                win: GdnState::win(state),
                out: s.qkv,
                store: store.raw,
                eps,
                cols,
                stride: 12288,
                pad: 0,
            },
        );
        r.barrier();
        r.dispatch(
            &self.delta_win,
            [4, 32, 1],
            &DeltaWinArgs {
                s: state,
                step,
                qkv: s.qkv,
                ba: s.ba,
                st_qkv: store.qkv,
                st_ba: store.ba,
                dt_bias: w.dt_bias,
                a: w.a,
                o: s.o,
                cols,
                pad: 0,
            },
        );
        r.barrier();
        r.dispatch(
            &self.norm,
            [32, cols, 1],
            &NormArgs {
                o: s.o,
                z: s.qkvz + 8192 * 4,
                gamma: w.norm,
                y: s.y,
                eps,
                zs: 12288,
                qkv: s.qkv,
                ba: s.ba,
                st_qkv: store.qkv,
                st_ba: store.ba,
            },
        );
        r.barrier();
        mv.record_batch(r, w.out_ty, w.out, 4096, 2048, s.y, out, &bt(2048, 4096));
    }

    /// Records only the lazy commit of one layer (TODO 6.4): the first `step word 2` columns of the last
    /// window go from `store` into the state block (conv window and S). No barrier is needed between the
    /// two dispatches or between layers (disjoint memory).
    #[allow(clippy::too_many_arguments)]
    pub fn record_commit(
        &self,
        r: &mut Recorder<'_>,
        w: &GdnW,
        s: &GdnScratch,
        eps: f32,
        state: u64,
        store: &GdnStore,
        step: u64,
    ) {
        r.dispatch(
            &self.conv_win,
            [64, 1, 1],
            &ConvWinArgs {
                step,
                qkv: s.qkvz,
                w: w.conv,
                win: GdnState::win(state),
                out: s.qkv,
                store: store.raw,
                eps,
                cols: 0,
                stride: 12288,
                pad: 0,
            },
        );
        r.dispatch(
            &self.delta_win,
            [4, 32, 1],
            &DeltaWinArgs {
                s: state,
                step,
                qkv: s.qkv,
                ba: s.ba,
                st_qkv: store.qkv,
                st_ba: store.ba,
                dt_bias: w.dt_bias,
                a: w.a,
                o: s.o,
                cols: 0,
                pad: 0,
            },
        );
    }

    pub fn destroy(self, gpu: &Gpu) {
        for k in [
            self.conv,
            self.delta,
            self.norm,
            self.conv_win,
            self.delta_win,
        ] {
            gpu.destroy_kernel(k);
        }
    }
}
