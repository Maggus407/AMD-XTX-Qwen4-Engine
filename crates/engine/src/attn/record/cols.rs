//! The attention layer of a decode step, for one token or a verify window.

use super::*;

impl AttnKernels {
    /// Records one attention layer for the token whose position is word 0 of `step`: reads `x` [2048],
    /// appends to `cache`, writes `out` [2048]. `rope_base` is `rope.freq_base`. Ends with the `out`
    /// write; the caller places the barrier before consumers.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &AttnW,
        s: &AttnScratch,
        cache: &AttnCache,
        eps: f32,
        rope_base: f32,
        step: u64,
        x: u64,
        out: u64,
    ) {
        self.record_cols(r, mv, w, s, cache, eps, rope_base, step, x, out, 1)
    }

    /// [`AttnKernels::record`] for a verify window of `cols` columns (1..=4, TODO 6.3): column c is the
    /// token at position `step word 0 + c`; `x` / `out` are [cols][2048] and every scratch buffer holds
    /// `cols` copies back to back. All columns append their K/V cells, raw keys and closed blocks first;
    /// column c then scores only the blocks complete at its position and attends only cells up to it, so
    /// each column is bit-identical to decoding the tokens one by one. Nothing needs undoing when later
    /// columns are rejected: their cells are rewritten before any accepted token can read them.
    #[allow(clippy::too_many_arguments)]
    pub fn record_cols(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &AttnW,
        s: &AttnScratch,
        cache: &AttnCache,
        eps: f32,
        rope_base: f32,
        step: u64,
        x: u64,
        out: u64,
        cols: u32,
    ) {
        use crate::matvec::Batch;
        assert!((1..=4).contains(&cols), "1..=4 columns");
        assert_eq!(cache.ctx % 256, 0);
        assert_eq!(
            cache.spec_hot(),
            self.hot,
            "kernels built for another ring size"
        );
        let blocks = cache.ctx / 4;
        let proj = |r: &mut Recorder<'_>, m: &Mat, rows: u32, y: u64| {
            mv.record_batch(
                r,
                m.ty,
                m.addr,
                2048,
                rows,
                x,
                y,
                &Batch::cols(cols, 2048, rows),
            )
        };
        // same expression as `reference::ops::rope_cache` (n_rot = 64)
        let rope_scale = rope_base.powf(-2.0 / 64.0);
        proj(r, &w.q, 8192, s.qf);
        proj(r, &w.k, 512, s.kf);
        proj(r, &w.v, 512, s.vf);
        proj(r, &w.ik, 128, s.ikf);
        proj(r, &w.iq, 512, s.iqf);
        r.barrier();
        r.dispatch(
            self.prep_k(cache.q8),
            [23, cols, 1],
            &PrepArgs {
                step: step + STEP_POS,
                qf: s.qf,
                kf: s.kf,
                vf: s.vf,
                ikf: s.ikf,
                iqf: s.iqf,
                qn: w.q_norm,
                kn: w.k_norm,
                iqn: w.iq_norm,
                ikn: w.ik_norm,
                q: s.q,
                iq: s.iq,
                kc: cache.k(),
                vc: cache.v(),
                ring: cache.ring(),
                pooled: cache.pooled(),
                eps,
                rope_scale,
                mpos: self.mpos,
            },
        );
        r.barrier();
        let scan = if self.shallow() {
            blocks.min(32768)
        } else {
            blocks
        };
        let (iq, sc) = (s.iq, s.score);
        let st = step + STEP_POS;
        self.record_score_grid(
            r,
            st,
            iq,
            cache.pooled(),
            sc,
            blocks,
            scan,
            cols,
            self.win_score || (self.win_deep && self.hot != 0 && !self.shallow()),
        );
        r.barrier();
        self.record_topk_tier(r, step + STEP_POS, s.score, s.sel, s.nsel(), blocks, cols);
        r.barrier();
        // slot cache (TODO T3): the selected cold blocks get their slots before they are read
        let deep_slots = cache.slots != 0 && !self.shallow();
        if deep_slots {
            self.record_promote(r, st, s.sel, s.nsel(), cache, cols);
            r.barrier();
        }
        self.record_sparse_at(
            r,
            st,
            s.sel,
            s.nsel(),
            s.q,
            (cache.k(), cache.v(), cache.q8),
            (cache.hk(), cache.hv()),
            if deep_slots {
                cache.slot_args()
            } else {
                (0, 0, 0)
            },
            s.part,
            cols,
        );
        r.barrier();
        self.record_combine(r, s.part, s.qf, s.o, cols);
        r.barrier();
        mv.record_batch(
            r,
            w.out.ty,
            w.out.addr,
            4096,
            2048,
            s.o,
            out,
            &Batch::cols(cols, 4096, 2048),
        );
    }
}
