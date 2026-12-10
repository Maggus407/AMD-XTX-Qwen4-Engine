//! Prefill attention with two queries per WMMA tile (TODO D2; the default on the Q8_0 cache since
//! 2026-12-10, `PF_ATTN_PAIR=0` = `attn_sparse` or `pf_attn_q8`):
//! `pf_pair_union` writes, per pair of columns, the union of the blocks both read; `pf_attn_pair` runs
//! the products once per union cell for both columns and writes the partials `attn_combine` merges.

use super::*;

/// u32 words per pair in the union scratch (`USTRIDE` of both kernels).
const USTRIDE: u64 = 1028;
/// Bytes of the union scratch of a round.
pub(super) const UNION_BYTES: u64 = ATT_ROUND as u64 / 2 * USTRIDE * 4;

#[repr(C)]
#[derive(Clone, Copy)]
struct UnionArgs {
    step: u64,
    sel: u64,
    nsel: u64,
    u: u64,
    sel_stride: u32,
    cols: u32,
}
unsafe impl Args for UnionArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct PairArgs {
    step: u64,
    u: u64,
    q: u64,
    kc: u64,
    vc: u64,
    part: u64,
    scale: f32,
    cols: u32,
    kh: u64,
    vh: u64,
}
unsafe impl Args for PairArgs {}

pub(super) struct Pair {
    union: Kernel,
    attn: Kernel,
    /// `pf_attn_pair` for a tiered cache (`HOT` = the ring), used unless the chunk is shallow.
    ring: Option<Kernel>,
}

impl Pair {
    /// `None` with `PF_ATTN_PAIR=0`, `PF_ATTN_WMMA=1` or in exact mode. `hot` as for [`Prefill::new`].
    pub(super) fn new(gpu: &Gpu, ctx: u32, hot: u32) -> Result<Option<Pair>> {
        let is = |n: &str, v: &str| std::env::var(n).is_ok_and(|x| x == v);
        if is("PF_ATTN_PAIR", "0") || is("PF_ATTN_WMMA", "1") || is("PF_EXACT", "1") {
            return Ok(None);
        }
        // the union's bitmap: one bit per block of the context
        let words = (ctx / 128).max(1);
        Ok(Some(Pair {
            union: gpu.kernel("pf_pair_union", kernels::PF_PAIR_UNION, 32, &[words])?,
            attn: gpu.kernel("pf_attn_pair", kernels::PF_ATTN_PAIR, 32, &[0, 0])?,
            ring: (hot != 0)
                .then(|| gpu.kernel("pf_attn_pair", kernels::PF_ATTN_PAIR, 32, &[0, hot]))
                .transpose()?,
        }))
    }

    pub(super) fn kernels(self) -> impl Iterator<Item = Kernel> {
        [self.union, self.attn].into_iter().chain(self.ring)
    }

    /// The sparse attention of `cols` columns of a round: the selection `sel` / `nsel` (column stride
    /// `TOP_BLOCKS + 4`) and the queries `q` [cols][4096] → `part` [cols][16][N_CHUNKS][258]. `uni` is
    /// [`UNION_BYTES`] of scratch; `deep` = the ring form on a tiered cache.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record(
        &self,
        r: &mut Recorder,
        cache: &AttnCache,
        deep: bool,
        step: u64,
        sel: u64,
        q: u64,
        uni: u64,
        part: u64,
        cols: u32,
    ) {
        // 33 chunks of 32 records hold the 2 · 512 selected and 2 tail blocks of a pair
        const { assert!(N_CHUNKS as u64 * 32 >= USTRIDE - 2) };
        let pairs = cols.div_ceil(2);
        r.dispatch(
            &self.union,
            [pairs, 1, 1],
            &UnionArgs {
                step,
                sel,
                nsel: sel + TOP_BLOCKS as u64 * 4,
                u: uni,
                sel_stride: TOP_BLOCKS + 4,
                cols,
            },
        );
        r.barrier();
        let attn = match &self.ring {
            Some(ring) if deep => ring,
            _ => &self.attn,
        };
        r.dispatch(
            attn,
            [N_CHUNKS, 2 * pairs, 1],
            &PairArgs {
                step,
                u: uni,
                q,
                kc: cache.k(),
                vc: cache.v(),
                part,
                scale: 1.0 / 16.0,
                cols,
                kh: cache.hk(),
                vh: cache.hv(),
            },
        );
    }
}
