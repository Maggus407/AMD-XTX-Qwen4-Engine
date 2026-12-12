//! Prefill attention with two queries per WMMA tile (TODO D2; the default on the Q8_0 cache since
//! 2026-12-10, `PF_ATTN_PAIR=0` = `attn_sparse` or `pf_attn_q8`):
//! `pf_pair_union` writes, per pair of columns, the union of the blocks both read; `pf_attn_pair` runs
//! the products once per union cell for both columns and writes the partials `attn_combine` merges.

//! With the independent-prefill feature each query reads its own ordered selection directly.
//! A different neighbor can no longer shift its partial sums across 128-cell boundaries.

use super::*;

const INDEPENDENT: bool = cfg!(feature = "independent-prefill");
pub(super) const PARTIALS: u32 = if INDEPENDENT {
    crate::attn::MAX_CELLS.div_ceil(128)
} else {
    N_CHUNKS
};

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
    smap: u64,
    sk: u64,
    sv: u64,
    slots: u32,
    pad: u32,
}
unsafe impl Args for PairArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct StageArgs {
    step: u64,
    sel: u64,
    map: u64,
    count: u64,
    sk: u64,
    sv: u64,
    kh: u64,
    vh: u64,
    sel_stride: u32,
    slots: u32,
}
unsafe impl Args for StageArgs {}

/// Where `pf_stage` keeps a layer's cold blocks (TODO DC3): the stage map (u32 per block of the context),
/// the count of slots given out, and the K and V stage planes of `slots` blocks. It lives in the family
/// region's room beyond the attention scratch, so it costs no memory.
#[derive(Clone, Copy, Debug)]
pub(super) struct Stage {
    pub(super) map: u64,
    pub(super) map_bytes: u64,
    pub(super) count: u64,
    pub(super) sk: u64,
    pub(super) sv: u64,
    pub(super) slots: u32,
}

/// Bytes of a block in one plane (4 cells × 2 kv heads of Q8_0).
const BLOCK_PLANE: u64 = 4 * 2 * 272;
/// Fewer slots than this are not worth the pass.
const STAGE_MIN: u64 = 512;

impl Stage {
    /// The stage in the `bytes` at `base` for a context of `ctx` cells; `None` if fewer than
    /// [`STAGE_MIN`] slots fit. `PF_STAGE_SLOTS=n` caps the slots (tests: blocks that find no slot).
    pub(super) fn place(base: u64, bytes: u64, ctx: u32) -> Option<Stage> {
        let map_bytes = (ctx as u64 / 4 * 4).next_multiple_of(256);
        let room = bytes.checked_sub(map_bytes + 256)?;
        let mut slots = room / (2 * BLOCK_PLANE);
        if let Some(cap) = std::env::var("PF_STAGE_SLOTS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
        {
            slots = slots.min(cap);
        }
        let sk = base + map_bytes + 256;
        (slots >= STAGE_MIN).then_some(Stage {
            map: base,
            map_bytes,
            count: base + map_bytes,
            sk,
            sv: sk + slots * BLOCK_PLANE,
            slots: slots as u32,
        })
    }

    /// TODO DC3: the stage in the family region (at `fam`, `fam_bytes`) beyond the attention scratch's
    /// `used` bytes, on a tiered cache only.
    pub(super) fn in_family(fam: u64, fam_bytes: u64, used: u64, ctx: u32) -> Option<Stage> {
        staged(ctx).then(|| Stage::place(fam + used, fam_bytes - used, ctx))?
    }

    /// The stage `o` bytes on: [`Prefill::plan`] places it by offsets in the scratch, and the scratch
    /// buffer's address makes them the addresses the kernels get.
    pub(super) fn at(self, o: u64) -> Stage {
        Stage {
            map: self.map + o,
            count: self.count + o,
            sk: self.sk + o,
            sv: self.sv + o,
            ..self
        }
    }
}

pub(super) struct Pair {
    union: Option<Kernel>,
    attn: Kernel,
    /// `pf_attn_pair` for a tiered cache (`HOT` = the ring), used unless the chunk is shallow.
    ring: Option<Kernel>,
    /// `pf_stage` for a tiered cache (TODO DC3).
    stage: Option<Kernel>,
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
        let (name, spv) = if INDEPENDENT {
            ("pf_attn_independent", kernels::PF_ATTN_INDEPENDENT)
        } else {
            ("pf_attn_pair", kernels::PF_ATTN_PAIR)
        };
        Ok(Some(Pair {
            union: (!INDEPENDENT)
                .then(|| gpu.kernel("pf_pair_union", kernels::PF_PAIR_UNION, 32, &[words]))
                .transpose()?,
            attn: gpu.kernel(name, spv, 32, &[0, 0])?,
            ring: (hot != 0)
                .then(|| gpu.kernel(name, spv, 32, &[0, hot]))
                .transpose()?,
            stage: (hot != 0)
                .then(|| gpu.kernel("pf_stage", kernels::PF_STAGE, 32, &[hot]))
                .transpose()?,
        }))
    }

    pub(super) fn kernels(self) -> impl Iterator<Item = Kernel> {
        std::iter::once(self.attn)
            .chain(self.union)
            .chain(self.ring)
            .chain(self.stage)
    }

    /// `pf_stage` over the selections of the chunk's `cols` columns (`sel`, column stride
    /// `TOP_BLOCKS + 4`) into `st`, whose map is empty and count zero. `step` = the chunk's position word.
    pub(super) fn record_stage(
        &self,
        r: &mut Recorder,
        cache: &AttnCache,
        step: u64,
        sel: u64,
        cols: u32,
        st: &Stage,
    ) {
        r.dispatch(
            self.stage.as_ref().expect("a tiered cache"),
            [cols, 1, 1],
            &StageArgs {
                step,
                sel,
                map: st.map,
                count: st.count,
                sk: st.sk,
                sv: st.sv,
                kh: cache.hk(),
                vh: cache.hv(),
                sel_stride: TOP_BLOCKS + 4,
                slots: st.slots,
            },
        );
    }

    /// The sparse attention of `cols` columns of a round: the selection `sel` / `nsel` (column stride
    /// `TOP_BLOCKS + 4`) and the queries `q` [cols][4096] → `part` [cols][16][N_CHUNKS][258]. `uni` is
    /// [`UNION_BYTES`] of scratch; `deep` = the ring form on a tiered cache; `stage`: the cold cells
    /// `pf_stage` put on the card (TODO DC3).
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
        stage: Option<&Stage>,
    ) {
        // 33 chunks of 32 records hold the 2 · 512 selected and 2 tail blocks of a pair
        const { assert!(N_CHUNKS as u64 * 32 >= USTRIDE - 2) };
        let (tiles, records) = if INDEPENDENT {
            const { assert!(TOP_BLOCKS == 512 && PARTIALS <= N_CHUNKS) };
            (cols, sel)
        } else {
            let pairs = cols.div_ceil(2);
            r.dispatch(
                self.union.as_ref().unwrap(),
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
            (pairs, uni)
        };
        let attn = match &self.ring {
            Some(ring) if deep => ring,
            _ => &self.attn,
        };
        r.dispatch(
            attn,
            [PARTIALS, 2 * tiles, 1],
            &PairArgs {
                step,
                u: records,
                q,
                kc: cache.k(),
                vc: cache.v(),
                part,
                scale: 1.0 / 16.0,
                cols,
                kh: cache.hk(),
                vh: cache.hv(),
                smap: stage.map_or(0, |s| s.map),
                sk: stage.map_or(0, |s| s.sk),
                sv: stage.map_or(0, |s| s.sv),
                slots: stage.map_or(0, |s| s.slots),
                pad: 0,
            },
        );
    }
}
