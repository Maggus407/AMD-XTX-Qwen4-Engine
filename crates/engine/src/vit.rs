//! The vision tower on the GPU (TODO V5): images → the 2048-wide embeddings the language model takes in
//! place of token embeddings. Graph and order of operations as `reference::vit` (`research/01` §13.2).
//!
//! Number format: every matrix product runs on the prefill GEMM (`gemm_f16`: f16 operands, f32 sums),
//! attention on `vit_attn` (f16 q, k, v and weights, f32 sums); LayerNorm, GELU, RoPE and the residual are
//! f32. That is the format llama.cpp serves the tower in on its own GPU path, not the oracle's: the result
//! is gated against the fp32 reference, never assumed equal (`--test vit`).
//!
//! Per block: `vit_ln` (residual add of the previous GEMM + LayerNorm + pack) → qkv GEMM → `vit_qkv`
//! (bias, RoPE, attention operands) → `vit_attn` → `pack16` → out GEMM → `vit_ln` → up GEMM → `vit_gelu`
//! → down GEMM. The weights are f16 tiles built once on the host ([`weights::Tiles`]); they live either on
//! the card ([`Home::Device`], 0.89 GB) or in host memory, each matrix copied to the card right before
//! its product ([`Home::Stream`]: no card memory beyond the scratch, the configuration beside the text
//! model). A streamed tower can keep part of the tiles on the card as well ([`Vit::keep_on_card`], TODO
//! V11): as many matrices as a budget holds; those are read in place, the rest is copied as before.

mod record;
pub mod weights;

use crate::gemm::{Gemm, pad, x_bytes};
use gguf::Model;
use gpu::{Buffer, Gpu, Heap, Kernel, Result, Staging, Timings, kernels};
use rayon::prelude::*;
use vision::geom::{PosTable, patch_yx, rope_2d};
use vision::{Config, prep::Pixels};
use weights::{Params, Tiles};

/// Where the weight tiles live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Home {
    Device,
    Stream,
}

const W: u32 = 1152;
const FF: u32 = 4304;

struct Kernels {
    unfold: Kernel,
    add: Kernel,
    ln: Kernel,
    ln_merge: Kernel,
    gelu: Kernel,
    qkv: Kernel,
    attn: Kernel,
}

/// Byte offsets inside the scratch (`work`) and the host block (`io`).
#[derive(Debug, Clone, Copy)]
struct Layout {
    x: u64,
    o: u64,
    c: u64,
    t: u64,
    qkv: u64,
    wt: u64,
    work: u64,
    px: u64,
    /// Bytes of one frame's pixels: a second frame of a pair is staged at `px + px_frame`.
    px_frame: u64,
    add: u64,
    rope: u64,
    emb: u64,
    io: u64,
}

impl Layout {
    fn new(max_tokens: u32, proj: u32, wt: u64) -> Layout {
        let (np, nm) = (pad(4 * max_tokens) as u64, pad(max_tokens) as u64);
        let mut off = 0u64;
        let mut take = |bytes: u64| {
            let at = off;
            off += bytes.next_multiple_of(gpu::ALIGN);
            at
        };
        let x = take(np * W as u64 * 4);
        let o = take(np * W as u64 * 4);
        let c = take(
            (np * pad(FF) as u64)
                .max(np * 3 * W as u64)
                .max(nm * 4 * W as u64)
                * 4,
        );
        let t = take((np * FF as u64).max(nm * 4 * W as u64) * 2);
        let qkv = take(np * 48 * 160);
        let wt = take(wt);
        let work = off;
        off = 0;
        let mut take = |bytes: u64| {
            let at = off;
            off += bytes.next_multiple_of(gpu::ALIGN);
            at
        };
        let px_frame = np * 256 * 3 * 4;
        let px = take(2 * px_frame);
        let add = take(np * W as u64 * 4);
        let rope = take(np * 72 * 4);
        let emb = take(nm * proj as u64 * 4);
        Layout {
            x,
            o,
            c,
            t,
            qkv,
            wt: if wt == 0 { 0 } else { wt },
            work,
            px,
            px_frame,
            add,
            rope,
            emb,
            io: off,
        }
    }
}

pub struct Vit {
    pub cfg: Config,
    pub home: Home,
    pub max_tokens: u32,
    /// Values of the weights that are not exact in f16 (subnormal range, overflow).
    pub inexact: (u64, u64),
    gemm: Gemm,
    k: Kernels,
    tiles: Tiles,
    par: Params,
    wbuf: Buffer,
    /// Streamed tower: the matrices kept on the card ([`Vit::keep_on_card`]) and each one's byte offset
    /// in that buffer (`None` = copied from `wbuf` before its product).
    card: Option<Buffer>,
    card_off: Vec<Option<u64>>,
    pbuf: Buffer,
    /// The tower's own scratch; `None` = the caller lends one per call ([`Vit::encode_in`]).
    work: Option<Buffer>,
    /// Address of the scratch of the call being recorded.
    wa: u64,
    /// Heads per `vit_attn` dispatch (`VIT_ATTN_HEADS`, [`Vit::set_attn_form`]).
    attn_heads: u32,
    io: Buffer,
    lay: Layout,
    pos_table: Vec<f32>,
    patch_bias: Vec<f32>,
}

/// Device bytes of the scratch for images of up to `max_tokens` embeddings (without the weights).
pub fn work_bytes(m: &Model, cfg: &Config, max_tokens: u32, home: Home) -> u64 {
    let tiles = Tiles::plan(m, cfg.layers);
    let wt = tiles.mats.iter().map(|m| m.bytes()).max().unwrap();
    Layout::new(
        max_tokens,
        cfg.proj as u32,
        if home == Home::Stream { wt } else { 0 },
    )
    .work
}

/// Key tiles per chunk of `vit_attn`: 4, or `VIT_ATTN_KT=8`.
fn attn_kt() -> u32 {
    match std::env::var("VIT_ATTN_KT").as_deref() {
        Err(_) | Ok("4") => 4,
        Ok("8") => 8,
        Ok(v) => panic!("VIT_ATTN_KT = {v:?}, expected 4 or 8"),
    }
}

fn floats(b: &mut Buffer, off: u64, n: usize) -> &mut [f32] {
    assert!(off + n as u64 * 4 <= b.size && off.is_multiple_of(4));
    let p = b.mapped().expect("mapped buffer");
    unsafe { std::slice::from_raw_parts_mut(p.add(off as usize) as *mut f32, n) }
}

fn as_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size_of_val(v)) }
}

impl Vit {
    /// Loads the tower from the mmproj GGUF for images of up to `max_tokens` embeddings.
    pub fn new(gpu: &Gpu, m: &Model, max_tokens: u32, home: Home) -> Result<Vit> {
        Self::with_scratch(gpu, m, max_tokens, home, true)
    }

    /// [`Vit::new`]; without `own_scratch` the tower allocates no scratch and every image is encoded in
    /// a buffer of at least [`Vit::scratch_bytes`] that the caller lends ([`Vit::encode_in`]) — beside
    /// the language model that is the decoder's prefill scratch, idle while an image is encoded.
    pub fn with_scratch(
        gpu: &Gpu,
        m: &Model,
        max_tokens: u32,
        home: Home,
        own_scratch: bool,
    ) -> Result<Vit> {
        let cfg = Config::from_gguf(m).unwrap_or_else(|e| panic!("{e}"));
        let plan = Tiles::plan(m, cfg.layers);
        let wt = plan.mats.iter().map(|m| m.bytes()).max().unwrap();
        let lay = Layout::new(
            max_tokens,
            cfg.proj as u32,
            if home == Home::Stream { wt } else { 0 },
        );
        let mut st = Staging::new(gpu, 64 << 20)?;
        let (wbuf, tiles) = match home {
            Home::Stream => {
                let mut b = gpu.buffer(Heap::Host, plan.bytes)?;
                let t = Tiles::build(m, cfg.layers, unsafe { b.bytes_mut() });
                (b, t)
            }
            Home::Device => {
                let mut host = vec![0u8; plan.bytes as usize];
                let t = Tiles::build(m, cfg.layers, &mut host);
                let b = gpu.buffer(Heap::Device, plan.bytes)?;
                gpu.upload(&mut st, &b, 0, &host)?;
                (b, t)
            }
        };
        let par = Params::build(m, cfg.layers);
        let pbuf = gpu.buffer(Heap::Device, par.data.len() as u64 * 4)?;
        gpu.upload(&mut st, &pbuf, 0, as_bytes(&par.data))?;
        st.flush(gpu)?;
        st.destroy(gpu);
        let k = Kernels {
            unfold: gpu.kernel("vit_unfold", kernels::VIT_UNFOLD, 32, &[])?,
            add: gpu.kernel("vit_add", kernels::VIT_ADD, 32, &[])?,
            ln: gpu.kernel("vit_ln", kernels::VIT_LN, 32, &[0])?,
            ln_merge: gpu.kernel("vit_ln", kernels::VIT_LN, 32, &[1])?,
            gelu: gpu.kernel("vit_gelu", kernels::VIT_GELU, 32, &[])?,
            qkv: gpu.kernel("vit_qkv", kernels::VIT_QKV, 32, &[])?,
            attn: gpu.kernel("vit_attn", kernels::VIT_ATTN, 32, &[attn_kt(), 0])?,
        };
        let vec = |name: &str| {
            let t = m
                .tensor(name)
                .unwrap_or_else(|| panic!("mmproj: missing {name}"));
            quant::dequantize_rows(m, t, 0, t.n_rows())
        };
        Ok(Vit {
            home,
            max_tokens,
            inexact: tiles.inexact,
            card: None,
            card_off: vec![None; tiles.mats.len()],
            gemm: Gemm::new(gpu, false)?,
            k,
            tiles,
            par,
            wbuf,
            pbuf,
            work: if own_scratch {
                Some(gpu.buffer(Heap::Device, lay.work)?)
            } else {
                None
            },
            wa: 0,
            attn_heads: std::env::var("VIT_ATTN_HEADS")
                .map_or(16, |v| v.parse().expect("VIT_ATTN_HEADS")),
            io: gpu.buffer(Heap::Host, lay.io)?,
            lay,
            pos_table: vec("v.position_embd.weight"),
            patch_bias: vec("v.patch_embd.bias"),
            cfg,
        })
    }

    /// Device bytes held: (weights and parameters, scratch).
    pub fn device_bytes(&self) -> (u64, u64) {
        let w = if self.home == Home::Device {
            self.wbuf.size
        } else {
            self.card.as_ref().map_or(0, |b| b.size)
        };
        (w + self.pbuf.size, self.work.as_ref().map_or(0, |b| b.size))
    }

    /// The host's share of an image: pixels, patch bias + position rows, RoPE table into `io`.
    fn stage(&mut self, px: &Pixels) -> (u32, u32) {
        let c = &self.cfg;
        let (pw, ph) = (px.w / c.patch, px.h / c.patch);
        let n = pw * ph;
        let d = c.width;
        floats(&mut self.io, self.lay.px, px.data.len()).copy_from_slice(&px.data);
        let pos = PosTable {
            table: &self.pos_table,
            side: c.pos_side,
            d,
            pw,
            ph,
        };
        let bias = &self.patch_bias;
        floats(&mut self.io, self.lay.add, n * d)
            .par_chunks_mut(d)
            .enumerate()
            .for_each(|(t, row)| {
                let (y, x) = patch_yx(t, pw);
                row.copy_from_slice(bias);
                pos.add(y, x, row);
            });
        let pairs = c.head_dim / 2;
        floats(&mut self.io, self.lay.rope, n * 2 * pairs)
            .par_chunks_mut(2 * pairs)
            .enumerate()
            .for_each(|(t, row)| {
                let (y, x) = patch_yx(t, pw);
                for (o, (cs, sn)) in row.chunks_exact_mut(2).zip(rope_2d(y, x, pairs)) {
                    o.copy_from_slice(&[cs, sn]);
                }
            });
        (n as u32, pw as u32)
    }

    /// Streamed tower: keeps the tiles of as many matrices on the card as fit into `budget` bytes (in
    /// tower order, a matrix that does not fit is passed over), copied there from host memory; they are
    /// then read in place instead of being copied before each product. Returns the bytes now on the
    /// card. The allocation is subject to the device heap's budget check like every other.
    pub fn keep_on_card(&mut self, gpu: &Gpu, budget: u64) -> Result<u64> {
        assert!(self.home == Home::Stream && self.card.is_none());
        let mut off = 0u64;
        let picks: Vec<Option<u64>> = self
            .tiles
            .mats
            .iter()
            .map(|m| {
                let bytes = m.bytes().next_multiple_of(gpu::ALIGN);
                (off + bytes <= budget).then(|| {
                    off += bytes;
                    off - bytes
                })
            })
            .collect();
        if off == 0 {
            return Ok(0);
        }
        let card = gpu.buffer(Heap::Device, off)?;
        let copied = gpu.once(|r| {
            for (m, at) in self.tiles.mats.iter().zip(&picks) {
                if let Some(at) = *at {
                    r.copy(&self.wbuf, m.off, &card, at, m.bytes());
                }
            }
            r.barrier();
        });
        if let Err(e) = copied {
            gpu.free(card);
            return Err(e);
        }
        self.card = Some(card);
        self.card_off = picks;
        Ok(off)
    }

    /// Timing experiments (TODO V10): rebuilds `vit_attn` with `kt` key tiles per chunk (4 or 8) and the
    /// ablation `abl` of the kernel's comment (0 = none; anything else gives wrong embeddings), `heads` heads
    /// per dispatch.
    pub fn set_attn_form(&mut self, gpu: &Gpu, kt: u32, abl: u32, heads: u32) -> Result<()> {
        assert!((1..=16).contains(&heads));
        self.attn_heads = heads;
        let k = gpu.kernel("vit_attn", kernels::VIT_ATTN, 32, &[kt, abl])?;
        gpu.destroy_kernel(std::mem::replace(&mut self.k.attn, k));
        Ok(())
    }

    /// Bytes of all weight tiles.
    pub fn weight_bytes(&self) -> u64 {
        self.tiles.bytes
    }

    /// Device bytes of scratch an image needs ([`Vit::encode_in`]).
    pub fn scratch_bytes(&self) -> u64 {
        self.lay.work
    }

    /// Encodes one preprocessed image: `[nx · ny][proj]` embeddings, row-major over the grid. With `timed`,
    /// also the GPU time per kernel (timestamps serialise the dispatches: for profiles, not for totals).
    pub fn encode(
        &mut self,
        gpu: &Gpu,
        px: &Pixels,
        timed: bool,
    ) -> Result<(Vec<f32>, Option<Timings>)> {
        self.encode_pair(gpu, px, None, timed)
    }

    /// [`Vit::encode_pair_in`] in the tower's own scratch.
    pub fn encode_pair(
        &mut self,
        gpu: &Gpu,
        px: &Pixels,
        second: Option<&Pixels>,
        timed: bool,
    ) -> Result<(Vec<f32>, Option<Timings>)> {
        let work = self
            .work
            .take()
            .expect("tower built without scratch: encode_pair_in");
        let r = self.encode_pair_in(gpu, px, second, timed, &work);
        self.work = Some(work);
        r
    }

    /// [`Vit::encode`] in the scratch `work` (its first [`Vit::scratch_bytes`] bytes are overwritten).
    pub fn encode_in(
        &mut self,
        gpu: &Gpu,
        px: &Pixels,
        timed: bool,
        work: &Buffer,
    ) -> Result<(Vec<f32>, Option<Timings>)> {
        self.encode_pair_in(gpu, px, None, timed, work)
    }

    /// One frame pair of a video (TODO AV5, `research/01` §13.4): the first temporal slice of the patch
    /// embedding on `px`, the second on `second`; the rest of the tower is that of a picture, and so are
    /// the `[nx · ny][proj]` embeddings. Without a second frame this is [`Vit::encode_in`] — a still
    /// image, or the odd last frame of a video.
    pub fn encode_pair_in(
        &mut self,
        gpu: &Gpu,
        px: &Pixels,
        second: Option<&Pixels>,
        timed: bool,
        work: &Buffer,
    ) -> Result<(Vec<f32>, Option<Timings>)> {
        assert!(
            px.grid.tokens() <= self.max_tokens,
            "image of {} tokens, tower built for {}",
            px.grid.tokens(),
            self.max_tokens
        );
        assert_eq!(
            (px.w % self.cfg.align(), px.h % self.cfg.align()),
            (0, 0),
            "image size"
        );
        assert!(
            work.size >= self.lay.work && work.heap == Heap::Device,
            "scratch too small"
        );
        let (n, pw) = self.stage(px);
        if let Some(b) = second {
            assert_eq!(
                (b.w, b.h),
                (px.w, px.h),
                "the frames of a pair have one size"
            );
            let at = self.lay.px + self.lay.px_frame;
            floats(&mut self.io, at, b.data.len()).copy_from_slice(&b.data);
        }
        debug_assert!(x_bytes(n, FF) <= self.lay.qkv - self.lay.t);
        self.wa = work.addr;
        let mut r = gpu.record(timed)?;
        self.record(&mut r, n, pw, work, second.is_some());
        let cmds = r.finish()?;
        let t = gpu.run(&cmds)?;
        let len = (n / 4) as usize * self.cfg.proj;
        Ok((floats(&mut self.io, self.lay.emb, len).to_vec(), t))
    }

    pub fn destroy(self, gpu: &Gpu) {
        let k = self.k;
        for k in [k.unfold, k.add, k.ln, k.ln_merge, k.gelu, k.qkv, k.attn] {
            gpu.destroy_kernel(k);
        }
        self.gemm.destroy(gpu);
        for b in [self.wbuf, self.pbuf, self.io]
            .into_iter()
            .chain(self.work)
            .chain(self.card)
        {
            gpu.free(b);
        }
    }
}
