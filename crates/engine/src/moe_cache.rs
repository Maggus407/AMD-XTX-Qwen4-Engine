//! GPU MoE LRU cache for spilled (host-resident) routed-expert layers.
//!
//! Each spilled layer keeps its 256 experts in `Heap::Host` and exposes 3 `u64[256]` pointer
//! tables in `Heap::Bar` (`w_stride == 0` mode in `mvr_iq4_xs` / `mvr_q4_k`). Hot experts are
//! cached in a contiguous `Heap::Device` pool and addressed via the pointer tables with zero
//! command-buffer re-recording.

use crate::decode::Layer;
use crate::moe::{MoeW, N_EXPERT};
use crate::weights::DeviceWeights;
use gpu::{Buffer, Gpu, Heap, Recorder, Result, ReusableCmd, vk};
use std::time::Instant;

const NONE: u16 = u16::MAX;
const N_EXP: usize = N_EXPERT as usize;

#[derive(Clone, Copy, Debug)]
pub struct MoeCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub ensure_calls: u64,
    pub miss_runs: u64,
    pub dma_bytes: u64,
    pub dma_s: f64,
    pub lookup_s: f64,
    pub layer_hits: [u64; 40],
    pub layer_misses: [u64; 40],
}

impl Default for MoeCacheStats {
    fn default() -> Self {
        Self {
            hits: 0,
            misses: 0,
            ensure_calls: 0,
            miss_runs: 0,
            dma_bytes: 0,
            dma_s: 0.0,
            lookup_s: 0.0,
            layer_hits: [0; 40],
            layer_misses: [0; 40],
        }
    }
}

impl MoeCacheStats {
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            1.0
        } else {
            self.hits as f64 / total as f64
        }
    }

    pub fn delta(&self, earlier: &MoeCacheStats) -> MoeCacheStats {
        let mut lh = [0u64; 40];
        let mut lm = [0u64; 40];
        for i in 0..40 {
            lh[i] = self.layer_hits[i] - earlier.layer_hits[i];
            lm[i] = self.layer_misses[i] - earlier.layer_misses[i];
        }
        MoeCacheStats {
            hits: self.hits - earlier.hits,
            misses: self.misses - earlier.misses,
            ensure_calls: self.ensure_calls - earlier.ensure_calls,
            miss_runs: self.miss_runs - earlier.miss_runs,
            dma_bytes: self.dma_bytes - earlier.dma_bytes,
            dma_s: self.dma_s - earlier.dma_s,
            lookup_s: self.lookup_s - earlier.lookup_s,
            layer_hits: lh,
            layer_misses: lm,
        }
    }
}

struct CachedLayer {
    ptrs_bar: Buffer,
    host_buf: [vk::Buffer; 3],
    host_off: [u64; 3],
    host_addr: [u64; 3],
    stride: [u64; 3],
}

pub struct MoeCache {
    pool: Buffer,
    pub ids_bar: Buffer,
    copy_cmd: ReusableCmd,
    slot_bytes: u64,
    up_off: u64,
    down_off: u64,
    layers: Vec<Option<CachedLayer>>,
    pub spilled: Vec<usize>,
    n_slots: usize,
    n_slots_max: usize,
    n_slots_deep: usize,
    kv_planes_bytes: u64,
    kv_active: bool,
    filled: usize,
    tick: u64,
    last_used: Vec<u64>,
    owner: Vec<(u16, u16)>,
    slot_of: Vec<[u16; N_EXP]>,
    freq: Vec<[u16; N_EXP]>,
    pub stats: MoeCacheStats,
}

impl MoeCache {
    /// Builds a GPU MoE LRU cache if any trunk layer (`0..layers.len()`) has its routed experts
    /// in `Heap::Host`. Leaves `head_reserve + DEVICE_KEEP` bytes free in `Heap::Device`.
    /// When `kv_planes_bytes > 0`, reserves that many bytes at the tail of `pool` for KV slot
    /// planes whenever `set_kv_active(true)` is enabled.
    pub(crate) fn new(
        gpu: &Gpu,
        dw: &DeviceWeights,
        layers: &mut [Layer],
        head_reserve: u64,
        kv_planes_bytes: u64,
    ) -> Result<Option<MoeCache>> {
        let mut spilled = Vec::new();
        let mut slot_bytes = 0u64;
        let mut up_off = 0u64;
        let mut down_off = 0u64;

        let mut layer_entries: Vec<Option<CachedLayer>> = (0..layers.len()).map(|_| None).collect();

        for il in 0..layers.len() {
            let Some(tg) = dw.get(&format!("blk.{il}.ffn_gate_exps.weight")) else {
                continue;
            };
            if tg.heap != Heap::Host {
                continue;
            }
            let tu = dw
                .get(&format!("blk.{il}.ffn_up_exps.weight"))
                .expect("ffn_up_exps");
            let td = dw
                .get(&format!("blk.{il}.ffn_down_exps.weight"))
                .expect("ffn_down_exps");

            let sg = tg.bytes / N_EXPERT;
            let su = tu.bytes / N_EXPERT;
            let sd = td.bytes / N_EXPERT;
            let sb = (sg + su + sd).next_multiple_of(256);
            if slot_bytes == 0 {
                slot_bytes = sb;
                up_off = sg;
                down_off = sg + su;
            } else {
                assert_eq!(slot_bytes, sb, "uniform MoE expert slot size");
            }

            let ptrs_bar = gpu.buffer(Heap::Bar, 3 * N_EXPERT * 8)?;
            let mut cl = CachedLayer {
                ptrs_bar,
                host_buf: [
                    dw.arenas[tg.arena].buffer.buf,
                    dw.arenas[tu.arena].buffer.buf,
                    dw.arenas[td.arena].buffer.buf,
                ],
                host_off: [tg.offset, tu.offset, td.offset],
                host_addr: [tg.addr, tu.addr, td.addr],
                stride: [sg, su, sd],
            };
            Self::init_ptrs(&mut cl);

            // Point the layer's routed expert matrices at the BAR pointer tables (`stride = 0`).
            let paddr = cl.ptrs_bar.addr;
            layers[il].moe.gate.addr = paddr;
            layers[il].moe.gate.stride = 0;
            layers[il].moe.up.addr = paddr + (N_EXPERT * 8);
            layers[il].moe.up.stride = 0;
            layers[il].moe.down.addr = paddr + 2 * (N_EXPERT * 8);
            layers[il].moe.down.stride = 0;

            layer_entries[il] = Some(cl);
            spilled.push(il);
        }

        if spilled.is_empty() {
            return Ok(None);
        }

        let free_dev = gpu.budget(Heap::Device)?.free();
        let avail = free_dev.saturating_sub(head_reserve + gpu::DEVICE_KEEP);
        let max_experts = (spilled.len() * N_EXP) as u64;
        let kv_planes_bytes = kv_planes_bytes.next_multiple_of(256);
        let n_slots_max = (avail / slot_bytes).min(max_experts).min(u16::MAX as u64 - 1) as usize;
        let pool_bytes = (n_slots_max as u64 * slot_bytes).max(kv_planes_bytes);
        let n_slots_deep = ((pool_bytes.saturating_sub(kv_planes_bytes)) / slot_bytes)
            .min(n_slots_max as u64) as usize;
        if n_slots_max < 32 || avail < kv_planes_bytes || n_slots_deep < 32 {
            for cl in layer_entries.into_iter().flatten() {
                gpu.free(cl.ptrs_bar);
            }
            return Ok(None);
        }

        let pool = gpu.buffer(Heap::Device, pool_bytes)?;
        let ids_bar = gpu.buffer(Heap::Host, 128)?;
        let copy_cmd = gpu.reusable()?;

        eprintln!(
            "moe_cache: {} spilled layers ({:?}), {} slots ({:.1} MiB in VRAM, aged LFU{})",
            spilled.len(),
            spilled,
            n_slots_max,
            pool_bytes as f64 / (1024.0 * 1024.0),
            if kv_planes_bytes > 0 {
                format!(
                    ", {} slots when KV shared ({:.1} MiB)",
                    n_slots_deep,
                    kv_planes_bytes as f64 / (1024.0 * 1024.0)
                )
            } else {
                String::new()
            }
        );

        Ok(Some(MoeCache {
            pool,
            ids_bar,
            copy_cmd,
            slot_bytes,
            up_off,
            down_off,
            layers: layer_entries,
            spilled,
            n_slots: n_slots_max,
            n_slots_max,
            n_slots_deep,
            kv_planes_bytes,
            kv_active: false,
            filled: 0,
            tick: 0,
            last_used: vec![0u64; n_slots_max],
            owner: vec![(NONE, NONE); n_slots_max],
            slot_of: vec![[NONE; N_EXP]; layers.len()],
            freq: vec![[0u16; N_EXP]; layers.len()],
            stats: MoeCacheStats::default(),
        }))
    }

    pub(crate) fn kv_planes_base(&self) -> u64 {
        self.pool.addr + self.pool.size - self.kv_planes_bytes
    }

    pub(crate) fn kv_active(&self) -> bool {
        self.kv_active
    }

    pub(crate) fn active_slots(&self) -> (usize, usize) {
        (self.n_slots, self.n_slots_max)
    }

    pub(crate) fn memory_bytes(&self) -> (u64, u64, u64) {
        let ptrs_bar: u64 = self
            .layers
            .iter()
            .flatten()
            .map(|cl| cl.ptrs_bar.size)
            .sum();
        (self.pool.size, ptrs_bar, self.ids_bar.size)
    }

    pub(crate) fn set_kv_active(&mut self, active: bool) {
        if self.kv_planes_bytes == 0 || self.kv_active == active {
            return;
        }
        self.kv_active = active;
        if active {
            let mut evicted = 0usize;
            for s in self.n_slots_deep..self.n_slots_max {
                let (old_l, old_e) = self.owner[s];
                if old_l != NONE {
                    self.slot_of[old_l as usize][old_e as usize] = NONE;
                    let old_cl = self.layers[old_l as usize].as_mut().unwrap();
                    let oe = old_e as u64;
                    Self::write_expert_ptrs(
                        old_cl,
                        old_e as usize,
                        [
                            old_cl.host_addr[0] + oe * old_cl.stride[0],
                            old_cl.host_addr[1] + oe * old_cl.stride[1],
                            old_cl.host_addr[2] + oe * old_cl.stride[2],
                        ],
                    );
                    self.owner[s] = (NONE, NONE);
                    self.last_used[s] = 0;
                    evicted += 1;
                }
            }
            self.n_slots = self.n_slots_deep;
            self.filled = self.filled.min(self.n_slots_deep);
            eprintln!(
                "moe_cache: KV slots active -> shrinking to {}/{} slots ({} experts evicted)",
                self.n_slots_deep, self.n_slots_max, evicted
            );
        } else {
            self.n_slots = self.n_slots_max;
            eprintln!(
                "moe_cache: KV slots cleared -> expanding to {}/{} slots",
                self.n_slots_max, self.n_slots_max
            );
        }
    }

    fn init_ptrs(cl: &mut CachedLayer) {
        let ptr = unsafe { cl.ptrs_bar.bytes_mut().as_mut_ptr() as *mut u64 };
        unsafe {
            for k in 0..3 {
                let base = cl.host_addr[k];
                let st = cl.stride[k];
                let off = k * N_EXP;
                for e in 0..N_EXP {
                    ptr.add(off + e).write_volatile(base + (e as u64) * st);
                }
            }
        }
    }

    #[inline]
    fn write_expert_ptrs(cl: &mut CachedLayer, e: usize, addrs: [u64; 3]) {
        let ptr = unsafe { cl.ptrs_bar.bytes_mut().as_mut_ptr() as *mut u64 };
        unsafe {
            ptr.add(e).write_volatile(addrs[0]);
            ptr.add(N_EXP + e).write_volatile(addrs[1]);
            ptr.add(2 * N_EXP + e).write_volatile(addrs[2]);
        }
    }

    fn pick_victim(&self, tick_start: u64) -> u16 {
        let mut best_slot = 0u16;
        let mut best_key = (u16::MAX, u64::MAX);
        for (i, &(ol, oe)) in self.owner[..self.n_slots].iter().enumerate() {
            if self.last_used[i] > tick_start {
                continue;
            }
            let f = if ol == NONE {
                0
            } else {
                self.freq[ol as usize][oe as usize]
            };
            let key = (f, self.last_used[i]);
            if key < best_key {
                best_key = key;
                best_slot = i as u16;
            }
        }
        best_slot
    }

    fn decay_freqs(&mut self) {
        for &il in &self.spilled {
            for f in &mut self.freq[il] {
                *f >>= 1;
            }
        }
    }

    /// Reads `n_ids` u32 expert indices from `ids_bar` and ensures every unique expert for
    /// `layer_idx` is cached in `pool`, DMA-ing any misses from `Heap::Host` and updating `ptrs_bar`.
    pub fn ensure(&mut self, gpu: &Gpu, layer_idx: usize, n_ids: usize) -> Result<()> {
        let t_lk = Instant::now();
        self.stats.ensure_calls += 1;
        if self.stats.ensure_calls.is_multiple_of(4096) {
            self.decay_freqs();
        }
        let mut seen = [0u64; 4];
        let mut uniq = [0u16; 32];
        let mut n_uniq = 0usize;
        let ids_ptr = unsafe { self.ids_bar.bytes_mut().as_ptr() as *const u32 };
        for i in 0..n_ids {
            let e = unsafe { ids_ptr.add(i).read_volatile() } as usize;
            if e < N_EXP {
                let w = e >> 6;
                let bit = 1u64 << (e & 63);
                if (seen[w] & bit) == 0 {
                    seen[w] |= bit;
                    uniq[n_uniq] = e as u16;
                    n_uniq += 1;
                }
            }
        }

        let tick_start = self.tick;
        let mut miss_experts = [0u16; 32];
        let mut n_miss_exp = 0usize;
        // Pass 1: process all hits first so active experts cannot be evicted in this round.
        for &e in &uniq[..n_uniq] {
            self.tick += 1;
            let t = self.tick;
            self.freq[layer_idx][e as usize] = self.freq[layer_idx][e as usize].saturating_add(1);
            let s = self.slot_of[layer_idx][e as usize];
            if s != NONE {
                self.stats.hits += 1;
                if layer_idx < 40 {
                    self.stats.layer_hits[layer_idx] += 1;
                }
                self.last_used[s as usize] = t;
            } else {
                self.stats.misses += 1;
                if layer_idx < 40 {
                    self.stats.layer_misses[layer_idx] += 1;
                }
                miss_experts[n_miss_exp] = e;
                n_miss_exp += 1;
            }
        }

        // Pass 2: allocate or evict victims (skipping slots touched >= tick_start).
        let mut misses = [(0u16, 0u16); 32];
        for (idx, &e) in miss_experts[..n_miss_exp].iter().enumerate() {
            self.tick += 1;
            let t = self.tick;
            let slot = if self.filled < self.n_slots {
                let s = self.filled as u16;
                self.filled += 1;
                s
            } else {
                self.pick_victim(tick_start)
            };
            let (old_l, old_e) = self.owner[slot as usize];
            if old_l != NONE {
                self.slot_of[old_l as usize][old_e as usize] = NONE;
                let old_cl = self.layers[old_l as usize].as_mut().unwrap();
                let oe = old_e as u64;
                Self::write_expert_ptrs(
                    old_cl,
                    old_e as usize,
                    [
                        old_cl.host_addr[0] + oe * old_cl.stride[0],
                        old_cl.host_addr[1] + oe * old_cl.stride[1],
                        old_cl.host_addr[2] + oe * old_cl.stride[2],
                    ],
                );
            }
            self.owner[slot as usize] = (layer_idx as u16, e);
            self.slot_of[layer_idx][e as usize] = slot;
            self.last_used[slot as usize] = t;

            let dst_base = self.pool.addr + (slot as u64) * self.slot_bytes;
            let cl = self.layers[layer_idx].as_mut().unwrap();
            Self::write_expert_ptrs(
                cl,
                e as usize,
                [dst_base, dst_base + self.up_off, dst_base + self.down_off],
            );
            misses[idx] = (e, slot);
        }
        let n_miss = n_miss_exp;
        self.stats.lookup_s += t_lk.elapsed().as_secs_f64();

        if n_miss > 0 {
            let t_dma = Instant::now();
            self.stats.miss_runs += 1;
            let cl = self.layers[layer_idx].as_ref().unwrap();
            let pool_buf = self.pool.buf;
            let slot_bytes = self.slot_bytes;
            let offs = [0u64, self.up_off, self.down_off];
            let exp_bytes = cl.stride[0] + cl.stride[1] + cl.stride[2];
            self.stats.dma_bytes += (n_miss as u64) * exp_bytes;
            gpu.run_reusable(&self.copy_cmd, |r| {
                for &(e, slot) in &misses[..n_miss] {
                    let dst_base = (slot as u64) * slot_bytes;
                    let eu = e as u64;
                    for k in 0..3 {
                        let sz = cl.stride[k];
                        r.copy_raw(
                            cl.host_buf[k],
                            cl.host_off[k] + eu * sz,
                            pool_buf,
                            dst_base + offs[k],
                            sz,
                        );
                    }
                }
                r.barrier();
            })?;
            self.stats.dma_s += t_dma.elapsed().as_secs_f64();
        }
        Ok(())
    }

    /// Returns `(layer_bytes, n_ring)` for borrowing `self.pool` as a 1- or 2-slot prefill ring.
    pub(crate) fn prefill_ring_info(&self) -> (u64, usize) {
        let Some(&first) = self.spilled.first() else {
            return (0, 0);
        };
        let cl = self.layers[first].as_ref().unwrap();
        let layer_bytes = (N_EXPERT * cl.stride[0]).next_multiple_of(256)
            + (N_EXPERT * cl.stride[1]).next_multiple_of(256)
            + (N_EXPERT * cl.stride[2]).next_multiple_of(256);
        let usable = if self.kv_active {
            self.pool.size.saturating_sub(self.kv_planes_bytes)
        } else {
            self.pool.size
        };
        let n_ring = if usable >= 2 * layer_bytes {
            2
        } else if usable >= layer_bytes {
            1
        } else {
            0
        };
        (layer_bytes, n_ring)
    }

    pub(crate) fn ring_moe_w(&self, layer_idx: usize, slot: usize, orig: &MoeW) -> MoeW {
        let (layer_bytes, _) = self.prefill_ring_info();
        let cl = self.layers[layer_idx].as_ref().unwrap();
        let base = self.pool.addr + (slot as u64) * layer_bytes;
        let g_sz = (N_EXPERT * cl.stride[0]).next_multiple_of(256);
        let u_sz = (N_EXPERT * cl.stride[1]).next_multiple_of(256);
        let mut w = *orig;
        w.gate.addr = base;
        w.gate.stride = cl.stride[0];
        w.up.addr = base + g_sz;
        w.up.stride = cl.stride[1];
        w.down.addr = base + g_sz + u_sz;
        w.down.stride = cl.stride[2];
        w
    }

    pub(crate) fn record_ring_copy(&self, r: &mut Recorder<'_>, layer_idx: usize, slot: usize) {
        let (layer_bytes, _) = self.prefill_ring_info();
        let cl = self.layers[layer_idx].as_ref().unwrap();
        let dst_base = (slot as u64) * layer_bytes;
        let g_sz = (N_EXPERT * cl.stride[0]).next_multiple_of(256);
        let u_sz = (N_EXPERT * cl.stride[1]).next_multiple_of(256);
        let dst_offs = [0u64, g_sz, g_sz + u_sz];
        for k in 0..3 {
            r.copy_raw(
                cl.host_buf[k],
                cl.host_off[k],
                self.pool.buf,
                dst_base + dst_offs[k],
                N_EXPERT * cl.stride[k],
            );
        }
        r.barrier();
    }

    pub(crate) fn reset_after_prefill(&mut self) {
        self.filled = 0;
        self.owner.fill((NONE, NONE));
        for &il in &self.spilled {
            self.slot_of[il].fill(NONE);
            let cl = self.layers[il].as_mut().unwrap();
            Self::init_ptrs(cl);
        }
    }

    pub fn destroy(self, gpu: &Gpu) {
        gpu.destroy_reusable(self.copy_cmd);
        gpu.free(self.pool);
        gpu.free(self.ids_bar);
        for cl in self.layers.into_iter().flatten() {
            gpu.free(cl.ptrs_bar);
        }
    }
}
