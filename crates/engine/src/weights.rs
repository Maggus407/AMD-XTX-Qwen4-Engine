//! Weight placement and upload (TODO 4.3, `research/05-memory-plan.md` §2).
//!
//! - Every shard-1 tensor goes to the device in the file's native block format, in file order
//!   (which keeps each layer's tensors together), packed into arenas of ≤ 2 GiB, 256-byte aligned.
//! - `token_embd.weight` goes to the BAR heap (device memory, read by the MTP draft chain) when that heap
//!   has room, else to the device heap.
//! - The PLE n-gram table (shard 2) stays on the host (mmap).
//! - [`verify`] hashes every tensor on the GPU and compares with the same hash of the mmapped file.

use gguf::{GgmlType, Model};
use gpu::{ALIGN, ARENA_MAX, Arena, Args, Gpu, Heap, Result, Staging, kernels};
use rayon::prelude::*;
use std::collections::HashMap;
use std::time::Instant;

/// Tensors that never go to the GPU.
pub const HOST_ONLY: &[&str] = &["per_layer_token_embd.weight"];
/// Tensors placed in the BAR heap.
pub const BAR: &[&str] = &["token_embd.weight"];
/// BAR bytes that must stay free after the weights for [`load`] to use that heap.
const BAR_KEEP: u64 = 64 << 20;

#[derive(Clone, Debug)]
pub struct Placement {
    /// Index into `Model::tensors()`.
    pub tensor: usize,
    pub heap: Heap,
    /// Index into the arena list of that heap's plan.
    pub arena: usize,
    pub offset: u64,
    pub bytes: u64,
}

/// Arena sizes and tensor placements; pure function of the tensor directory.
#[derive(Clone, Debug)]
pub struct Plan {
    pub placements: Vec<Placement>,
    /// (heap, size) per arena, sizes rounded up to [`ALIGN`].
    pub arenas: Vec<(Heap, u64)>,
}

impl Plan {
    pub fn bytes(&self, heap: Heap) -> u64 {
        self.arenas
            .iter()
            .filter(|a| a.0 == heap)
            .map(|a| a.1)
            .sum()
    }
}

pub fn plan(model: &Model) -> Plan {
    plan_with(model, true)
}

/// [`plan`]; with `bar` false the [`BAR`] tensors go to the device heap as well (no kernel or host code
/// depends on where a weight lives: the 1 GiB window is shared with the desktop and can be full).
pub fn plan_with(model: &Model, bar: bool) -> Plan {
    plan_with_budget(model, bar, None)
}

fn is_routed_exps(name: &str) -> bool {
    name.ends_with(".ffn_gate_exps.weight")
        || name.ends_with(".ffn_up_exps.weight")
        || name.ends_with(".ffn_down_exps.weight")
}

fn block_index(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    rest[..dot].parse().ok()
}

fn append_to_arenas(
    indices: &[usize],
    ts: &[gguf::TensorInfo],
    heap: Heap,
    arenas: &mut Vec<(Heap, u64)>,
    cur: &mut Option<usize>,
    placements: &mut Vec<Placement>,
) {
    for &i in indices {
        let t = &ts[i];
        let bytes = t.n_bytes();
        assert!(bytes <= ARENA_MAX, "{} does not fit one arena", t.name);
        let a = match *cur {
            Some(a) if arenas[a].1.next_multiple_of(ALIGN) + bytes <= ARENA_MAX => a,
            _ => {
                arenas.push((heap, 0));
                arenas.len() - 1
            }
        };
        *cur = Some(a);
        let offset = arenas[a].1.next_multiple_of(ALIGN);
        arenas[a].1 = offset + bytes;
        placements.push(Placement {
            tensor: i,
            heap,
            arena: a,
            offset,
            bytes,
        });
    }
}

fn simulate_device_bytes(
    indices: &[usize],
    ts: &[gguf::TensorInfo],
    arenas: &[(Heap, u64)],
    cur: Option<usize>,
) -> u64 {
    let mut dev_total: u64 = arenas
        .iter()
        .enumerate()
        .filter(|&(idx, a)| a.0 == Heap::Device && Some(idx) != cur)
        .map(|(_, a)| a.1.next_multiple_of(ALIGN))
        .sum();
    let mut cur_used = cur.map(|idx| arenas[idx].1).unwrap_or(0);
    for &i in indices {
        let bytes = ts[i].n_bytes();
        let next_off = cur_used.next_multiple_of(ALIGN);
        if cur_used > 0 && next_off + bytes <= ARENA_MAX {
            cur_used = next_off + bytes;
        } else {
            if cur_used > 0 {
                dev_total += cur_used.next_multiple_of(ALIGN);
            }
            cur_used = bytes;
        }
    }
    if cur_used > 0 {
        dev_total += cur_used.next_multiple_of(ALIGN);
    }
    dev_total
}

/// Like [`plan_with`], but when `device_budget` is `Some(max_bytes)`, keeps all dense/non-expert
/// tensors in [`Heap::Device`] and overflows whole MoE layers' routed-expert tensors to
/// [`Heap::Host`] once `Heap::Device` would exceed `max_bytes` (prioritizing `blk.40` MTP first).
pub fn plan_with_budget(model: &Model, bar: bool, device_budget: Option<u64>) -> Plan {
    let ts = model.tensors();
    let mut order: Vec<usize> = (0..ts.len())
        .filter(|&i| ts[i].shard == 0 && !HOST_ONLY.contains(&ts[i].name.as_str()))
        .collect();
    order.sort_by_key(|&i| ts[i].offset);

    let mut bar_tensors = Vec::new();
    let mut dev_dense = Vec::new();
    let mut exp_groups: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut group_order: Vec<usize> = Vec::new();

    for &i in &order {
        let name = &ts[i].name;
        if bar && BAR.contains(&name.as_str()) {
            bar_tensors.push(i);
        } else if is_routed_exps(name) {
            let blk = block_index(name).unwrap_or(usize::MAX);
            if !exp_groups.contains_key(&blk) {
                group_order.push(blk);
            }
            exp_groups.entry(blk).or_default().push(i);
        } else {
            dev_dense.push(i);
        }
    }
    // Keep MTP block (blk.40) resident first; place broadest trunk layers next so the sparsest
    // layers (lowest unique expert count / highest LFU hit rate) spill to Host first.
    const SPARSE_SPILL_ORDER: &[usize] = &[19, 24, 20, 15, 27, 16, 10, 31, 6, 28, 7, 32, 25, 33, 34];
    group_order.sort_by_key(|&b| {
        if b == 40 {
            (0usize, 0usize, b)
        } else if let Some(pos) = SPARSE_SPILL_ORDER.iter().position(|&x| x == b) {
            (2usize, SPARSE_SPILL_ORDER.len() - pos, b)
        } else {
            (1usize, 0usize, b)
        }
    });

    let mut arenas: Vec<(Heap, u64)> = Vec::new();
    let mut placements = Vec::new();

    let mut cur_dev = None;
    append_to_arenas(
        &dev_dense,
        ts,
        Heap::Device,
        &mut arenas,
        &mut cur_dev,
        &mut placements,
    );

    let mut host_exps = Vec::new();
    for blk in group_order {
        let grp = &exp_groups[&blk];
        let fits = match device_budget {
            None => true,
            Some(max_b) => simulate_device_bytes(grp, ts, &arenas, cur_dev) <= max_b,
        };
        if fits {
            append_to_arenas(
                grp,
                ts,
                Heap::Device,
                &mut arenas,
                &mut cur_dev,
                &mut placements,
            );
        } else {
            host_exps.extend_from_slice(grp);
        }
    }

    let mut cur_bar = None;
    append_to_arenas(
        &bar_tensors,
        ts,
        Heap::Bar,
        &mut arenas,
        &mut cur_bar,
        &mut placements,
    );

    let mut cur_host = None;
    append_to_arenas(
        &host_exps,
        ts,
        Heap::Host,
        &mut arenas,
        &mut cur_host,
        &mut placements,
    );

    for a in &mut arenas {
        a.1 = a.1.next_multiple_of(ALIGN);
    }
    Plan { placements, arenas }
}

/// A tensor resident on the GPU.
#[derive(Clone, Debug)]
pub struct DeviceTensor {
    pub name: String,
    pub ty: GgmlType,
    pub dims: Vec<u64>,
    pub bytes: u64,
    pub heap: Heap,
    pub arena: usize,
    pub offset: u64,
    /// Device address of the first byte.
    pub addr: u64,
}

pub struct DeviceWeights {
    pub arenas: Vec<Arena>,
    pub tensors: Vec<DeviceTensor>,
    index: HashMap<String, usize>,
}

impl DeviceWeights {
    pub fn get(&self, name: &str) -> Option<&DeviceTensor> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }
    pub fn free(self, gpu: &Gpu) {
        for a in self.arenas {
            gpu.free(a.buffer);
        }
    }
}

#[derive(Debug, Clone)]
pub struct LoadReport {
    pub device_bytes: u64,
    pub bar_bytes: u64,
    pub tensors: usize,
    pub arenas: usize,
    /// Wall time of allocation + upload (until the last copy landed).
    pub upload_s: f64,
}

/// Allocates the arenas of [`plan`] and uploads every tensor. Fails before allocating anything if
/// either heap's budget lacks `reserve` bytes of headroom on top of the weights.
pub fn load(gpu: &Gpu, model: &Model, reserve: u64) -> Result<(DeviceWeights, LoadReport)> {
    // The n-gram table is read by row on the host for every token; from a cold page cache that is one
    // disk read per row (0.4–0.7 ms per token measured 2026-12-06 with 1.7 of 10.7 GiB cached, against
    // 0.02 ms warm). Read the whole table into the page cache in the background.
    for t in model.tensors() {
        if HOST_ONLY.contains(&t.name.as_str()) {
            model.prefetch(t);
        }
    }
    load_planned(gpu, model, reserve)
}

/// Fills `out` with a tensor's bytes from `at` by file reads on [`gguf::READ_LANES`] parallel streams
/// (not through the mmap: see [`Model::read_at`]).
fn read(model: &Model, t: &gguf::TensorInfo, at: u64, out: &mut [u8]) -> Result<()> {
    let part = out.len().div_ceil(gguf::READ_LANES).max(1 << 20);
    out.par_chunks_mut(part)
        .enumerate()
        .try_for_each(|(k, c)| model.read_at(t, at + (k * part) as u64, c, k))
        .map_err(|e| gpu::Error::Io(format!("{}: {e}", t.name)))
}

fn load_planned(gpu: &Gpu, model: &Model, reserve: u64) -> Result<(DeviceWeights, LoadReport)> {
    let mut p = plan(model);
    // The BAR heap also holds the step and prefill input buffers: keep BAR_KEEP free for them, else place
    // everything in the device heap.
    let bar_ok = gpu
        .check_budget(Heap::Bar, p.bytes(Heap::Bar), BAR_KEEP)
        .is_ok();
    if !bar_ok {
        p = plan_with(model, false);
    }
    let dev_free = gpu.budget(Heap::Device)?.free();
    if p.bytes(Heap::Device) + reserve > dev_free {
        let max_dev = dev_free.saturating_sub(reserve);
        p = plan_with_budget(model, bar_ok, Some(max_dev));
        let host_bytes = p.bytes(Heap::Host);
        if host_bytes > 0 {
            let host_tensors = p.placements.iter().filter(|pl| pl.heap == Heap::Host).count();
            eprintln!(
                "weights: VRAM budget {:.2} GiB (free {:.2} GiB - reserve {:.2} GiB): device {:.2} GiB, host {:.2} GiB ({} MoE tensors)",
                gpu::gib(max_dev),
                gpu::gib(dev_free),
                gpu::gib(reserve),
                gpu::gib(p.bytes(Heap::Device)),
                gpu::gib(host_bytes),
                host_tensors,
            );
        }
    }
    gpu.check_budget(Heap::Device, p.bytes(Heap::Device), reserve)?;
    let t0 = Instant::now();
    let mut arenas = Vec::with_capacity(p.arenas.len());
    for &(heap, size) in &p.arenas {
        match gpu.arena(heap, size) {
            Ok(a) => arenas.push(a),
            Err(e) => {
                for a in arenas {
                    gpu.free(a.buffer);
                }
                return Err(e);
            }
        }
    }
    let mut st = Staging::new(gpu, 64 << 20)?;
    // `LOAD_MMAP=1`: copy from the mapping as before 2026-12-08, for the A/B of the two paths.
    let mmap = std::env::var_os("LOAD_MMAP").is_some();
    let ts = model.tensors();
    let mut tensors = Vec::with_capacity(p.placements.len());
    let mut index = HashMap::new();
    for pl in &p.placements {
        let t = &ts[pl.tensor];
        let a = &mut arenas[pl.arena];
        if mmap {
            st.upload(gpu, &a.buffer, pl.offset, model.data(t))?;
        } else {
            st.upload_with(gpu, &a.buffer, pl.offset, t.n_bytes(), |at, out| {
                read(model, t, at, out)
            })?;
        }
        a.used = a.used.max(pl.offset + pl.bytes);
        index.insert(t.name.clone(), tensors.len());
        tensors.push(DeviceTensor {
            name: t.name.clone(),
            ty: t.ty,
            dims: t.dims.clone(),
            bytes: pl.bytes,
            heap: pl.heap,
            arena: pl.arena,
            offset: pl.offset,
            addr: a.buffer.addr + pl.offset,
        });
    }
    st.flush(gpu)?;
    st.destroy(gpu);
    let report = LoadReport {
        device_bytes: p.bytes(Heap::Device),
        bar_bytes: p.bytes(Heap::Bar),
        tensors: tensors.len(),
        arenas: arenas.len(),
        upload_s: t0.elapsed().as_secs_f64(),
    };
    Ok((
        DeviceWeights {
            arenas,
            tensors,
            index,
        },
        report,
    ))
}

/// Order-independent hash of a byte range; identical to `kernels/checksum.comp`.
pub fn cpu_hash(bytes: &[u8]) -> [u32; 2] {
    let (mut a, mut b) = (0u32, 0u32);
    let mut i = 0u32;
    let mut it = bytes.chunks_exact(4);
    for w in &mut it {
        let w = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
        a = a.wrapping_add(w.wrapping_mul(i.wrapping_mul(0x9E37_79B1) | 1));
        b = b.wrapping_add(w ^ i.wrapping_mul(0x85EB_CA77));
        i = i.wrapping_add(1);
    }
    let r = it.remainder();
    if !r.is_empty() {
        let mut t = [0u8; 4];
        t[..r.len()].copy_from_slice(r);
        let w = u32::from_le_bytes(t);
        a = a.wrapping_add(w.wrapping_mul(i.wrapping_mul(0x9E37_79B1) | 1));
        b = b.wrapping_add(w ^ i.wrapping_mul(0x85EB_CA77));
    }
    [a, b]
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HashArgs {
    src: u64,
    dst: u64,
    nbytes: u32,
    slot: u32,
}
unsafe impl Args for HashArgs {}

#[derive(Debug, Clone)]
pub struct VerifyReport {
    pub checked: usize,
    pub bytes: u64,
    /// Names of tensors whose device hash differs from the file.
    pub mismatches: Vec<String>,
    pub gpu_s: f64,
    pub cpu_s: f64,
}

/// Hashes every resident tensor on the GPU and compares with the mmapped file.
pub fn verify(gpu: &Gpu, model: &Model, w: &DeviceWeights) -> Result<VerifyReport> {
    let n = w.tensors.len();
    let out = gpu.buffer(Heap::Bar, (n * 8) as u64)?;
    let k = gpu.kernel("checksum", kernels::CHECKSUM, 32, &[])?;
    let t0 = Instant::now();
    let r = gpu.once(|r| {
        r.fill(&out, 0, (n * 8) as u64, 0);
        r.barrier();
        for (slot, t) in w.tensors.iter().enumerate() {
            let words = t.bytes.div_ceil(4) as u32;
            let groups = words.div_ceil(256).min(96 * 8);
            r.dispatch(
                &k,
                [groups, 1, 1],
                &HashArgs {
                    src: t.addr,
                    dst: out.addr,
                    nbytes: t.bytes as u32,
                    slot: slot as u32,
                },
            );
        }
        r.barrier_host();
    });
    let gpu_s = t0.elapsed().as_secs_f64();
    let mut got = vec![0u8; n * 8];
    let r = r.and_then(|_| gpu.download(&out, 0, &mut got));
    gpu.destroy_kernel(k);
    gpu.free(out);
    r?;
    let t1 = Instant::now();
    let want: Vec<[u32; 2]> = w
        .tensors
        .par_iter()
        .map(|t| cpu_hash(model.data(model.tensor(&t.name).expect("tensor"))))
        .collect();
    let cpu_s = t1.elapsed().as_secs_f64();
    let mut mismatches = Vec::new();
    for (i, t) in w.tensors.iter().enumerate() {
        let g = [
            u32::from_le_bytes(got[8 * i..8 * i + 4].try_into().unwrap()),
            u32::from_le_bytes(got[8 * i + 4..8 * i + 8].try_into().unwrap()),
        ];
        if g != want[i] {
            mismatches.push(t.name.clone());
        }
    }
    Ok(VerifyReport {
        checked: n,
        bytes: w.tensors.iter().map(|t| t.bytes).sum(),
        mismatches,
        gpu_s,
        cpu_s,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_tail_and_order() {
        assert_eq!(cpu_hash(&[]), [0, 0]);
        // a 5-byte input equals the 8-byte input with three zero bytes appended
        assert_eq!(
            cpu_hash(&[1, 2, 3, 4, 5]),
            cpu_hash(&[1, 2, 3, 4, 5, 0, 0, 0])
        );
        assert_ne!(
            cpu_hash(&[1, 2, 3, 4, 5, 6, 7, 8]),
            cpu_hash(&[5, 6, 7, 8, 1, 2, 3, 4])
        );
    }
}
