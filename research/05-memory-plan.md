# 05 — Device and host memory plan (TODO 4.1)

Written 2026-12-04. Every tensor size comes from the shard-1 tensor directory (`tools/active.py` and a per-role
sum over the same parse). Heap sizes come from `vulkaninfo` and the amdgpu sysfs counters, read with no model
loaded. Cache and state sizes are computed from `research/01` §6.5 and §15.3. Nothing here has run on the GPU yet.

## 1. What the card offers (measured)

| Item | Value |
| --- | --- |
| Heap 0, DEVICE_LOCAL | 24,696,061,952 B = **23.00 GiB** |
| Heap 2, DEVICE_LOCAL + HOST_VISIBLE (BAR) | **1.00 GiB**. Resizable BAR is not active (`mem_info_vis_vram_total` = 1 GiB) |
| Heap 1, host (GTT) | 30.95 GiB |
| `maxMemoryAllocationSize` = `maxBufferSize` = `maxStorageBufferRange` | 0xfffffffc (**< 4 GiB per allocation and per buffer**) |
| `bufferDeviceAddress` | supported |
| Desktop use now (no model loaded) | 1.75 GB VRAM total, of which 0.30 GB is BAR, so ≈ 1.35 GiB in heap 0. Peaks up to 2.3 GB were seen earlier (`research/00`) |
| Free for the engine | heap 0: ≈ 21.65 GiB now, ≈ 20.9 GiB at the desktop's worst; BAR: ≈ 0.70 GiB |
| **Measured in 4.2** (`crates/gpu/examples/vram_probe`) | the `VK_EXT_memory_budget` budget for heap 0 is **21.38 GiB** (= 23.00 minus the desktop's 1.62 GiB, no extra driver reserve); BAR budget 0.72 GiB. 22 GiB allocated and touched in 1 GiB steps: all of it in VRAM, GTT unchanged |
| iGPU | card0 (Raphael, 512 MiB carve-out). The desktop could move there later (Phase 10) |

What this means:
- The 19 GiB of weights need at least 6 allocations. Plan on arenas of ≤ 2 GiB holding whole tensors, and pass
  each tensor to its kernel as a 64-bit device address (Decision B already chose BDA). Then the 4 GiB
  descriptor-range limit never applies.
- The BAR is small. The engine cannot map its weight memory, so loading goes through host staging buffers and
  `vkCmdCopyBuffer` (§5). Small hot buffers that the host writes every token (token ids, PLE rows, sampler
  parameters) are the right use for the BAR.
- If memory runs out, the driver evicts buffers to GTT. The baseline measured 70–74 tok/s when that happened.
  The engine has to check `VK_EXT_memory_budget` before it allocates and refuse to load when headroom is short
  (8.5).

## 2. Weights (shard 1, 911 tensors, 19.097 GiB)

| Role | Bytes | GiB | Placement |
| --- | --- | --- | --- |
| Routed experts, trunk (40 × 3 tensors of 136–144 MiB) | 17,448,304,640 | 16.250 | heap 0 |
| Trunk dense (attention, GDN, HC, shared experts, routers, PLE dense, global mixers) | 1,696,272,896 | 1.580 | heap 0 |
| LM head `output.weight` (Q6_K, the largest tensor at 397.9 MiB) | 417,177,600 | 0.389 | heap 0 |
| MTP block experts | 553,648,128 | 0.516 | heap 0 |
| MTP block dense | 40,238,080 | 0.037 | heap 0 |
| Token embedding (Q5_K) | 349,634,560 | 0.326 | **BAR heap** (see below) |
| **Device total** | 20,505,275,904 | **19.097** | |

Token embedding: decode only needs one row (1,408 B) per token, so it could live on the host. The MTP draft
chain needs the embedding of a token that was just sampled on the GPU (draft 2 takes draft 1's token). With the
table on the host, every draft step would cost a round trip of about 30 µs (spike A2). The table therefore stays
on the device, in the BAR heap. That memory is still VRAM, so GPU reads run at full speed, and heap 0 keeps the
space. If the BAR runs short, the table goes to heap 0. Moving it to the host is the last resort, and it costs
one round trip per draft step.

Layout: weights stay in the file's native blocks for v0 (4.3). The repack in 5.4 may change their size, but the
lossless ones don't. Experts of one layer stay together, `[gate | up | down]` per layer, so that one arena holds
whole layers.

## 3. KV and indexer cache

Attention layers: 10 in the trunk (3, 7, …, 39) plus `blk.40` in the MTP context. Each one stores K [2 × 256]
and V [2 × 256] per token, plus indexer keys.

**Indexer: store only the pooled keys, once per block, not per token.** llama.cpp stores a 256-wide row per
token (raw key 128 | pooled 128). Scoring reads only the pooled keys, one per 4-token block. Raw keys are read
only to build the pool of a block that has just been completed. The engine keeps:
- `pooled[b]`: 128 values per completed block, so 32 values per token. It is rounded to F16 exactly as in
  llama.cpp, because the pooled value is built from F16-rounded raw keys (`research/01` §6.5) and that keeps
  block selection bit-identical to the CPU reference.
- `raw_ring`: the raw keys of the last 8 tokens per layer (F16, 2 KiB). This covers the incomplete block and a
  rejected speculation window of up to 4 tokens that crosses a block boundary.
- Prefix reuse (7.6) truncates to a multiple of 4 and re-prefills the up to 3 tokens after that point, so a
  truncation never needs a raw key older than the ring.

Bytes per token for one attention layer:

| Format | K + V | Indexer (pooled F16) | Per layer | Trunk (×10) | MTP (×1) |
| --- | --- | --- | --- | --- | --- |
| F16 | 2,048 | 64 | 2,112 | 21,120 | 2,112 |
| q8_0 (34 B per 32 values, as in the baseline) | 1,088 | 64 | 1,152 | 11,520 | 1,152 |

At 131072 tokens: F16 needs 2.578 GiB in the trunk plus 0.258 GiB for MTP; **q8_0 needs 1.406 + 0.141 GiB**.
At 65536 tokens: F16 needs 1.289 + 0.129 GiB.

Decision for the plan:
- **Parity and correctness work (4.x–6.x): F16 KV at ≤ 65536 context.** The CPU reference already emulates F16
  K/V, so GPU-vs-reference comparisons stay tight.
- **Serving at 131072: q8_0 K/V**, the same format as the baseline, with one F16 scale per 32 values and
  dequantisation inside the attention kernel. It is a number-format change, so it has to pass the KL gate
  (Phase 9). At 131072, F16 does not fit with the desktop running (§6).
- Layout: one buffer per layer, `[cell][kv_head][256]` with K and V in separate planes, so that the attention
  kernel reads one KV head's selected cells contiguously. Pooled keys go in `[block][128]`, one buffer per layer.

## 4. Recurrent and per-sequence state (heap 0)

| Item | Size |
| --- | --- |
| GDN states, 30 × 32 heads × 128 × 128 f32 | 62.9 MB |
| GDN conv windows, 30 × 3 × 8192 f32 | 2.9 MB |
| GDN replay buffers (Phase 6: pending inputs + longer conv windows at n_pend = 4) | ≈ 6 MB |
| PLE conv window, 9 × 8192 f32 | 0.3 MB |
| Block / cell metadata (positions per cell, block count) | kept on the host; the device gets scalars per step |

Prefix-reuse checkpoints (7.6) are about 66 MB each (GDN state + conv). They live in **host RAM** and are copied
back when needed: 2 × 33 MB at about 20 GB/s is roughly 3–4 ms, far less than a re-prefill.

## 5. Scratch, staging and the per-step buffer

| Buffer | Heap | Size | Notes |
| --- | --- | --- | --- |
| Decode activations (wide residual 4 × 2048, qkv 12288, MoE hidden 8 × 512, int8 copies, router 256, indexer scores up to 32,768 blocks) | heap 0 | ≤ 8 MiB | reused across layers |
| Logits 248,320 f32 + sampler workspace | heap 0 | 2 MiB | only the token id goes back to the host (4.10) |
| Verify window (Phase 6, up to 4 columns) | heap 0 | ≤ 32 MiB | |
| Prefill activations, ubatch 512 (residual in/out 32 MiB, qkv 24 MiB, q+gate 16 MiB, PLE 16 MiB, MoE grouping, flash-style attention tiles) | heap 0 | **≤ 256 MiB budget** | attention score matrices are never materialised |
| Step buffer: token ids, positions, PLE rows (16 × 72 B per token), sampler parameters, draft ids, accept count | **BAR** | 1 MiB | the host writes it directly and the GPU reads it; read back through a mapped coherent buffer |
| Load staging | host (heap 1) | 2 × 64 MiB | double-buffered `vkCmdCopyBuffer` from the mmapped file |

Expected load time: 19.1 GiB over PCIe 4.0 x16 (about 25 GB/s) is roughly 1 s when the file is in the page cache.
A cold disk read is slower; 4.3 will measure it.

## 6. Totals

At **131072 context, q8_0 KV (serving)**:

| | heap 0 (GiB) | BAR (GiB) |
| --- | --- | --- |
| Weights except token embedding | 18.771 | |
| Token embedding | | 0.326 |
| Trunk KV + pooled indexer | 1.406 | |
| MTP KV + pooled indexer | 0.141 | |
| GDN + PLE state, replay buffers | 0.068 | |
| Scratch (prefill budget, decode, verify, logits) | 0.290 | |
| Step buffer | | 0.001 |
| Driver overhead (pipelines, descriptors, command buffers), estimate | 0.100 | |
| **Total** | **20.78** | **0.33** |
| Free (measured budget now / desktop at worst) | 21.38 / 20.9 | 0.72 |
| **Headroom** | **0.60 / 0.12** | **0.39** |

At **65536 context, F16 KV (parity runs)**: heap 0 is 18.771 + 1.418 + 0.068 + 0.290 + 0.100 = **20.65 GiB**.

At 131072 with F16 KV, heap 0 would need 22.0 GiB, which does not fit. That is why serving uses q8_0.

For comparison, the baseline at 131072 uses 19.2 GiB of weights, 1.36 GiB KV q8_0, 0.34 GiB indexer keys and
0.35 GiB of compute buffers, 21.25 GiB in all, and it runs next to the desktop today. The plan above uses about
0.15 GiB less VRAM in total, mostly because it keeps pooled indexer keys only.

**Measured in 4.9** (`crates/engine/tests/memory.rs`, weights + every pipeline + all buffers above touched, desktop at
1.69 GiB): 131072 + q8_0 → heap 0 usage 20.68 GiB, 0.31 GiB free (budget 20.98), GTT unchanged; with ubatch-256 scratch
0.43 GiB. 65536 + F16 → 0.44 GiB free. At the desktop's worst (+0.45 GiB) that is 0.18 / 0.31 GiB, so lever 1 below is
needed to keep the 0.25 GiB margin at 131072.

When the desktop peaks, headroom in heap 0 is thin (0.12 GiB). Levers, in order of cost:
1. Smaller prefill scratch (ubatch 256): −0.13 GiB.
2. Pooled keys in q8_0 instead of F16: −0.04 GiB (a number-format change, so KL gate).
3. MTP KV (0.14 GiB) to the BAR heap if the BAR has room. The MTP experts (0.52 GiB) stay, because
   speculation is needed for the speed targets.
4. Token embedding to the host, at the round-trip cost described in §2.
5. Move the desktop to the iGPU (Phase 10). That frees about 1.6 GiB.

## 7. Host RAM (62 GiB)

| Item | Size | Notes |
| --- | --- | --- |
| PLE n-gram table (shard 2, IQ4_NL) | 11.5 GB | mmapped. Random 16-row gathers per token. mlock it once 0.8 / 8.7 raise the memlock limit; until then it relies on the page cache |
| Shard 1 during load | 20.5 GB | mmapped, read once, then released with `madvise(MADV_DONTNEED)`. The page cache may keep it, which helps reloads |
| Prefix checkpoints | 66 MB each | a handful |
| Staging | 128 MiB | |

## 8. Rules that follow for 4.2 / 4.3

- The allocator hands out arenas of ≤ 2 GiB from heap 0 and one arena from the BAR heap. Tensors are packed
  256-byte aligned, and every kernel gets device addresses, never descriptor ranges.
- Before any allocation: query `VK_EXT_memory_budget` for heap 0 and the BAR. Refuse to load when the total of
  §6 + 0.25 GiB is more than the budget. The error message names the heap and the shortfall.
- KV format and context size are load-time parameters (F16 @ 65536 for tests, q8_0 @ 131072 for serving).
- Nothing in the per-token path allocates.
