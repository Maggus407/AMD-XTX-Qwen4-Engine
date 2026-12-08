# Phase 1 spike — HIP vs Vulkan on RX 7900 XTX (gfx1100)

Measured 2026-12-04. Same machine as `research/00`. ROCm 10.1 (HIP 7.16), RADV Mesa 26.2.7.
Host is Rust in both cases (`libloading` for HIP, `ash` for Vulkan). Kernels: `kernels/spike.hip`, `kernels/*.comp`.
Run: `cargo run --release -- {hip|vk} {a|a5|b1|b|d|coop}`.

Conditions: VRAM empty except desktop (~1.6 GB); `power_dpm_force_performance_level = auto` for the main
tables (see 1.6 for `high`); 1 s warm-up per test (not 10 s), 7 samples, min / median / max.
One process per test group, not one per sample. GPU time = HIP events / Vulkan timestamps.

## Day 1 — launch path

| # | Test | HIP | Vulkan |
|---|---|---|---|
| A1 | empty kernel, GPU time per launch | **2.44 µs** | **0.19 µs** (1,000 dispatches in one command buffer) |
| A1 | host cost per launch | 0.64 µs enqueue (`hipModuleLaunchKernel`) | 0.05 µs to record; 0 per replay of a pre-recorded buffer |
| A2 | launch + wait round trip (median / p99) | 15.6 / 18.9 µs | 30.4 / 39.9 µs (submit + fence spin) |
| A3 | hipGraph replay of 1,000 empty kernels | 2.44 µs/launch: **no gain** over the stream | n/a (pre-recorded buffer is A1) |
| A4 | dependent chain (kernel n reads what n−1 wrote) | 2.72 µs (stream), 2.73 µs (graph) | 0.66 µs with a compute barrier (buffer / compute / ALL_COMMANDS barriers all the same); 0.13 µs with no barrier |
| A4 | empty kernel, pipeline switched every dispatch | — | 2.17 µs no barrier, 2.42 µs with barrier (empty kernels only: hidden behind real work, see B4 alt) |
| A5 | 4 KiB copy round trip H2D / D2H, pinned | 17.0 / 16.6 µs | 33.4 / 26.4 µs (copy command + fence); ReBAR mapped CPU write 0.05 µs |
| A5 | 1 MiB copy round trip H2D / D2H | 42.9 / 42.3 µs | 134.5 / 139.5 µs (copy command); ReBAR CPU write 46 µs |

HIP runtime env knobs tried with no effect on A1/A4: `HIP_FORCE_DEV_KERNARG=1`, `ROC_SKIP_KERNEL_ARG_COPY=1`,
`DEBUG_CLR_KERNARG_HDP_FLUSH_WA=0`. The 2.4 µs is a fixed per-dispatch cost of the ROCm runtime path
(hipfire's answer to it is PM4 replay, `TODO.md` Phase 10).

## Day 1 — bandwidth and 4-bit mat-vec (2.70 GB of weights, K = 2048, 2.34 M rows)

Weight format: 4-bit nibble plane (1,024 B/row) + f16 scale per 32 weights (128 B/row). Medians, GB/s; 960 = spec.

| # | Test | HIP | Vulkan |
|---|---|---|---|
| B1 | stream-and-sum roof (best grid) | **912** (95 %) | **912** (95 %) |
| B2 | one long mat-vec, f32 activations (best threads-per-row) | 842 (t16) | 891 (wave32 t32) |
| B3 | one long mat-vec, int8 activations + `sudot4` / `dotPacked4x8` | 879 (t32) | 876 (wave64 t32) |
| B4 | 800 launches × 3.4 MB, f32, **same kernel**, ordered (HIP stream / VK compute barrier) | 421 | 603 (w64 t32) |
| B4 | 800 launches × 3.4 MB, int8, same kernel, ordered | 486 | 701 (w64 t64) |
| B4 | **800 launches, kernel alternates every launch, ordered** (decode-like) f32 | **374** | **450** (+20 %) |
| B4 | **same, int8** | **462** | **673** (+46 %) |
| B4 | 800 launches, no barrier (Vulkan only; HIP streams always order) | — | 840 |
| B4 | 800 launches via hipGraph | 416–486 (≈ stream) | — |

- Per-launch cost in the decode regime: (5.84 ms − 4.01 ms) / 800 ≈ **2.3 µs more per kernel on HIP** (int8 alternating).
- Long kernels (B2/B3) are equal: both reach ~92 % of the roof. The difference is purely the launch path.
- int8 activations with dot4 are faster than f32 dequant-FMA in the short-kernel regime on both backends.
- The t64 HIP variants were wrong (shuffle reduction across two wave32 waves); excluded.

## Day 2 — matrix cores (prefill)

| # | Test | HIP | Vulkan |
|---|---|---|---|
| D1 | rocBLAS `gemm_ex` 8192×512×2048 f16 in, f32 compute | 30.2 TFLOPS (f16 out), 11.9 TFLOPS (f32 out) | — |
| D2/D3 | WMMA f16→f32 issue rate, register only | **126 TFLOPS** | **114 TFLOPS** (coopmat, −10 %) |
| D4 | WMMA iu8, register only | 130 TOPS | int8 coopmat offered, not measured |
| D4 | **WMMA iu4, register only** | **265 TOPS (2.1 × f16)** | **not available** (RADV offers no 4-bit coopmat type) |
| D2/D3 | GEMM 512×8192×2048 f16, identical naive structure (no LDS, 64×64 block tile) | 13.0 TFLOPS | 8.6 TFLOPS (−34 %) |

Cooperative-matrix types RADV offers (1.5): 16×16×16 only, subgroup scope; A/B ∈ {u8, s8} with C u32/s32
(sat and non-sat), and f16×f16 → f16 or f32. No bf16, no fp8, no int4.

Caveat on iu4: both WMMA operands are 4-bit, so it needs 4-bit activations (lossy, KL gate; hipfire measured
about +0.02 KLD for A4 activations). iu8 runs at the f16 rate.

## Day 2 — MoE block (C1/C2) and grid barriers (C3)

One MoE FFN block for one decode token, real shapes: router 256×2048 → top-8 + softmax → gate/up for 8 experts
(1024×2048 each) → SiLU·mul → down (2048×512) × 8 → weighted sum + residual → RMSNorm. 4-bit weights, f32
activations, 14.45 MB read per block. 40 blocks chained in one stream / one command buffer, cycling through 8
distinct weight sets (3.6 GB, so the 96 MB Infinity Cache cannot hold the working set). Every variant matches a
CPU reference of one layer (same 8 experts, max abs error 1.4e-6). Fused version: 3 launches, using
"last workgroup finishes" (atomic counter) for top-k and RMSNorm instead of extra launches. Vulkan uses
buffer device addresses (raw pointers, like HIP).

| # | Test (median of 3 fresh processes × 7 samples) | HIP | Vulkan |
|---|---|---|---|
| C1 | unfused, 7 launches / block | 45.2–47.0 µs | 44.7–45.5 µs |
| C2 | fused, 3 launches / block | **36.2–37.3 µs** (≈ 390 GB/s) | **43.2–43.8 µs** (min 37.1; noisy) |
| C3 | grid-wide barrier, 96 / 192 workgroups, atomic counter | 0.41 / 0.61 µs | 0.50 / 0.37 µs |
| C3 | `hipLaunchCooperativeKernel` + `grid.sync()` | 0.47 / 0.62 µs (works on gfx1100) | n/a (no official grid sync) |

Findings:
- In real decode shapes the kernels are latency-bound (small grids, 1-workgroup top-k / norm). Vulkan's
  launch advantage from A1/B4 mostly disappears (C1 is a tie) and HIP's fused kernels are ~18 % faster (C2).
  Possible cause on the Vulkan side: the coherent / acquire-release code ACO emits for the last-workgroup pattern.
  Not investigated yet.
- Both backends reach only ~390 GB/s on a MoE block: 14.45 MB at 900 GB/s would take 16 µs. That kernel-design gap
  (more rows in flight, split-K for down, fewer tiny phases) matters more than the backend choice.
- A grid barrier costs 0.4–0.6 µs on both, which is 4–6× cheaper than a HIP launch. A persistent or "layer
  megakernel" design would make HIP's launch cost irrelevant.

## 1.6 — repeat at `power_dpm_force_performance_level = high` (this changes the outcome)

Same binaries, fresh processes, 3 runs for C. Medians.

| Test | HIP auto → high | Vulkan auto → high |
|---|---|---|
| A1 empty launch, GPU | 2.44 → 2.61 µs | 0.19 → **0.11 µs** |
| A4 chain + barrier | 2.72 → 2.93 µs | 0.66 → 0.69 µs |
| A4 chain + barrier + pipeline switch | — | 2.48 → **0.69 µs** (the switch cost was a clock artefact) |
| B4 alternating kernels, int8 | 462 → 443 GB/s | 673 → 645 GB/s |
| B4 alternating kernels, f32 | 374 → 352 GB/s | 450 → 435 GB/s |
| **C1 MoE block, unfused** | 46 → 48.4 µs | 45 → **25.8 µs** |
| **C2 MoE block, fused** | 36.5 → 38.2 µs (380 GB/s) | 43.3 → **25.1 µs** (576 GB/s) |
| D2/D3 WMMA f16 peak | 126 → 114 TFLOPS | 114 → 100 TFLOPS |
| D4 WMMA iu4 peak | 265 → 233 TOPS | n/a |
| naive GEMM 512×8192×2048 | 13.0 → 17.9 TFLOPS | 8.6 → 15.7 TFLOPS (−12 %) |

- Under `auto` the power management drops clocks between Vulkan's short dispatches. Pinned clocks make
  Vulkan's small-kernel decode path **52 % faster than HIP on the fused MoE block** and 46 % faster on B4.
  HIP gains nothing from pinned clocks: its limit is the ~2.6 µs per-dispatch runtime path.
- The `auto` C2 result (HIP ahead) was therefore a power-management artefact on the Vulkan side.
- Consequence for the engine: it must run with pinned clocks (`high`, or a tuned `pp_power_profile_mode`)
  while serving. That needs a privileged helper (udev rule / systemd unit). **The llama.cpp baseline
  (136–147 tok/s) was measured at `auto` and must be re-measured at `high` for a fair comparison.**

## Decision-rule outcome (§8.4)

At `high`: Vulkan wins B4 (+46 %) and C2 (+52 %) by more than 10 %; D3 is within ~12 % of D2 (peak and naive
GEMM) → rule says **switch the primary to Vulkan**. Counterpoint: iu4 WMMA (2× f16 rate) exists only on HIP, but
it needs 4-bit activations (lossy, KL gate); prefill targets are reachable with f16/int8 coopmat.

## Not done yet

- C4 (persistent kernel polling a host mailbox; desktop responsiveness).
- Compare `high` with `pp_power_profile_mode` COMPUTE (lower idle power?).
- A tuned (LDS-tiled) GEMM on both sides; the naive GEMM measures compiler output, not reachable prefill speed.
