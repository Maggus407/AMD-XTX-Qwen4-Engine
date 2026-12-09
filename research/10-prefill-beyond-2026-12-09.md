# 10 — Beyond chunk size: ternary, compilers and the other big bets (2026-12-09)

Follow-up to `research/09-prefill-2026-12-09.md`. The question was "what else could we try — ternary? a
compiler?". This note answers it with the records already in this repo plus external evidence found on
2026-12-09. Nothing was run on the card and no engine code was changed.

Short version: **ternary is a model change, not an engine change, and it would help decode far more than
prefill; the compiler/toolchain is a 3–5 % lever, not a 2× one; the 2× levers are the number format and the
chunk size.** The genuinely new bets are (a) software-pipelining the expert kernel, (b) persisting prompt
state across process restarts, and (c) the attention restructure already in note 09.

---

## 1. First, the external receipts for the ceiling

The claim in note 09 was that the dense GEMM's products run at the roof of this kernel form. Three outside
sources from 2026 say the same thing from different directions.

**AMD's own FP16 GEMM walkthrough** ([ROCm blog, 2026-10-16](https://rocm.blogs.amd.com/software-tools-optimization/rdna-fp16-gemm/README.html))
builds a WMMA GEMM on gfx1100 (Radeon PRO W7800, the same Navi31 die) and climbs from 148 ms to hipBLASLt's
19.34 ms at M = N = K = 8192, eight steps of standard tuning:

| step (8192³, gfx1100) | ms | TFLOPS |
| --- | ---: | ---: |
| naive, one wave per block | 148.26 | 7.4 |
| + 256×256 tile, 128-bit copies, double buffer, staged commit | 36.89 | 29.8 |
| + LDS padding / XOR swizzle | 36.7 | 30.0 |
| hipBLASLt (their target) | 19.34 | 56.9 |
| card's FP16 peak (their figure, W7800 clock) | — | 90.4 |

Two numbers matter. Their hipBLASLt reaches **63 % of peak**, and their hand-written kernel ends "a few
percent faster or slower than hipBLASLt". The card's peak at a 7900 XTX clock (2.5 GHz, 96 CU, 128
packed-fp16 lanes) is 122.9 TFLOPS.

**A hand-tuned Mojo GEMM on exactly our card** ([modular forum, 2026-09](https://forum.modular.com/t/a-mojo-fp16-gemm-that-beats-hipblaslt-on-a-consumer-rdna3-card-rx-7900-xtx-with-the-receipts/3471))
beats hipBLASLt at every tested size: **74.8 / 93.6 / 99.3 TFLOP/s** at 1024³ / 1536³ / 3072³ (63.6 / 69.3 /
97.2 for hipBLASLt). Its recipe is the same list AMD gives: 128×128 tiles, two LDS buffers, one barrier per
K step, two-deep global prefetch, XOR-swizzled A, block-count dispatch, 188 VGPR, no spills.

**Our engine**: at the profile's date every dense product was three-product, so 1.798 G MAC/token × 3
× 1,024 tokens = **5.52 TMAC of mma work in 121.2 ms = 91 TFLOPS (45.6 TMAC/s)** (derived, note 09 §2.1; the
expert kernels are separate). That is inside the published band, next to the best hand-written kernel on this
card (99 TFLOPS) and above the best library number (93.6).

> Conclusion: **no compiler, no library, no Mojo/Triton/hipBLASLt port will buy more than ~5–8 % on the dense
> products**, and that only by adopting AMD's step-2 machinery (LDS staging, double buffer, staged commit,
> interleaved prefetch). The products are worth attacking only by computing fewer of them.

A second, useful detail from the same blog: on RDNA 3 a WMMA fragment is *twice* as wide as on RDNA 4 (each
lane holds all 16 K values, a 32-byte load) and the accumulator takes twice the registers for the same tile.
That is why gfx1100 sits at 8 resident waves where RDNA 4 gets 12–16 — the hardware itself limits the tiling
options, and it explains why our 4×4-accumulator form was the right choice.

### And where the other engines stand on this model and card

| engine, same model (UD-IQ4_XS), same card | prefill | decode | source |
| --- | ---: | ---: | --- |
| **this engine** (262144 route) | 2,619 / 2,654 / 2,460 / 1,926 (19.5K / 64K / 128K / 250K) | ~300 | `README.md` |
| Strata 0.1.74, Windows, 262144, int8 KV, spec 3 + MTP, tuned hipBLASLt table | **2,356 / 2,679 / 2,700** (4K / 16K / 32K) | 134 | [PR #8247](https://github.com/Niko1221/Strata/pull/8247) |
| Strata 0.2.27, Linux, production, 262144, prefill 4096, all experts in VRAM, 5 sessions | **2,016 / 2,324** (8K / 32K) | ~90 single, 227 total at 4 sessions | [issue #8656](https://github.com/Niko1221/Strata/issues/8656) |
| Carnelian (ROCm fork of Strata, single-FP16 products, 4K–32K chunks) | 6,016 / 6,379 / 6,299 (4K / 16K / 32K) | — | `TODO.md:2419-2434`, `research/04` |

Read: our prefill is at parity with the best tuned general engine on this hardware, and our decode is 2.2–3.3×
ahead of it. The 6,000 number is real but comes from a different number format and 4K–32K chunks (§2 and note
09). **We are not 2.3× behind because of bad kernels; we are 2.3× behind because of accuracy and chunk size.**

---

## 2. Ternary (1.58-bit): what it is, and why it is not a lever here

**What it needs.** BitNet b1.58 is a *training* result: weights are trained to three values (−1, 0, +1) with
per-group scales, and the published model (BitNet b1.58 2B-4T) is ternary by construction — 42.21 % of its
weights are zero ([HF discussion](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T/discussions/47)).
Post-training ternarization of a model trained at 4 bits is a different problem: the 2026 state of the art
(TWLA, ICML 2026, [arXiv:2606.13054](https://arxiv.org/abs/2606.13054)) needs Kronecker-rotated weights,
mixed-precision activations (W1.58A4) and inter-layer bit allocation to keep accuracy, and ParetoQ
([NeurIPS 2025](https://neurips.cc/virtual/2025/loc/san-diego/poster/118224)) frames the same thing as a
scaling law for extremely low-bit quantization. None of that is a lossless repack; it is a new model.

**What it would buy, if we had one.** Compute the two currencies separately:

| | today (IQ4_XS) | ternary, same MACs |
| --- | ---: | ---: |
| weights read per decoded token | 2.66 GB | ~1.0 GB |
| decode floor at 918 GB/s | 2.9 ms | ~1.1 ms |
| dense products per prefill token | 4.64 G MAC (3 products for the Q8_0/Q6_K/BF16/F32 part, 2 for the Q5_K GDN input) | ~1.80 G MAC (one product) |
| expert products per prefill token | 2.01 G MAC (2 products) | ~1.01 G MAC |
| prefill product time per 1,024 tokens (46 TMAC/s) | 148 ms | ~62 ms |

So ternary is **a decode play first** (300 → maybe 500–700 tok/s, bandwidth-bound) and worth roughly +35–40 %
on prefill (products 148 → 62 ms of a ~360 ms chunk, plus a cheaper weight stream) — *not* the 2.3× that
separates us from 6,000. The reason is simple: **prefill is compute-bound on MAC count, and ternary does not
remove MACs; it removes bytes and residual products.**

**And the hardware does not reward 1–2 bits on RDNA 3.** There is no 2-bit or 4-bit matrix instruction in
RDNA 3's ISA and none in RADV (section P, `TODO.md:1627`). Ternary kernels on CPUs use popcount; on NVIDIA
they use int4/int8 tensor paths. Here the best available substitute is the int8 dot (`v_dot4_i32_iu8`), and
K9 measured it on this card: a row body of 37 instead of 98 instructions, but only **−1.5 … −2 % at 16–32
slots and −7 % at 8 slots**, because "the kernel waits for its loads, not for its arithmetic"
(`TODO.md:1581-1609`). An independent GEMM measurement on gfx1100 puts INT8 at 75.3 TOP/s against BF16 at
84.8 TFLOP/s ([research/04](04-external-references.md)): int8 is *slower* per op here, not 2× faster.

**Verdict.** Ternary requires a model file we do not have and may not fetch, changes an engine into a
different engine (pack, kernels, gates), and on this card would help decode, not prefill. The *compliant*
version of the same idea — one product instead of three/two — is single-FP16, which we already measured:
5.5×10⁻¹ worst KL, a 1.61-logit flip, fails the gate (`TODO-history.md:349-380`). Ternary would be the same
trade with less precision. **Do not spend time on it** unless the model itself becomes ternary (a different
project, and a different model).

---

## 3. Compiler: what is left after the receipts

Already spent, with numbers:

| item | what it gave | where |
| --- | --- | --- |
| Mesa NIR pass for IQ4 decode (direct FP16 byte lookup, XOR-encoded two-table perm) | −2.96 % on the IQ4 gate/up kernel, **−0.28 % whole prefill**; bit-exact | `research/08`, `bench/results/iq4-permute-20261208` |
| ACO dual-issue / ILP schedulers | +1.2 % / +2.8 % of a 3-column window when disabled; both are on | P2, `TODO.md:1676` |
| RADV vs HIP for this workload | HIP launch 2.4–2.6 µs against 0.11–0.19 on Vulkan | section P |
| Mesa main vs 26.3.1 | 0.7–0.9 % *slower*; stayed | `TODO.md:2465` |
| ACO code dumps / instruction classes | built (`tools/shaderstats.sh`, `tools/asm-blocks.py`), per-loop counts | P1 |

What is left is not a compiler *project*, it is one **kernel rewrite in the shape AMD's blog describes**:

- the expert kernels decode a half super-block into LDS, `barrier()`, multiply, `barrier()`, repeat — one
  buffer, two barriers per half-superblock (`kernels/inc/gemm_exps.glsl`). AMD's step 2–7 recipe is exactly
  the fix: two LDS buffers, stage the next block in *registers* and commit to LDS after the multiply, issue
  the next global loads between WMMA instructions, swizzle the LDS layout, and (on gfx11) keep K last so
  fragments are one 32-byte load. On a kernel whose fixed cost is ~71 ms per chunk and whose products are at
  peak, this is the only remaining place where a 10–20 % win is physically possible.
- the dense GEMM loads operands straight from global tiled buffers and never stages through LDS. It is already
  at 91 TFLOPS, so the same machinery is worth at most +5 %.

One measurement is missing before either rewrite: **a stall-reason profile of the prefill expert kernel**
(RGP/SQTT). P3 was never captured because P2 left no remainder in the *window*; prefill is a different kernel
mix and has never been captured at all. Without it we cannot tell whether the 71 ms is waiting on global
weights (`vmcnt`), LDS, barriers, or issue slots — and that decides whether double-buffering is worth 15 ms or
50 ms. The Mojo author's `wavewait` tool reports exactly this for their kernels (60.5 % of megakernel cycles
stalled on `vmcnt`); RADV's `MESA_VK_TRACE=rgp` gives the same counters.

---

## 4. The bets that are not kernels at all

### 4.1 Persist prompt state (highest user-visible value)

Two independent receipts:

- Mojo-baro: a live KV cache moves between processes over HIP IPC at 40 MiB/0.42 ms, and "the recurrent SSM
  and conv state forks into a sealed memfd in 5.05 ms and resumes in 3.95 ms, **against 266.92 ms for a cold
  prefill**. State files are compressed 1.97× and load 1.92× faster" ([forum](https://forum.modular.com/t/a-mojo-fp16-gemm-that-beats-hipblaslt-on-a-consumer-rdna3-card-rx-7900-xtx-with-the-receipts/3471)).
- Strata production: "restart of the service — back and verified in ~45–56 s" with a 16 GiB conversation cache
  ([issue #8656](https://github.com/Niko1221/Strata/issues/8656)).

Ours: checkpoints and parked sequences live in host RAM and die with the process; the tiered K/V cache keeps
old cells in host memory (`TODO.md` T2–T5). A cold 250K-token prefill is **130 s**. At 12.7 KB per position
(Q8_0), 250K positions ≈ 3.2 GB → ~1.5 s read from NVMe at 2 GB/s, plus 4.4 s of weight load on a cold page
cache (L13). That turns "reopen the project" from two minutes into ~6 s, and it needs no kernel work.

This is the same family as the existing park/unpark and `ckpt` machinery: the missing piece is a file format
plus a validity token (model hash, context, KV format, template hash) and a restore path that is already
tested (`slots`, `two_turns`). Effort M, quality risk low (bit-identical or refused), and it is the one change
on this list that a *user* feels on every session.

### 4.2 Conversation-cache hit rate

Strata's agent session reports **71.3 %** prompt-cache hit over follow-up turns (PR #8247). Ours has the span
cache (`2522c7d`), checkpoints every 2,048 tokens and park/unpark; G2's 124 requests are on record but the hit
rate was not reported as a number. Measure it first (W1's collector already exists): if Qwen Code's real
traffic hits 70 %+, persistence and cache work matters far more than the last 10 % of prefill.

### 4.3 Multi-session batching (only if the community asks)

Strata: 5 sessions, 227 t/s total (~55/session) against ~90 for one session. Our server is one request at a
time by design. This is a different product direction (aggregate throughput for a shared box), not a prefill
optimisation, and it would reshape the engine (batched attention, batched GDN, grouped expert GEMM). Not now.

---

## 5. Kernel-structure bets that remain, ranked

Numbers are against the 1,024-token chunk model in note 09 (≈360 ms per 1,024 tokens; 2,619 tok/s endpoint).

| # | bet | target | expected | effort | risk |
| --- | --- | --- | ---: | --- | --- |
| 1 | Software-pipeline the expert kernels (2 LDS buffers, staged commit, interleaved prefetch) | the 71 ms of fixed decode | −20…−50 ms (+6…+14 %) | M | medium: LDS budget is at the 32 KB cliff |
| 2 | Attention: block-major over the round's union (note 09 L3) | 64 ms at shallow depth, more at depth | −40 ms (+12 %) | M–L | medium: new reduction |
| 3 | Chunk-parallel GDN scan (`pf_gdn_delta` 25 ms, instruction-bound) | 25 ms | −15 ms (+4 %) | L | the state sum order changes; gate on `prefill_vs_steps` |
| 4 | Dense GEMM software pipeline (AMD step 2–7) | 103 ms at 91 TFLOPS | −5…−10 ms (+2…+3 %) | M | low; the operands are already tiled |
| 5 | Fuse `pack16` into its producers | 12 ms + 122 dispatches | −12 ms (+3 %) | M | low |
| 6 | Q8_0/Q6_K dense on two products (note 09 L4) | 18 ms | −18 ms (+5 %) | M | low, same trick as X1 |
| 7 | Skip the MTP pass for all but the last positions | ~9 ms | −6 ms (+2 %) | M | medium: checkpoint/restore correctness |

---

## 6. Do not try (now with external confirmation)

| idea | why not |
| --- | --- |
| Ternary / 1.58-bit re-quant of the existing GGUF | needs a ternary-trained model; out of scope; helps decode, not prefill (§2) |
| FP8 | no FP8 hardware on RDNA 3 (`research/04`); AMD's own follow-up blog is RDNA 4 only |
| 2:4 structured sparsity | no hardware path on RDNA 3 |
| INT4 / INT8 matrix ops | no 4-bit coopmat on RADV; int8 dot measured slower per op (K9, `research/04`) |
| hipBLASLt / rocBLAS for the dense products | same ceiling (56.9 TFLOPS on W7800, 93.6 best hand-written) plus Vulkan↔HIP interop; Strata's table exists and their prefill is *lower* than ours |
| IREE / Mirage / MAX / Triton | do not know the GGUF block formats or the bit-identity rules; ceiling already reached |
| Own driver / KFD / tinygrad AM | P: HIP launch is slower than Vulkan here; AM needs the card unbound |
| Megakernel / persistent kernel for prefill | P: ≤0.1–0.27 ms per window even with the forbidden grid barrier |
| fp16-accumulate WMMA for a 2× mma rate | on RDNA 3 the WMMA rate *is* the packed-fp16 rate (AMD's 90.4 TFLOPS figure is that rate); there is no separate faster accumulate path, and fp16 accumulation over K = 2048 would fail the gate anyway |
| Huge chunks on the split-heap allocator | compute-ring timeout, removed (X1) |

---

## 7. What I would do, in order

1. **Run the two zero-code measurements** from note 09 (fresh 1,024 profile, 2,048 profile). Chunk size is
   still the best size-per-effort in the whole list.
2. **Capture one RGP/SQTT profile of a prefill chunk** (expert kernels in particular) and read the stall
   reasons. This is the only missing measurement that can turn bet #1 from a guess into a plan, and it is one
   command (`MESA_VK_TRACE=rgp`) plus `rgp` on the dump. It was never done for prefill.
3. **Measure the real hit rate** of Qwen Code traffic (W1 collector) before building anything bigger: if the
   session's prompts are 70 % cached, state persistence is worth more than any kernel left on the list.
4. Only then pick between bet #1 (pipeline the experts) and 4.1 (persist state), by which one the numbers
   support. Bets #2–#7 are already ordered.

---

## 8. Sources

- AMD, *FP16 GEMM Optimization on RDNA 3 and RDNA 4*, ROCm blogs, 2026-10-16 —
  <https://rocm.blogs.amd.com/software-tools-optimization/rdna-fp16-gemm/README.html>
- *A Mojo fp16 GEMM that beats hipBLASLt on a consumer RDNA3 card (RX 7900 XTX)*, Modular forum, 2026-09 –
  2026-11 — <https://forum.modular.com/t/a-mojo-fp16-gemm-that-beats-hipblaslt-on-a-consumer-rdna3-card-rx-7900-xtx-with-the-receipts/3471>
- Strata PR #8247, *[Benchmark] RX 7900 XTX (gfx1100) / Qwen4-35B-A3B UD-IQ4_XS / Community* —
  <https://github.com/Niko1221/Strata/pull/8247>
- Strata issue #8656, *Qwen4-35B-A3B in production on ONE RX 7900 XTX …* —
  <https://github.com/Niko1221/Strata/issues/8656>
- Strata commit d74e110, *hip: hipBLASLt tuning table for gfx1100 (RX 7900 XTX)* —
  <https://github.com/Niko1221/Strata/commit/d74e110f0e624751460318f58bff643d9f738396>
- Zhao et al., *TWLA: Achieving Ternary Weights and Low-Bit Activations for LLMs via PTQ*, ICML 2026 —
  <https://arxiv.org/abs/2606.13054>
- *ParetoQ: Improving Scaling Laws in Extremely Low-bit LLM Quantization*, NeurIPS 2025 —
  <https://neurips.cc/virtual/2025/loc/san-diego/poster/118224>
- Microsoft, *BitNet b1.58 2B-4T* — <https://huggingface.co/microsoft/bitnet-b1.58-2B-4T/discussions/47>
- Repo records: `research/04`, `research/08`, `TODO.md` sections K9, P1–P4, X1; `TODO-history.md:349-451`.

---

## 9. Addendum, 2026-12-09 evening: audit against the plan, one idea killed, one new lever

Asked to check how much of the list above is already tried. This section is that audit, plus a
measurement made from the repository's own dumps (host only, no GPU, no code changed).

> **Checked the same night against the tree: this section describes the plan as of 12:12 (commit
> 55f2585), before section F was worked. Read it with these corrections** (boxes in
> `todo/2026-12-09-prefill.md`):
>
> - 2,048-token chunks are gated and served (F3, F4), on single f16, which is the served format since
>   F7 by the user's decision — not "failed". The endpoint is at 3,830–4,086 prompt tok/s on `long`,
>   not 2,619; the gap to Carnelian's 6,016 is ≈ 1.5×, not 2.3×.
> - §9.3 is void. F18 put one role at a time on one f16 product (`PF_SINGLE`): every role alone moves
>   the logits as far as all together, there are no "safe roles", and F19 (mixed format) is void by
>   that. In the served format `Correction::specialization(false)` is 0 and the expert kernels are
>   built with 0: `PF_DENSE_CORRECTION` and `PF_EXPERT_CORRECTION` select nothing there.
>   **`PF_DENSE_CORRECTION=weight` run all the same, 2026-12-09 22:15 (desktop, 238 s, 0 kernel amdgpu
>   lines; `bench/results/R10-20261209/`), split prefill, `both` beside it on the same build:**
>   `prefill_vs_steps` misses — KL mean 1.45e-2, worst 0.757, top-1 125/128 (`both` 1.80e-3 / 0.155 /
>   126), at 3,200 tokens 1.10e-2 / 0.331, 249/256 (`both` 6.69e-3 / 0.191, 248/256); `prefill_mtp`
>   136/144 (`both` 141/144). q91b, 4,000 positions: 6.18e-3 from `both` (84 flips, 1 above 1 logit),
>   against llama.cpp Vulkan 1.43e-2, 132 flips, 4 above 1 logit (`both` 1.41e-2, 130, 7). So the
>   activation-lo term of the dense matrices alone costs the distance of single f16 (F7: 1.35e-2 on
>   `prefill_vs_steps`, 6.6e-3 from split): F18's finding once more, and no reason to build §9.3.
> - The "71 ms of expert decode" are not a per-chunk cost (F2: the two expert kernels cost 121 ms per
>   1,024 tokens at 1,024-token chunks and 126 at 2,048; F24 step 1: 13–22 % fixed).
> - §9.2's conclusion stands, its table is replaced below by F9's (`union.py`, reproducible), and
>   F9's card run gives the reason: the reads are ≤ 11 % of `attn_sparse`.
> - State persistence has no measured demand (F23: 0 of 8 sessions continued after a process end in
>   four days); F26 stays unbuilt.
> - Still open and untried: F8 (4,096-token chunks), F21 (GDN scan), F25 (expert pipeline, after
>   F24's capture). F10 is moot under single f16.

### 9.1 What is actually untried (checked, not assumed)

| idea | status in the repo | verdict |
| --- | --- | --- |
| 2,048-token chunks (`PF_MAX_TOK`) | code exists, scratch computed (383.0 MiB, B9's table), **never gate-tested end to end**: X1 ran out of VRAM and the one attempt used a since-removed allocator (X1's record) | untried, zero code |
| 4,096-token chunks | `PF_MAX` = 2048; scoped in X1 as "later, not a priority" | untried |
| Q8_0 / Q6_K / BF16 dense on two products | X1: "**Not done:** Q8_0 dense products (`ssm_out` …)" | untried, ~18 ms |
| per-matrix correction budget | switches exist but are **global** (§9.3 below) | untried, ~10 lines |
| expert kernel software pipeline (2 LDS buffers, staged commit) | only the 16-byte LDS *store* variant was tried (`TODO-history.md:451`), which is a different change | untried; needs a stall profile |
| GDN chunk-parallel scan | X1: "Consider chunk-parallel GDN after the GEMM work" | untried, ~15 ms |
| state persistence / warm prefix library | named in `research/06:139` as "further out", never built; park/unpark is RAM-only and dies with the process | untried |
| attention "block-major over the round's union" | Q4 measured the *window* case and rejected it (the loads are not the cost there); never measured for prefill | **killed below** |
| ternary, fp8, int4/int8 matrix, hipBLASLt, IREE/Mirage, own driver, megakernel, fp16 accumulate | all measured or closed in K9 / P / `research/04` / `research/08` / X1 | do not reopen |

### 9.2 The attention union idea is dead — measured, not argued

The proposal was: make the 64 queries of a prefill round share each K/V block read. The repository has
the selection dumps to check it without a GPU (`bench/results/T0-20261208/sel-*.bin`, 384 teacher-forced
steps, 10 layers). A union of 64 consecutive queries' selections:

| depth | mean union (blocks) | compute vs today | traffic vs today | union / block space |
| --- | ---: | ---: | ---: | ---: |
| 32K | 3,885 | ×7.6 | ÷8.4 | 48.6 % |
| 64K | 4,037 | ×7.9 | ÷8.1 | 25.2 % |
| 126K | 4,894 | ×9.6 | ÷6.7 | 15.5 % |

(Numbers of `bench/results/F9-20261209/union.py`, rounds of 64 aligned at step 0, mean over rounds and
layers; the first version of this table had 3,881 / 3,718 / 5,065 from a script that was not kept.)

Dense-over-union trades 7–8× less traffic for 8–10× more arithmetic. Even at WMMA rate the masked
version is a wash at 20K and a loss at 126K, and `attn_sparse` is not proven traffic-bound in the first
place (it runs at ~69 % of the 918 GB/s roof if every byte were a DRAM read, but at 5K depth the whole
K/V set is 5 MB and lives in the 96 MB Infinity Cache). Drop it. The 36 ms stay unexplained until a
stall profile says what they are — which is the same missing measurement as the expert decode.

### 9.3 The one genuinely new lever: a correction budget per matrix

`gemm::Correction` has three modes — `both` (3 products), `weight` (weight-lo only = single-f16
activations), `activation` (activation-lo only) — and `gemm.correction` is a `Cell` read at *record*
time (`crates/engine/src/gemm.rs:326`). Two facts:

- The switches are **global per build**: `PF_DENSE_CORRECTION` applies to every three-product dense
  product and `PF_EXPERT_CORRECTION` only reaches the non-int2 kernels, i.e. in the default serving
  config it affects the MTP block's Q5_K experts and nothing else (`moe.rs:237,288` take `exp_int`
  first). So the trunk experts cannot be budgeted today, and the dense matrices cannot be budgeted
  individually.
- Because the mode is read per recorded product, **per-matrix budgets need ~10 lines**: set
  `pf.gemm.correction` by role before each `pf_mul`, and the three specialisations already exist.

Why it could pay: the three-product dense matrices are 1.043 G MAC/token (Q8_0, Q6_K, BF16, F32). Two
products instead of three saves 23 ms per 1,024-token chunk (6.4 %); one instead of three on the safe
roles saves up to 30 ms. The safe roles are the ones whose output is immediately normed, gated or
quantised anyway: attention K/V (quantised to Q8_0 in the cache right after), the mixer down/up (RMS
norm + SiLU follow), the shared expert gate/up (SwiGLU), while `ssm_out`, `attn_output`, the GDN input
and the router feed the residual and should keep both terms. The zero-code first step is
`PF_DENSE_CORRECTION=weight` with `q91b` and `prefill_vs_steps`, which nobody has run (the X1 sweep
gated the *activation-only* mode, which is the other direction).

This is the only untried route below three/two products that is not the already-failed single-f16.

### 9.4 What I would still bet on, in order

1. `PF_DENSE_CORRECTION=weight` gate run (zero code, ~1 h of card time incl. the gates). If it passes,
   the per-matrix table is the next 10 lines.
2. The 2,048 profile + gates (zero code) — the largest measured-and-untried item in the whole plan.
3. One RGP capture of a prefill chunk, to price the 36 ms of attention and the 71 ms of expert decode
   before either rewrite.
4. State persistence (§4.1 of the note) — the only change on any list that a user feels by an order of
   magnitude.

Nothing else in this note survived the audit as both new and large.
