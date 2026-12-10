# DFlash2 on the RX 7900 XTX

On 2026-12-07 the existing MTP decoder was faster on all four workloads tested. The experiment used the Qwen4-35B-A3B UD-IQ4_XS target, Q8_0 target KV, a 65,536-token context, auto clocks and one request at a time. The base engine revision was `8f90611`.

| Uncached prompt | MTP tok/s | DFlash2, 3 proposals tok/s | DFlash2, 7 proposals tok/s |
|---|---:|---:|---:|
| Reasoning, 407 tokens | 261.5 | 193.5 | 206.7 |
| Copy, 1,307 tokens | 258.8 | 199.6 | 183.0 |
| Long, 19,505 tokens | 267.9 | 161.8 | 161.8 |
| Long, 65,291 tokens | 245.6 | 173.2 | 157.8 |

These are median committed decode rates over five seeds at temperature 1, top-p 0.95 and top-k 20. The output cap was 512 for the first three workloads and 192 for the last. Workspace tests overlapped part of the shorter-prompt run. The populated 64K run ran separately. Neither run covered the planned held-out coding suite. [Three-prompt results](results/dflash2-native-64k-04/summary.json) · [Populated 64K results](results/dflash2-native-64k-populated-01/summary.json)

## What cost time

Across 960 output tokens on the populated 64K prompt, MTP averaged 2.40 committed tokens per round in 9.62 ms. Three-proposal DFlash2 averaged 2.36 in 13.76 ms. Drafting took 2.35 ms versus 0.86 ms for MTP, and target verification took 11.20 ms versus 8.74 ms. Seven-proposal DFlash2 averaged 2.31 in 14.54 ms. The four-position verifier could check three proposals plus the anchor per pass. Only 50 of 416 rounds reused a tail from an earlier seven-proposal block. [Round traces and per-seed timings](results/dflash2-native-64k-populated-01/)

## If we revisit this

1. Reuse the RadixArk BF16 sidecar from revision `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`. The SHA-256 of `model.safetensors` is `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`.
2. Compare mixed target features, draft logits and selected proposals to a reference on identical inputs. Both widths matched the target's first 64 greedy output IDs on all four prompts. That checks emitted tokens. The verifier can preserve those tokens even when the drafter proposes poorly.
3. Measure a native eight-position verification pass against the four-position version on identical blocks. Include the cost of rejected proposals. At the observed 14.54 ms per round, matching 245.6 tok/s would require about 3.57 committed tokens per round. Remeasure that threshold if the wider pass changes the cost.
4. Repeat on representative coding prompts. RadixArk reported 3.91 output tokens per verification on SPEED-Bench coding with eight-position verification, an NVFP4 target, GB300 and concurrency 64. Acceptance depends on the workload and implementation. [RadixArk evaluation](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2#evaluation-results)

## Second look, 2026-12-10: acceptance measured before building anything

The drafter was reopened for Unsloth's GGUF files (`MTP/dflash-Qwen4-35B-A3B-{Q4_K_M,Q8_0}.gguf`, conversions of the same RadixArk revision). This time nothing was built on the GPU first. A CPU reference of the drafter was checked against llama.cpp tensor by tensor (`cargo test -p reference --release --test dflash`), the engine recorded the drafter's input features while generating the benchmark texts (`examples/dflash_taps`, 131072, Q8_0 K/V, temperature 1, seeds 1–2), and the CPU drafter was replayed at every generated position (`examples/dflash_replay`). MTP is still ahead, and the reason is acceptance, not kernel speed.

| Workload | Positions | Leading proposals confirmed, of 7 | At least 1 | At least 3 | MTP today, tok/s |
|---|---:|---:|---:|---:|---:|
| copy | 1,010 | 1.99 | 0.70 | 0.32 | 297 |
| reason | 1,010 | 1.73 | 0.71 | 0.26 | 301 |
| long (19.5K) | 1,010 | 1.24 | 0.62 | 0.16 | 298 |
| long80k | 1,010 | 1.28 | 0.59 | 0.18 | — |
| long128k | 1,010 | 1.15 | 0.58 | 0.14 | — |
| qwen-toolcall | 430 | 0.84 (0.59 inside tool calls) | 0.45 | 0.09 | 371 |
| qwen-patch | 278 | 1.07 (0.35 inside tool calls) | 0.47 | 0.15 | 320 |

These are the Q4_K_M file's numbers; Q8_0 confirms 0–0.1 more. llama.cpp's own drafter on its own CPU features of the same text confirms 1.80 (`reason`, seed 1) and 1.30 (`copy`, seed 2) against 1.80 and 1.35 here, so the numbers do not come from this engine's features or from the reference. [Replay, logs and projection](results/DF3-20261210/)

Projected with today's measured round costs (verify window 5.5 / 6.4 / 7.0 / 8.6 ms for 1–4 columns, 2.0 ms per column past 4 from C5, MTP draft 0.77 ms):

| Policy | DFlash2 draft | copy | reason | long | qwen-toolcall | qwen-patch |
|---|---:|---:|---:|---:|---:|---:|
| MTP as served | — | 297 | 301 | 298 | 371 | 320 |
| DFlash2 every round, best probability floor | 1.2 ms | 250 | 255 | 221 | 181 | 179 |
| Draft with DFlash2, then choose it or MTP from the selector's probabilities | 2.35 ms | 270 | 265 | 248 | 306 | 265 |
| | 1.2 ms | 301 | 299 | 280 | 340 | 294 |
| | 0.8 ms | 314 | 312 | 293 | 354 | 307 |
| | 0.4 ms | 328 | 326 | 306 | 369 | 321 |
| Hindsight choice per round (upper bound) | 1.2 ms | 346 | 347 | 329 | 388 | 344 |

No region (thinking, answer, tool call) of any workload goes to DFlash2 under a region gate. The draft measured on 2026-12-07 took 2.35 ms; a draft would have to cost 0.8 ms or less (MTP's two drafts cost 0.77 ms) for a gain of 4–6 % on `copy` and `reason`, with losses of 2–5 % on the long prompt and both tool-call workloads. A window column at 1.0 ms instead of 2.0 changes these figures by 0–2 %. The selector's probability is usable but optimistic: proposals it rates 0.80–0.90 are confirmed 69 % of the time, 0.95–0.99 at 90 %.

The engines that report 300+ tok/s with DFlash2 start from 114–240 tok/s without it; this engine's MTP path is already at 297–371. DFlash2 was not built on the GPU, and TODO section DF ends at DF3.

What could reopen it: drafter weights that confirm about twice as many proposals on this target (a fine-tune on the quantised target's features, or the two-anchor DMTP weights if they are published for Qwen4), or a serving default of temperature 0, which was not measured here.
