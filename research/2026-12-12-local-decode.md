# RX 7900 XTX decode tuning • 2026-12-12

## Local comparison

Every result here uses the local RX 7900 XTX, Mesa RADV 26.3.1, the high clock
profile and polling waits. The model was Qwen4-35B-A3B UD-IQ4_XS with MTP and
untiered Q8 K/V at a context limit of 131,072. All changes are relative to the
original settings on this same machine. The [cloud sweep](2026-12-11-decode-attention.md)
provided one of the candidates.

## Sparse attention

All nine layouts passed the resource check and reproduced the original Q8 partial
buffers on 36 synthetic cases each. Each also reproduced every output logit and
residual in the width 1–4 test at a depth of 4,100. Two independent processes
then ran eight rounds each in alternating order. Times below are medians, with
paired differences within rounds. Negative changes save GPU time.

| Width | Original µs, runs 1 / 2 | Change s128x4 | Change s256x4 |
|---|---:|---:|---:|
| 1 | 5,529 / 5,529 | −147 / −148 | −211 / −195 |
| 2 | 6,520 / 6,518 | −167 / −181 | −238 / −289 |
| 3 | 7,055 / 7,056 | −172 / −154 | −202 / −188 |
| 4 | 8,359 / 8,334 | −131 / −75 | −145 / −117 |

The local tuner selected `s256x4`, which uses 256 threads and loads values from
four cells together. The three-column saving was 2.76%. The earlier cloud
finalist `s128x4` saved 2.31% locally. Both passed `mv_cols` and matched all
2,400 positions in `window_vs_steps` with 1,406 rejected columns each.

## Sparse server comparison

Each run started a fresh loopback server and warmed up on the same prompt.
The order was original, s128x4, s256x4, s256x4, s128x4, original. The two
controls are shared. Five seeds were repeated in reverse configuration order.
Each cold request generated 512 tokens. Rates are pooled medians across the
two passes. Every comparison uses the same server binary with one setting changed.

| Workload | Original tok/s | s128x4 tok/s | Change | s256x4 tok/s | Change |
|---|---:|---:|---:|---:|---:|
| Copy, 1,307 tokens | 299.08 | 305.79 | +2.24% | 308.70 | +3.21% |
| Long, 19,505 tokens | 299.86 | 306.06 | +2.07% | 307.91 | +2.68% |
| Reasoning, 407 tokens | 311.56 | 319.02 | +2.39% | 321.33 | +3.14% |

Each trial beat its control on 30 of 30 matched requests. Both test orders
favored s256x4 across all three prompts. The min / median / max decode rates
for the leading candidate were 300.06 / 308.70 / 317.83 on copy, 282.83 /
307.91 / 331.40 on long and 288.54 / 321.33 / 330.04 on reasoning.

| Workload | Prefill change s256x4 | Original first token ms | s256x4 first token ms |
|---|---:|---:|---:|
| Copy | −0.050% | 305.58 | 305.47 |
| Long | +0.064% | 4,093.82 | 4,090.98 |
| Reasoning | +0.233% | 122.06 | 121.47 |

The copy prefill change reversed direction (+0.016% then −0.048%).
All 90 requests matched on generated message hashes, lengths, finish reasons and
MTP behavior. Every server accepted 4,324 of 5,821 drafts (74.28%). The maximum
sampled total usage was 22,315 MiB VRAM and 397 MiB GTT in every run.

The seven-request cache replay and five-request chat replay matched across all
six launches. Exact repeats, restores and continuation after a disconnected
stream reused 1,306 tokens. Editing or extending the same short user message
still required a cold pass. Cached and uncached follow-ups agreed.

## Selection and routing

The expanded [tuner](../tools/tune/README.md) screened 457 shader specializations.
All four wave64 top-k variants reported 97 spilled scalar registers, so the tuner
excluded them before dispatch. All four wave32 layouts matched the CPU reference
in 180 cases each, including ties, partial score groups, the full 32,768-block
limit and untouched output words. Both routing variants matched every expert
index and weight bit on 256 rows. The CPU check verified expert order, tie breaks
and weights within 2e−6. Every measured layout matched all 2,565,120 logit and
residual words per process before timing.

| Candidate | One-column change µs | Three-column change µs | Three-column saving |
|---|---:|---:|---:|
| Top-k, wave32, load 4 | −17 / −18 | +9 / +8 | −0.11% |
| Top-k, wave32, load 8 (control) | −7 / −50 | +18 / +21 | −0.26% |
| Top-k, wave32, load 16 | +8 / +8 | −17 / −19 | +0.24% |
| Top-k, wave32, load 32 | +9 / +10 | +12 / +10 | −0.15% |
| Route r1, combine winners each round | +160 / +165 | +149 / +174 | −2.29% |
| Route r2, merge 64 candidates | +5 / +10 | −67 / +4 | +0.45% |

Top-k used 65,536 tokens of prefill, repeating the long input, and routing used
4,096. The rule requires a three-column saving of at least 0.5% and no one-column
loss in both independent processes. No candidate met that rule. These variants
were excluded from the server configuration. The production top-k and routing
shaders retained their original SPIR-V bytes.

## Focused prefill recheck and decision

For the additional copy test, four fresh servers ran in the order candidate,
original, original, candidate. Each received the same 20 cold prompts at
different seeds and generated 16 tokens per request. All 80 responses agreed
by seed on output hashes, draft counts and finish reasons.

| Metric | Original | s256x4 | First pair | Reverse pair | Pooled change |
|---|---:|---:|---:|---:|---:|
| Prompt tokens/s | 4,387.893 | 4,385.995 | +0.022% | −0.079% | −0.043% |
| First token ms | 305.250 | 305.113 | −0.104% | −0.008% | −0.045% |

**Keep s256x4 as the leading experimental decode setting.** The copy prefill
difference changed sign between orders in both tests. Both pooled results
were slightly negative. The measurements do not establish a zero-regression
release. No default, branch or serving configuration changed.

This comparison covers the 131,072-token untiered test configuration. The
[262,144-token follow-up](2026-12-12-tier-and-submit.md) covers the tiered cache.
Other GPUs and other quantizations remain unverified.
The console-only `spec_equals_plain` stress case was excluded from this desktop
session because of its recorded reset history. The endpoint tests used real MTP
and cold and warm replays. The original automatic clock profile was restored.
Private evidence is under `bench/results/KT-20261212-local/`.
