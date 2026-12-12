# GDN decode window tuning • 2026-12-11

These measurements use the rented RX 7900 XTX, Mesa RADV 26.2.4, automatic clocks and
blocking waits. The model was Qwen4-35B-A3B UD-IQ4_XS with Q8 K/V. The local XTX is
reserved for a pre-merge check. All comparisons below use the same cloud card.

## Window results

**256 threads per group and two rows per wave** saved 1.68% of three-column GPU time
across the two processes. The previous kernel uses 128 threads and eight rows per wave.
Both use 32 lanes per row and preserve the order of the dot products. The new geometry
assigns 16 rows to a workgroup, so a value head takes eight groups instead of four.
The standalone flush uses the same geometry as the window.

| Window width | Reference µs, runs 1 / 2 | Paired change µs, runs 1 / 2 |
|---|---:|---:|
| 1 | 5,528 / 5,554 | −11 / −3 |
| 2 | 6,502 / 6,509 | −62 / −51 |
| 3 | 7,301 / 7,317 | −121 / −125 |
| 4 | 8,427 / 8,469 | −68 / −148 |

Eight rounds reversed the order on alternate rounds and measured five windows per
width after one discarded window. The changes above are medians of differences within
a round. Small one-column differences are within plausible timing noise. The control
at 128×8 moved by +4 / −6 µs for one column and +1 / −46 µs for three.

* 64×2 also qualified at 1.39% but was slower than 256×2 in the three-column comparison.
  Only the faster finalist ran the full replay.
* 128×2 showed 1.90% at three columns. Its one-column delta was +4 µs in the first
  process, so it failed the rule.
* All 16 variants passed the shader resource screen and matched 4,873,728 f32 words
  per process against the original. This included every output logit and residual on
  19 columns, partial acceptance, a rejected window and a separate flush.
* 256×2 passed `mv_cols` and `window_vs_steps`. Zero of 2,400 positions differed
  from plain decoding. The replay covered 1,423 windows and 1,406 rejected columns,
  with 128 wholly rejected windows and 173 intervening plain steps.

## Per-kernel timing

At approximately 1,000 tokens of context, the three-column GDN dispatches took
46 µs less in the instrumented run, a reduction of 11.7%. All columns were accepted.
Each width below sums 30 GDN dispatches. Timestamps after every dispatch change
the cost of the full window, so use the alternating sweep above for the window estimate.

| Columns | Original GDN µs | 256×2 GDN µs | Original full window µs | 256×2 full window µs |
|---|---:|---:|---:|---:|
| 1 | 270 | 260 | 6,235 | 6,233 |
| 2 | 334 | 308 | 7,102 | 7,102 |
| 3 | 393 | 347 | 7,835 | 7,808 |
| 4 | 481 | 376 | 8,782 | 8,708 |

## Server results with MTP

The same server binary ran four times in the order original, 256×2, 256×2, original.
Each run used a 131,072-token context limit with five seeds for each of three cold
prompts and 512 generated tokens per request. Each order has its own fresh control.
All 60 responses matched their corresponding output hashes, token counts, finish
reasons, draft counts, accepted drafts, short misses and round counts across settings.
The output hashes also matched the earlier cloud baseline.

| Prompt and input tokens | Original tok/s | 256×2 tok/s | Change | Original first | 256×2 first | Paired wins |
|---|---:|---:|---:|---:|---:|---:|
| Copy, 1,307 | 258.44 | 258.62 | +0.07% | −0.30% | +0.45% | 6/10 |
| Long, 19,505 | 263.19 | 265.65 | +0.94% | +1.48% | +0.39% | 7/10 |
| Reasoning, 407 | 268.96 | 266.93 | −0.75% | −0.35% | −1.15% | 4/10 |

Rates are pooled medians of ten observations per setting and prompt. The change
compares those medians. Each order column compares five-seed medians. Paired wins
count the requests where 256×2 beat the same seed in the same pass. The second pass
reuses the seeds. Small differences on automatic clocks remain uncertain.

## Reproduction and release decision

[Instructions](../tools/tune/README.md) cover `--only delta`. The shape switch exists only
in builds with the `kernel-tuning` feature. The normal shader retained its exact SPIR-V
bytes. Trials use `GDN_WIN=256x2` and `GDN_WIN=base` in the same benchmark binary.
Private evidence is under `bench/results/KT-20261211-delta/`. The tuner marks the finalist
`repeat-pinned`. Keep 128×8 as the default. The reasoning median fell in both orders,
so the window saving is insufficient to recommend a production change. Reserve any
local fixed-clock comparison for pre-merge testing. No local GPU test or merge was performed.
