# Decode attention tuning • 2026-12-11

**Sparse attention improved median decode throughput by 2.04–3.14% on the cloud XTX.**
The scoring candidate lost 0.56% on copy. Only sparse attention merits a local
pre-merge comparison.

## Scope and method

All GPU measurements used the rented RX 7900 XTX, RADV 26.2.4, automatic clocks and
blocking waits. The model was Qwen4-35B-A3B UD-IQ4_XS with an untiered Q8 cache and
a 131,072-token context limit. Each family varied independently, with the original
GDN settings. The local XTX is reserved for pre-merge testing.

The two original shaders compiled to byte-identical SPIR-V with the same compiler.
The experimental grids are available only in builds with `engine/kernel-tuning`.
The [tuner instructions](../tools/tune/README.md) describe the layouts and commands.
The tiered ring and slot kernels and the separate deep `attn_score_win` path remain
outside the experiment.

The resource screen covered 445 specializations across all tuner families.
All 18 attention layouts passed with zero scratch and spills. Two independent processes
per family timed eight rounds each, reversing the sequence every other round. Each
round discarded one window after a switch and measured five per width. The same
long workload supplied each prefix, with tokens repeated for the deeper test.

The tables give within-round median changes relative to the original, in GPU µs.
Negative numbers save time. The three-column saving has to reach 0.5% in both
processes, with no one-column loss. The fastest qualifier per family gets a replay.
The controls use the original geometry through the experimental pipeline.

## Sparse attention

The test covered 64, 128 and 256 threads per group with 0, 2 and 4 value cells
loaded together. The original uses 64 threads and loads values on demand. With
128 threads, two pairs of waves split the eight heads, and each individual wave
accumulates two heads. Every reduction retains its 32 lanes and summation order.

At a prefix of 4,100 tokens each layout reproduced 2,565,120 output words per
process across widths 1–4, including every logit and residual. Timed windows
started after another 1,600 tokens. Six layouts met the timing rule. The leading
two saved 2.04% and 2.00% of three-column time, too close for a reliable ranking.

| Width | Original µs, runs 1 / 2 | Change with s128x4 | Control s64x0 |
|---|---:|---:|---:|
| 1 | 5,549 / 5,559 | −146 / −147 | +9 / 0 |
| 2 | 6,505 / 6,526 | −119 / −117 | −11 / −24 |
| 3 | 7,280 / 7,257 | −168 / −129 | −21 / −13 |
| 4 | 8,440 / 8,440 | −14 / −68 | −41 / −38 |

The tuner selected `s128x4`. Its `mv_cols` and `window_vs_steps` checks passed.
All 2,400 positions matched plain decoding across 1,423 windows with 1,406 rejected
columns, 128 wholly rejected windows and 173 intervening plain steps.

## Indexer scoring

The scoring grid varied the thread count (64, 128, 256) and blocks per wave (4, 8, 16).
Each setting used the same four heads, query values, reduction lanes and ordering.
The test at 65,540 tokens included an incomplete final workgroup and the next
block boundary. All nine layouts reproduced the 2,565,120 output words per process.
Timing began at 67,140 tokens. This prefix repeats the public long prompt and
measures the cost of scanning many pooled keys.

| Width | Original µs, runs 1 / 2 | Change with i128x16 | Control i256x8 |
|---|---:|---:|---:|
| 1 | 5,759 / 5,760 | −68 / −66 | −9 / −5 |
| 2 | 6,819 / 6,828 | −74 / −76 | +18 / +10 |
| 3 | 7,708 / 7,750 | −76 / −66 | −35 / −42 |
| 4 | 9,108 / 9,055 | +29 / −49 | −1 / −48 |

Only `i128x16` qualified. Its three-column saving was 0.92%. The control moved by
0.45% and 0.54%, and the four-column comparisons changed sign across runs. This
makes a small three-column gain hard to separate from clock and workload variation.

The `i128x16` finalist also passed `mv_cols` and the same 2,400-position replay
with zero differing positions. This replay exercises plain steps and rejected columns
at short context. The long-prefix output comparison above checks selection at depth.

## Raw output checks

The synthetic tests ran on the same rented card using the same shader tree.
The two complete shader resource tables matched byte for byte.

* All nine sparse layouts matched the original Q8 partial buffers in each of 36
  cases. Selection sizes ranged from zero to 512 blocks, with widths 1–4 and
  incomplete tails. This compares the maxima, sums and all accumulated values.
  The existing f64 check on first-chunk maxima had a worst normalized error of 5.6e−7.
* All nine scoring layouts matched the original score buffers in each of 40
  cases, including sentinel words after the visible scores. Ten starting
  positions through 1,048,572 covered widths 1–4. The largest relative L2
  difference between the reference shader and the f64 calculation was 8.7e−8.
  These synthetic buffers test index ranges without loading a million-token model context.

## Server comparison with MTP

The same stripped server binary was restarted for every measurement. Each launch
changed only `ATTN_GRID`. The order was base, sparse, score, score, sparse, base.
Both comparisons share the same two controls. The first and last three runs
form opposite test orders. The server used loopback, preload, and the same model,
context limit and K/V format as the sweeps.

Each run had five seeds for each of three cold prompts, 512 generated tokens per
request. The numbers below are medians over ten observations per setting and prompt.
The change compares those medians. A paired win counts a higher rate than the control
for the same prompt and seed in the same pass. The second pass repeats the five seeds.
The longest server request had 19,505 input tokens. Only the scoring window test
measures the longer 64K regime.

| Prompt | Original tok/s | Sparse s128x4 | Change | Wins | Score i128x16 | Change | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| Copy, 1,307 tokens | 257.026 | 265.102 | +3.14% | 10/10 | 255.594 | −0.56% | 4/10 |
| Long, 19,505 tokens | 261.462 | 266.789 | +2.04% | 10/10 | 264.322 | +1.09% | 10/10 |
| Reasoning, 407 tokens | 267.049 | 273.794 | +2.53% | 10/10 | 267.647 | +0.22% | 6/10 |

The sparse layout won all 30 comparisons. In reverse order the median gains were
2.46%, 1.82% and 1.85%. Median round times dropped 2.23–2.46% across the pooled
runs. Prefill changed by −0.18%, +0.21% and −0.03%, respectively. Copy time to
first token went from 342.988 to 343.088 ms. These small differences warrant a
fixed-clock recheck. The test only switches the decode kernels.

Scoring reduced copy throughput in both orders (−0.44% and −0.68%). The reasoning
change flipped from +0.94% to −0.49%. All ten long-prompt pairs improved. A separate
long-context policy would need more measurements at different depths.

## Outputs and cache behavior

All 90 cold requests matched the corresponding output hashes, lengths and finish
reasons in the cloud reference. All six runs agreed on the draft counts, accepted
drafts, short misses and rounds for each seed and prompt. Each run generated 7,680
tokens with 4,324 accepted drafts out of 5,821 and zero cold-prompt cache hits.

Each run also completed a seven-request cache replay and a five-request chat replay.
Message hashes and cache counts agreed across the six runs. Repeats and restores
reused 1,306 tokens. Editing or extending the same short user message gave zero
reuse, consistent with the [existing behavior](2026-12-11-rdna3-review.md).
An actual follow-up reused 1,306 tokens and matched its uncached answer. After
disconnecting a stream the recovered answer and cache count matched the follow-up.

## Test time and release decision

The original synthetic sparse test read about 1 GiB through the mapped PCIe BAR.
For the sweep, the revised test uses a device allocation and stages the readback
through host RAM. The same 36 Q8 cases per layout, 72 reference cases and f64
error check took 0.73 s versus 65.88 s in one run each. This saving applies to
test time only. The original standalone timing path still uses its usual allocation.

**Carry s128x4 into the pre-merge XTX comparison.** Keep the current scoring
layout. There was no local GPU test, clock change, merge or change of production
defaults. The results apply to the rented XTX and tested quantization. They
do not establish performance on other RDNA3 cards, tiered caches or other quants.
Private evidence and replay instructions are in `bench/results/KT-20261211-attention/`.
