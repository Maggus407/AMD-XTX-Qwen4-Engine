# XTX prefill and first-token timing

**Keep the original default.** The opt-in sparse kernel reduced the first
decode interval in all 30 standard pairs within one server. The larger
prefill differences from [separate release processes](2026-12-12-xtx-release.md)
mostly disappeared in that control. Delaying pipeline setup failed the
release criterion and was removed. These measurements do not identify
a single cause for the variation between launches.

## Where the time went

The local RX 7900 XTX ran high clocks and polling waits, Qwen4-35B-A3B
UD-IQ4_XS, MTP depth 2, Q8 K/V, 262,144 context and 2,048-token prefill
chunks. The lookup table was locked in RAM. The temporary servers kept
all 850 MiB of vision weight tiles in host memory using a 2,048 MiB
reserve to control for changing VRAM availability. This differs from
the fully resident projector in the release comparison.

Each traced release test ran original, candidate, candidate, original
with five seeds per prompt and 16 output tokens. The reasoning prompt's
406 prefill tokens padded to 448. On that single GPU submission, the
candidate's median wait increased from 109.06 to 110.13 ms in the first
order and 109.89 to 110.93 ms in reverse. Recording stayed around
0.22–0.23 ms and checkpoints around 2.50 ms. The first decode interval
fell from 7.34 to 7.02 ms and from 7.32 to 7.07 ms. The prompt cost
therefore arose before the first decode round. The wait includes GPU
execution and any queue delays.

| Release experiment | Copy prefill | Long prefill | Reasoning prefill |
|---|---:|---:|---:|
| Original vs s256x4 | +0.42% | +0.41% | −0.94% |
| Original vs deferred s256x4 setup | −0.20% | −0.96% | −0.45% |

The deferred build created the extra pipelines after prefill allocation
and recorded the decoder commands again. The original and candidate in
each experiment were built together and compared within that experiment.
The deferred build still lost long prefill in both orders. It did not
justify changing how the engine initializes the card.

## One-process control

An isolated instrumented build kept both kernels resident. Before each
request it selected the Q8 sparse decode pipeline and re-recorded the
commands, outside the measured interval. The prefill pipelines, model
allocations and GPU context were shared. Requests used alternating
original/candidate and candidate/original order. Every pair used the
same seed, cold prompt and 128 generated tokens.

An initial attempt failed a draft-statistics check even though response
hashes matched. The rolling shortlist of recent draft tokens survives
a prompt cache bypass. The benchmark cleared it before each request and
discarded the incomplete attempt. All 30 new pairs agreed on response
hashes, finish reasons, token counts, drafts, acceptance, shortlist misses
and rounds. The temporary toggle and shortlist reset were confined to
the benchmark copy.

| Prompt | Pairs | Median prefill rate change | First decode ms | First token ms | Median paired decode gain |
|---|---:|---:|---:|---:|---:|
| Reason, 407 | 12 | −0.075% | 7.457 → 7.233 | 121.187 → 121.062 | +3.08% |
| Copy, 1,307 | 12 | +0.163% | 8.091 → 7.834 | 257.972 → 257.250 | +3.12% |
| Long, 19,505 | 6 | +0.102% | 8.228 → 8.042 | 3,690.668 → 3,686.692 | +2.71% |

On long prompts the nine full chunks spent a median 3,419.13 → 3,416.69 ms
waiting for the GPU. The final 1,072-token chunk padded to 1,088 and
spent 235.17 → 234.48 ms waiting. Full-chunk differences changed sign
with order. Total time to first token improved on 20 of 30 pairs and
decode throughput improved on 29. The tighter control does not measure
the cost of loading an extra pipeline in a separate release build.

## Cold 249,978-token control

A new process repeated the one-process comparison at depth. The four
requests ran original, candidate, candidate, original. Each comprised
122 full chunks and a 121-token tail padded to 128. All 492 measured
chunks are included. Both pairs matched on response hashes, lengths,
finish reasons, drafts, shortlist misses and round counts.

| Metric | Original median | Candidate median | First pair | Reverse pair |
|---|---:|---:|---:|---:|
| Full chunks, GPU wait | 53,276.21 ms | 53,285.26 ms | +0.202% | −0.168% |
| Partial chunk, GPU wait | 82.33 ms | 82.75 ms | +1.204% | −0.182% |
| Chunk time outside waits | 288.94 ms | 293.31 ms | +2.31% | +0.72% |
| First decode | 9.422 ms | 9.297 ms | −2.02% | −0.61% |
| First token | 53,672.02 ms | 53,685.69 ms | +0.213% | −0.163% |
| Decode | 286.97 tok/s | 292.91 tok/s | +1.90% | +2.22% |

The first response began 115 ms later in one order and 87 ms earlier
in reverse. The median difference of 14 ms is small relative to those
swings. The final partial chunk contributed less than 1 ms of the
median gap. Full-chunk waits varied in both directions. The first
decode interval improved in all 32 paired requests across the standard
and deep controls. Two deep pairs do not establish zero regression.

## Decision and reproducibility

Keep `engine/xtx-sparse` opt-in. The controls support a decode benefit
and rule out a consistently slower first decode round in this sample.
They cannot clear the earlier release regression with fully resident
vision weights. No changes were made to the live route or default
kernel. Automatic clocks were restored.

Use the [trace reader and protocol](../bench/PROTOCOL.md#separating-full-chunks-the-tail-and-first-decode)
to check complete cold endpoint runs. All 20 offline comparison and
tuning tests passed. Private measurements and scripts are under
`bench/results/KT-20261212-isolate/`, `KT-20261212-late/` and
`KT-20261212-within/`.
