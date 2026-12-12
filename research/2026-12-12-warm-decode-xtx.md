# Warm decode on the RX 7900 XTX

## What changed in the README comparison

The December 8 reference and December 12 build `50f309a` used the same
weights, template, prompts, sampling parameters, seeds 1–5, Q8 cache,
1,024-token chunks, 131,072 context and depth-2 speculation. Each request
generated 512 tokens. The warm benchmark includes the first cold request
and four cache hits per prompt. All rates below use server decode time.

| Prompt | Median tok/s | Drafts accepted | Median rounds | Mean ms per round |
|---|---:|---:|---:|---:|
| Copy, 1,307 tokens | 305.40 → 300.26 | 79.06% → 73.58% | 219 → 226 | 7.686 → 7.551 |
| Long, 19,505 tokens | 297.31 → 334.06 | 78.61% → 88.23% | 218 → 193 | 7.917 → 7.926 |

The response hashes changed for all ten requests. Each round committed
one sampled token plus the accepted drafts. Across five copy requests
the engine accepted 1,429 drafts instead of 1,476. That required exactly
47 extra rounds (1,084 → 1,131). On long it accepted 94 more drafts
and saved 94 rounds (1,072 → 978). Mean round time here is total decode
time divided by total rounds. The published rates are medians of the
five individual request rates, so their ratios differ from aggregate rates.

## Why the sampled sequences changed

The December 9 F7 comparison isolates the prefill number format on the
same build. Split precision reproduced all ten December 8 output hashes
and round counts on copy and long. Switching to single-f16 changed all
ten hashes, added 46 copy rounds and saved 29 long rounds. The model
starts generation from a slightly different prompt state. The same seed
then need not produce the same sequence, and some sequences are easier
for the draft model to predict.

Further changes also affected the outputs. The December 10 D2b paired
attention run already reproduced all five current copy hashes. The later
[Q8 causal fix](../crates/engine/src/decode/prefill/pair.rs) affects
sparse rounds beyond the dense prefix, which the copy prompt never
reaches. The archived local runs before and after that fix agree on
copy and differ on long. Those runs span other changes too.

The December 12 cold run with 2,048-token chunks gives a separate check
on seed sensitivity. Copy draft acceptance was 73.58% for seeds 1–5 and
78.33% for seeds 6–20. Long went from 88.23% to 83.09%. The five-seed
gain of 12.36% applies to that particular 19,505-token workload.

## Shorter rounds with the same outputs

I built two release servers from a clean export of `50f309a`, one with
default features and one with `--features engine/xtx-sparse`. The latter
selects the [s256x4 Q8 decode kernel](../crates/engine/src/attn/sparse.rs)
on the XTX. It uses 256 threads and loads values from four cells together.
Both builds keep single-f16 prefill, the causal Q8 fix and the same
sampling and speculation settings.

Each launch used the original benchmark client, polling waits, high GPU
clocks, one sequence, a warmed file cache and a 64-token warm-up. Launch
order was default, sparse, sparse, default. The client paused for desktop
activity between requests. The table shows min / median / max tok/s across
the two launches per setting. The last two columns compare medians in
each launch pair.

| Prompt | Default | Sparse | First order | Reverse order |
|---|---:|---:|---:|---:|
| Copy | 291.36 / 298.18 / 308.01 | 299.08 / 305.03 / 315.33 | +2.31% | +2.28% |
| Long | 319.25 / 333.98 / 342.36 | 325.66 / 341.18 / 349.65 | +2.19% | +2.13% |
| Reason | 280.29 / 311.76 / 320.75 | 286.86 / 319.94 / 327.96 | +2.90% | +2.35% |

The sparse build won all 30 pairs. Output hashes matched the December 12
archive. Both new builds agreed on prompt and cache counts, length, finish
reason, rounds, draft counts, acceptance and shortlist misses for every
pair. Median round times fell from 7.689 to 7.506 ms on copy and 7.994 to
7.828 ms on long. The gain comes from doing the same work faster.

The original December 12 server ran the full cold suite before the warm
one. On fresh servers the rolling draft shortlist missed on some tokens.
That added one round on copy seed 3 and one on reason seed 2 relative to
the archived warm run. The two fresh builds had identical history.

## Recommendation and limits

Keep `engine/xtx-sparse` available as an opt-in for this configuration.
The fresh sparse median came within 0.12% of the historical copy rate
while raising long decode by another 2.16% over the fresh control. On
cached seeds 2–5 alone, the gains over the fresh control were 2.47% and
2.14%. These results cover the 131,072-context, text-only configuration.
The [earlier release check](2026-12-12-xtx-release.md) found slower
cold prefill with a vision projector at 262,144 context. This warm
decode result does not clear that release check.

The first split-precision diagnostic stopped after copy and is excluded
from the tables above. The F7 comparison uses the completed archive.
The follow-up below covers both the new precision test and the original
cold-then-warm launch sequence. Private evidence and the comparison script are
under `bench/results/copy-warm-20261212/`. The earlier sources are
`T3-20261208/e131`, `F7-20261209/endpoint-{split,f16}`,
`D2b-20261210/endpoint-new` and `single-50f309a-20261212/default-warm`.

## Follow-up with the original request history

The split diagnostic and the cold-then-warm comparison above were
subsequently completed on the local XTX. The servers and client have
the same binary hashes as the first comparison. For each single-f16
build the same server first handled 15 cold requests, then 15 warm-suite
requests with the same prompts, seeds and output cap. Each suite got
its own discarded warm-up. The warm suite retained the first cold
request for each prompt in the five-seed median. Clocks were pinned
high and the client paused during desktop activity. All timing
comparisons use the server's measurements.

| Suite | Prompt | Default min / median / max tok/s | Sparse min / median / max tok/s | Median change | Draft acceptance, both |
|---|---|---:|---:|---:|---:|
| Cold | Copy | 291.58 / 297.66 / 307.34 | 297.67 / 304.42 / 314.09 | +2.27% | 73.53% |
| Cold | Long | 319.34 / 333.45 / 342.27 | 325.24 / 340.17 / 348.72 | +2.02% | 88.23% |
| Cold | Reason | 279.59 / 311.01 / 320.22 | 285.93 / 318.08 / 327.67 | +2.27% | 73.24% |
| Warm | Copy | 292.48 / 299.08 / 308.85 | 298.65 / 306.85 / 314.54 | +2.60% | 73.58% |
| Warm | Long | 318.09 / 332.64 / 342.44 | 324.96 / 339.93 / 348.64 | +2.19% | 88.23% |
| Warm | Reason | 280.14 / 313.01 / 320.70 | 286.63 / 322.04 / 327.99 | +2.88% | 73.40% |

Sparse decode won all 30 pairs. The two builds matched each other on
hashes, lengths, cache counts, finish reasons, drafts, shortlist misses
and rounds. Each also reproduced the archived December 12 output hashes
and draft statistics. The warm copy rate exceeded December 8's 305.40
by 0.47%. December 8 used different outputs, so the comparison within
the new run is the useful estimate of the kernel's effect.

On copy, both builds saw eight draft shortlist misses in the cold suite
and zero in the warm suite. The five replies required 1,132 and 1,131
rounds respectively. On the default build median host PLE time per round
fell from 52.5 to 12.1 µs. History affects both the CPU lookup and the
drafts. It accounts for one of the rounds separating the fresh and
prewarmed suites. It cannot explain the 47 extra rounds compared with
December 8. This single launch pair also flagged small cold prefill
losses on copy (−0.43%) and long (−0.05%) without vision, worth keeping
separate from the decode result.

### Split precision on the current decoder

A fresh default server with `--prefill split` gave 296.57 / 306.04 /
307.05 tok/s on copy / long / reason. Draft acceptance was 72.61% /
81.34% / 70.07%. None of the 15 responses matched either archive.
Copy took 1,147 rounds and long took 1,047. With the same fresh history,
single-f16 took 1,132 and 978. Changing only the number format leaves
the newer attention kernels in place. The older F7 comparison isolated
one change on that older build. Reverting precision alone on this build
does not recover the old copy results or preserve the long gain.

## Vision-enabled prefill follow-up

**The slowdown repeated on short text prompts.** Running image requests
was unnecessary to reproduce it. In the 262,144-context configuration
with the BF16 projector, copy prefill lost 0.32% before image requests
and 0.37% after them. The 1.24% magnitude from the earlier streamed
projector test did not repeat.

For this check the two release servers came from `4155f97` and used
single-f16 prefill, 2,048-token chunks, a 106,496-cell Q8 ring, depth 2,
one sequence and a locked PLE table. The first launch with the normal
reserve placed 580 of 850 MiB of projector weights on the card. Only
837 MiB was available before placement. I excluded that launch. Every
measured process used `--vision-reserve 2048` and confirmed zero weight
tiles on the device. The projector was loaded and used. This matches
the placement in the earlier 1.24% diagnostic. It cannot settle the
earlier 250K result with all 850 MiB on the device.

### Separate release binaries

Four fresh processes ran in default / sparse / sparse / default order.
Each ran 12 cold seeds each on copy and reason, six image cache probes,
then 20 cold copy seeds. Text replies were capped at 16 tokens. All
88 text pairs agreed on output hashes, lengths, cache counts, draft
statistics and rounds. All 12 image pairs agreed on answers, encoding
and reuse. Reversing launch order preserved the direction of each loss.

| Cold text | Default → sparse prefill tok/s | First / reverse change | Prompt time change | GPU wait change | First token change |
|---|---:|---:|---:|---:|---:|
| Copy before images | 5,283.6 → 5,266.7 | −0.38% / −0.46% | +0.794 ms | +0.750 ms | +0.576 ms |
| Reason before images | 3,618.0 → 3,588.6 | −0.80% / −0.75% | +0.919 ms | +0.830 ms | +0.638 ms |
| Copy after images | 5,282.2 → 5,262.5 | −0.37% / −0.35% | +0.927 ms | +0.920 ms | +0.676 ms |

Rates and time differences use pooled medians. Each of these prompts
needs one prefill submission. The first decode interval improved by
0.24–0.25 ms. Command recording and checkpoints changed by at most
0.01 ms in the pooled medians. The measured wait includes scheduling
and GPU execution. Independent medians need not add up.

### Same executable, different pipelines

Four more launches used the sparse binary in enabled / disabled /
disabled / enabled order. `ATTN_SPARSE_AHEAD=0` skips creation of the XTX
pipelines and leaves the original lookahead at its default value. Logs
confirmed the switch. Each process ran five cold seeds per prompt
including long, then the same six image probes and twenty cold copy seeds.
All 70 text and 12 image pairs matched. The standard
`compare-xtx.py --with-mmproj` check flagged both three-prompt comparisons.

| Cold text | First / reverse prefill change | Pooled prefill change | Pooled first token change |
|---|---:|---:|---:|
| Copy before images | −0.05% / −0.39% | −0.27% | +0.52 ms |
| Long before images | +0.13% / −0.10% | −0.01% | +0.37 ms |
| Reason before images | −0.44% / −0.87% | −0.64% | +0.54 ms |
| Copy after images | −0.22% / −0.40% | −0.34% | +0.55 ms |

The long change reversed with launch order. For copy after images,
the sparse build finished the entire 16-token answer sooner in all
four launch pairs despite the later first token. The median saving
ranged from 0.25 to 1.33 ms. In the separate 131,072-context text-only
warm suite, paired median savings over 512 output tokens were 36 ms
on copy and 34 ms on long.

### What the evidence isolates

The [XTX pipeline](../crates/engine/src/attn/sparse.rs) is selected in
`record_sparse_at`. These [prefill chunks](../crates/engine/src/decode/prefill/attn.rs)
use their own Q8 attention path. The short-prompt loss survived using
the same executable, occurred before image processing, and clustered
in the wait for the prefill submission. The experiment changes both
pipeline creation and decode dispatch. It does not distinguish the
effects of allocation, scheduling or prior GPU work. In the earlier
[within-process test](2026-12-12-prefill-isolation.md) both pipelines
stayed resident and the loss did not consistently appear.

Keep the optimization opt-in under the current no-regression rule.
A useful next control would create both pipelines in every launch and
keep the choice of decode kernel fixed throughout each server lifetime.
Compare those launches with the original pipeline alone under identical
projector placement. The local GPU returned to automatic clocks.
The private logs, binary hashes and analysis scripts are in
`bench/results/xtx-followup-20261212/`.

## 250K text-only follow-up

Omitting the projector left 823–893 MiB free in the device heap at
startup with the standard 106,496-token hot cache. The two builds of
`4155f97` ran in default, sparse, sparse, default order on the XTX.
Each fresh server used one sequence, 262,144 context, Q8 KV, 2,048-token
F16 chunks and depth-2 speculation. After warm-up, seed 1 processed all
249,978 prompt tokens. Seeds 2–5 reused 249,977. Each reply was 512 tokens.

| Server metric, pooled median | Default | Sparse |
|---|---:|---:|
| Cold prefill, tok/s | 4,571.41 | 4,584.68 |
| Cold time to first token, s | 54.693 | 54.534 |
| Cached time to first token, ms | 12.63 | 12.47 |
| Decode, all requests, tok/s | 266.56 | 273.08 |
| Decode, cache hits, tok/s | 272.70 | 278.72 |

Sparse decode was faster in all ten pairs. Median rates rose 2.58% and
2.32% in the two orders. The eight cached pairs saved a median 41 ms
per reply. Output hashes, lengths, finish reasons, draft counts and
rounds matched throughout. Both builds accepted 81.52% of drafts.

Cold prefill changed by +0.57% and +0.01%. Desktop input paused the
client during both cold control requests. Server timings exclude client
waits, but submitted GPU work could overlap desktop activity. With only
two cold observations per build, the data show no observed text-only
prefill regression and leave the projector-enabled case unresolved.
The private `text250k/` logs and `text250k.py` audit exclude the partial
projector runs. The test servers were stopped and clocks returned to auto.
