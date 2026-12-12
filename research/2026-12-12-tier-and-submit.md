# XTX sparse attention at 262,144 tokens and host submission time

## Setup and controls

This local comparison used one RX 7900 XTX, RADV, the high clock profile,
polling waits and Qwen4-35B-A3B UD-IQ4_XS. The endpoint ran on loopback with
Q8 K/V, MTP depth 2, one sequence and a context limit of 262,144. The
[previous measurements](2026-12-12-local-decode.md) used 131,072.
Each comparison used the same executable for both settings. The live route
was left alone. All test servers reported that the n-gram table could not
be locked in RAM under the shell's memory lock limit. This matters when
comparing absolute timings with a service that can lock the table.

### What the tuning build actually runs

The previous selector skipped sparse trials whenever a K/V ring existed,
even for prefixes still entirely on the card. Such a comparison at 262,144
would have run the original on both sides. Under `kernel-tuning`, the Q8
decode recorder now follows the same plain or ring decision as the original.
The ring trial specializes on the configured ring size and slot count.
`TUNE_TRACE=1` identifies the first recording of each form.
The large-chunk prefill shader and the normal build are unchanged.

The automated RADV screen now includes both single-sequence Q8 layouts.
All nine sparse grids passed on both. For `s256x4`, both used 96 VGPRs,
5,120 bytes of shared memory and zero scratch or register spills. The
production sparse SPIR-V matched the previous local build byte for byte.

With `KV_SLOTS=2048 ATTN_GRID=s256x4`, the `slots_equal_plain` test compared
a 4,096-cell ring with the original plain pipeline. All 380 logit rows
matched bit for bit through individual steps, four-column windows, slot
evictions, a checkpoint restore and a changed continuation.

## Standard prompts at the serving limit

Four fresh servers ran in order original, candidate, candidate, original.
Each ran the usual warm-up and five seeds per prompt, cold, 512 generated
tokens each. The recorded plain form ran inside a 106,496-cell ring
configuration with 4,096 slots. Medians pool the two launches per setting.

| Prompt | Original tok/s | s256x4 tok/s | Decode change | Prompt rate change | First token change |
|---|---:|---:|---:|---:|---:|
| Copy, 1,307 tokens | 300.86 | 309.28 | +2.80% | +0.18% | −0.24% |
| Long, 19,505 tokens | 301.27 | 308.82 | +2.51% | +0.07% | −0.08% |
| Reason, 407 tokens | 313.08 | 322.29 | +2.94% | +0.02% | −0.15% |

Decode improved in 30 of 30 pairs. Output text hashes, token counts,
finish reasons, drafts, shortlist misses and round counts matched. Each
launch accepted 4,324 of 5,821 drafts and peaked at 22,311 MiB VRAM and
3,391 MiB GTT in endpoint samples. Seven cache requests and five chat
requests per server reproduced the same results, including checkpoint reuse,
edits and recovery after an interrupted stream. The small prompt-rate
differences are within the observed variation.

## Deep prefix

The same four-launch order ran `long250k` separately. Each server saw one
cold 249,978-token prompt and four repeats with 249,977 cached tokens.
All responses generated 512 tokens. Both candidate launches recorded the
ring pipeline. Slot promotions occurred in the trunk and the draft head.

| Metric | Original | s256x4 |
|---|---:|---:|
| Decode tok/s, all 10 pairs | 279.79 | 285.98 |
| Decode tok/s, 8 warm pairs | 281.09 | 287.33 |
| Cold prompt tok/s, 2 pairs | 3,967.5 | 3,969.3 |
| Cold first token, seconds | 63.016 | 62.988 |
| Warm first token, ms | 12.55 | 12.41 |
| Peak sampled VRAM / GTT, MiB | 22,310 / 4,844 | 22,310 / 4,844 |

Decode gained 2.18% in the first order and 2.25% in reverse, or 2.21%
pooled. All ten pairs improved and matched on the same output and MTP
checks as the standard prompts. Both settings accepted 3,062 of 3,684
drafts across the two launches. Two cold samples per setting cannot
establish a prefill gain or rule out a small regression.

On these deep requests the median reported draft and trunk submission
times were 8.15 and 8.70 µs per round for both settings. Median waits
dropped from 905 to 882 µs for drafts and 8,046 to 7,865 µs for the
trunk. The savings appeared in GPU waits. Waits include execution time.

Slot promotion counts varied slightly at fixed seed, even between
repetitions of the original. The maximum trunk difference between
settings was 0.046% and between baseline repeats it was 0.049%.
This is consistent with the concurrent slot assignment in
`attn_promote.comp`. The output hashes, checkpoint hits and bitwise
slot test showed no corresponding correctness difference.

## Host submission probe

`cargo run --release -p gpu --example submit_probe` uses Linux thread counters.
`AMD_ENGINE_CPU` accepts a logical CPU in the inherited mask. Unset or
`off` leaves placement alone. Only the benchmark thread requests affinity
after GPU initialization. The server has no new CPU placement policy.

Each placement ran twice, in forward then reverse order. Each case had
100 warm-ups and 2,000 measurements per run. Times below are means of the
two runs' p50 / p95 / p99 in microseconds. The empty and 896 MiB stream
recordings have no timestamps. Totals include fence creation, queue submit,
polling and fence destruction. Switch counts sum both stream runs.

| CPU | Empty total | Stream total | Stream submit p50 | Migrations | Voluntary / involuntary switches |
|---|---:|---:|---:|---:|---:|
| Unpinned | 21.99 / 25.84 / 28.34 | 1063.65 / 1083.92 / 1139.15 | 7.54 | 7 | 1 / 28 |
| 0 | 22.12 / 26.41 / 29.30 | 1063.07 / 1081.99 / 1137.14 | 7.12 | 0 | 0 / 35 |
| 16 | 23.68 / 27.64 / 29.53 | 1063.89 / 1084.48 / 1137.64 | 8.03 | 0 | 0 / 20 |
| 1 | 23.16 / 26.70 / 28.19 | 1064.07 / 1082.78 / 1137.97 | 7.59 | 0 | 0 / 28 |
| 8 | 24.66 / 28.41 / 30.61 | 1064.46 / 1085.53 / 1141.49 | 7.44 | 0 | 0 / 17 |

A separate timestamped stream measured 1,033.36 µs on the GPU unpinned.
Comparing that with the untimed stream suggests about 30 µs per submission
outside the kernel. This is a difference of medians from separate runs.
The timestamped run itself left 51.24 µs outside its GPU span, including
query setup. Treating all of that as ordinary submission overhead would
overstate the opportunity. CPU 0 had the lowest stream p50 and p95, saving
just 0.58 µs at p50. Pinning prevented migrations but left context switches.

## End-to-end CPU placement check

The in-process `bench` example used the original kernels, Q8 at 131,072,
`PF_F16=1`, MTP depth 2, `--no-span` and five seeds per prompt. Order was
unpinned, CPU 0, CPU 0, unpinned. All 20 pairs matched token hashes,
lengths, draft counts, acceptance and round counts. The round statistic
is the median of each request's median. Submit time sums the draft and
trunk submission costs per round before taking the median across requests.

| Prompt | Round ms unpinned → pinned | Change | Submit µs unpinned → pinned | Decode tok/s unpinned → pinned |
|---|---:|---:|---:|---:|
| Copy | 7.754 → 7.749 | −0.056% | 16.90 → 17.20 | 298.36 → 298.47 |
| Reason | 7.732 → 7.731 | −0.017% | 16.95 → 16.85 | 310.18 → 310.33 |

Pooled round time fell 0.031%, from 7.747 to 7.745 ms. The two orders
gave +0.014% and −0.033%. Neither prompt met the 0.5% threshold. Leave
the server unpinned. No interrupt affinity, system latency policy or
service limits were changed. Those privileged experiments remain untested.

## Verification

The default offline release workspace suite reported 157 passed, 0 failed
and 113 ignored. The GPU slot test above ran separately in the tuning build.
The focused tuning and benchmark tests reported 34 passes, and the Python
tuner suite passed 15 tests. These totals overlap the workspace coverage.
Rust formatting, workspace and tuning Clippy checks, source line limits,
Ruff and the whitespace check passed.

## Decision

Keep `s256x4` available for experiments. It improved decode on all 40
matched endpoint pairs at the serving limit. The earlier 131,072 copy
prefill recheck had a small negative median difference. A production
change still needs a direct release-build comparison under the service's
memory lock settings, including cold prefill and cache recovery.
These results cover one XTX, one model quantization and one sequence.
The optional two-hour stress test was deferred. Clocks returned to auto.

[Reproduction protocol](../bench/PROTOCOL.md#checking-a-sparse-decode-trial-at-the-serving-limit).
Private run data and comparison scripts are in
`bench/results/KT-20261212-tier/`.
