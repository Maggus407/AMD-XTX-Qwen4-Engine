# Automated XTX kernel tuning • 2026-12-11

**Keep the shipped settings.** No window configuration met the speed and arithmetic
requirements. The best isolated GEMM improved the complete 2,048-token prefill by only
0.70% and 0.44% in two processes. The existing Q8 paired-attention path also failed a
chunk-boundary check with and without that GEMM.

## Scope

Rented RX 7900 XTX, Mesa RADV 26.2.4, automatic clocks, blocking waits, Qwen4-35B-A3B
UD-IQ4_XS, Q8 cache. All gains below compare settings on that card. No fixed-clock
local run, stress test, production changes or end-to-end throughput claim.
See [how to run the tuner](../tools/tune/README.md). Local evidence lives under
`bench/results/KT-20261211-cloud/`. The initial runner stopped at the padding assertion.
The chunk comparisons and controls ran separately on the same host and kernel snapshot.
The packaged runner also completed a fresh pack sweep and reused both checkpoints.

## Decode

All 401 screened shader combinations passed the resource check. Each of two processes
reported 225 matvec rows at widths 1–4, including controls. Two whole-window A/B runs
compared 16 distinct configurations, eight alternating rounds each. The table gives
median paired differences in GPU microseconds per window. Negative values save time.
Three-column reference medians were 7,341 and 7,323 µs.

| Setting | 1 column, runs 1 / 2 | 3 columns, runs 1 / 2 | Decision |
|---|---:|---:|---|
| Wave64 on Q5 and Q8 dense rows | +7 / +2 | −88 / −98 | One-column loss in both |
| Q8 rows 8, group 128, wave64 | −1 / +7 | −29 / +10 | Inconsistent despite 8.94% on the weighted isolated chains |
| Mixer at 3 rows | −10 / −19 | −31 / −61 | First run missed the 0.5% requirement |
| Combined lane and row changes | −16 / −13 | −225 / −186 | Changes reduction order |

The default passed `mv_cols` and `window_vs_steps`. All 2,400 positions matched, including
1,406 rejected columns. No alternate setting qualified for the candidate-specific checks.

## Prefill

Across eight shapes the 26 matrix forms matched the reference products bit for bit.
Form `1.0.2` saved an estimated 12.23 / 11.96 ms in the synthetic mix, within the
47.28 / 45.50 ms spread of its reference timings. No packing order consistently saved 1%.

Full-chunk A/B used 2,048 real tokens at position zero, MTP enabled, the same decoder
reset between samples, and eight alternating pairs after warmup. All 64 MiB of residual
output matched between GEMM forms at warmup in each process. The median paired savings
were 2.629 ms out of 376.555 ms and 1.669 ms out of 376.449 ms. Neither reached 1%.

### Chunk-boundary issue

The existing `prefill_pad` comparison of 1,024 + 1,024 + 256 against
1,000 + 37 + 1 + 513 + 290 + 463 changed 106 of 330 sampled residuals on two runs.
The first sampled mismatch was token 1,568. Logits differed at all 16 following
positions, though the two draft token IDs at each position stayed equal on those runs.

| Same 2,304 tokens with Q8 cache and single-f16 prefill | Outcome |
|---|---|
| 2,048 + 256 vs irregular, reference GEMM | Failed twice, first sampled difference at 1,568 |
| 2,048 + 256 vs irregular, GEMM 1.0.2 | Failed at the same sample |
| 2,048 + 256 vs irregular, reference with `PF_ATTN_PAIR=0` | Both repetitions exact |
| 2,048 + 256 vs 1,024 + 1,024 + 256, paired attention on | Both repetitions exact |

The irregular split changes which queries share a pair. This implicates paired attention
on this build. The experiment does not establish a cache overwrite or a quality impact.
Retain the strict test. Investigate how `pf_pair_union` groups cells when an odd boundary
moves a query between pairs. Compare per-query partials before changing the production path.

## Where to look next

The three-column profile attributes 1,235 µs (15.73%) to routed IQ4_XS, 393 µs (5.00%)
to `gdn_delta_win` and 329 µs (4.19%) to `attn_sparse`. The 2,048-token profile at depth
6,144 took 413.2 ms of GPU time. Fused expert gate/up used 70.30 ms (17.01%),
`pf_gdn_delta` 54.88 ms (13.28%) and paired attention 45.68 ms (11.06%).
A 10% reduction in `pf_gdn_delta` alone would save about 5.49 ms if all other costs held.
This is a target for a future shape parameter, not a measured improvement.

## Follow-up on the same rented card

The 410.0 ms control and every timing below are from DEGIMA. The local XTX was reserved
for a future pre-merge check. Results are GPU time for one 2,048-token chunk starting at
position 6,144 on the same cloud XTX with automatic clocks. These single profiles are
diagnostic. They cannot establish a speedup or predict local throughput.

| Build | GPU time |
|---|---:|
| Original paired attention | 410.0 ms |
| Separate query selections, original loads | 423.7 ms |
| Separate selections, vector loads | 413.3 ms |
| Integrated `independent-prefill` build | 412.5 ms |
| Integrated default paired control | 409.3 ms |

The final independent build took 3.2 ms more than the fresh default control (+0.78%).
It remains opt-in. The default paired-attention and GDN SPIR-V files were byte-identical
to the original files. No server setting or production workgroup choice changed.

The original kernel also failed a narrower reproduction. Holding the first 2,048 tokens
fixed and splitting the last 256 into 101 + 155 caused the first sampled difference at
2,149 and mismatches at all 16 following positions. The independent build passed both
that case and the original irregular split with zero sampled residual or tail mismatches.
A query now reads its own ordered blocks and valid tail. Its 17 partials can hold all
2,051 possible cells. The previous union could move a block between partial sums when the
neighboring query changed. These tests establish repeatability for the tested splits.
They do not prove equivalence across all prompts, contexts or tiered cache configurations.

The separate 509-token comparison against sparse attention passed its four-layer tolerance.
Median relative L2 error was 6.85e-5 on the first chunk and 6.90e-5 on the sixth. The
worst token reached 2.45e-2 at position 2,936. This tolerance check is distinct from
the exact same-build boundary comparisons.

### GDN workgroup results

Eight alternating rounds per process measured a 2,048-token chunk from position zero.
Each candidate matched all 64 MiB of residual bytes in both warmups. All shapes kept
wave32 and eight state rows per wave. No spills were reported.

| Threads | Full-chunk gain against 128 |
|---:|---:|
| 32 | +0.042% |
| 64 | −0.078% |
| 256 | −1.617% |
| 512 | −1.638% |

Keep 128 threads. The tuner now includes these measurements and a second padding check
at position 2,149. See `bench/results/KT-20261211-boundary/` for the raw evidence.
