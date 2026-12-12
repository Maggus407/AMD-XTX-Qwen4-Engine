# RX 7900 XTX release comparison at the serving settings

**Keep the current release default.** The opt-in `s256x4` build decoded faster in
all 40 matched 512-token pairs. Cold prefill slowed in both orders on the
249,978-token prompt and in the focused copy test after cache and image requests.
That fails the no-regression requirement. A speedup during generation does not
compensate for a slower first response under this rule.

## What was measured

Two release servers came from the same working tree and locked dependencies.
One used the default features and the other used `engine/xtx-sparse`. Neither
used the kernel tuning harness. The new feature only substitutes the Q8
decode pipeline on a 7900 XTX. It keeps the original large-chunk prefill
pipelines and F16 path. The default build omits the new selection code.
Each candidate launch logged that the XTX pipeline was enabled.

The local card ran one isolated loopback server at a time in temporary
user services, in order original, candidate, candidate, original. We used
the actual route's 262,144 context, 2,048-token prefill chunks and BF16
vision projector. Each launch loaded all 850 MiB of vision weights onto
the GPU and locked 11,250,256 KiB of memory. A load request and warm-up
preceded measurement. The model was Qwen4-35B-A3B UD-IQ4_XS with the
updated MTP head, depth 2, Q8 K/V, 106,496 resident cells and one sequence.
All samples used high clocks and polling waits. The client called the
server directly, so the timings exclude proxy and initial model load time.

This differs from the [tuning run](2026-12-12-tier-and-submit.md), which
used smaller chunks, no projector and an unlocked lookup table. Only
within-run comparisons are meaningful. No live service or route was changed.

## Generation and cold start

Decode figures show min / median / max tokens per second for two launches
of five seeds per setting. The standard prompts were cold for every seed.
The deep test had one cold request and four cached repeats per launch.
The prefill and first-token columns use only cold samples.

| Prompt | Original decode | Candidate decode | Median change | Prefill change | First token, original → candidate |
|---|---:|---:|---:|---:|---:|
| Copy, 1,307 tokens | 290.67 / 299.00 / 307.05 | 301.51 / 309.45 / 318.57 | +3.50% | +0.07% | 262.40 → 262.00 ms |
| Long, 19,505 tokens | 274.22 / 298.10 / 320.74 | 282.55 / 303.01 / 331.18 | +1.65% | +0.66% | 3,843.93 → 3,818.43 ms |
| Reason, 407 tokens | 278.63 / 309.56 / 319.07 | 289.04 / 321.07 / 330.16 | +3.72% | −0.80% | 121.27 → 121.92 ms |
| Deep, 249,978 tokens | 258.17 / 278.25 / 289.42 | 264.65 / 282.64 / 297.20 | +1.58% | −0.53% | 55.418 → 55.713 s |

The standard prompts' prefill differences all changed sign with launch
order. In the deep case the candidate lost 0.52% and 0.54%, putting the
median first token 295 ms later. There were only two cold observations per
setting. These warrant holding the release but cannot identify the cause.
At 249,977 cached tokens the median first token improved from 12.57 to
12.46 ms over eight pairs.

## Correctness and memory

- The isolated sparse kernel test passed all 72 cases, with bit-identical
  partials and a worst chunk maximum error of 5.6 × 10⁻⁷ against f64.
- Generated text hashes, token counts, finish reasons, round counts, drafts,
  acceptance and shortlist misses agreed by seed. The standard suite accepted
  4,324 of 5,821 drafts per launch and the deep suite accepted 1,531 of 1,842.
- All four launches agreed on seven text cache requests, five chat requests
  including disconnect recovery, and six image requests. Replacing the pixels
  at fixed dimensions triggered an encode. Returning to the original image
  reused it.
- Peak sampled VRAM was 23,947 MiB for the original and 23,721 MiB for the
  candidate. Peak GTT was 6,509 and 6,547 MiB respectively. These are whole
  card samples, including other allocations. Both layouts used the same
  prefill scratch size. The VRAM margin was small on this 24 GiB card.

## Cold prefill follow-up

After cache and vision checks each launch received 20 uncached copy requests
with 16-token replies. Across 40 pairs, median prefill fell from 5,126.03
to 5,095.97 tokens/s (−0.59%). Both orders lost speed (−0.71% and −0.61%).
Median first-token time rose from 262.95 to 264.21 ms. Outputs matched.

A separate 131,072 test used 1,024-token chunks, a locked lookup table
and no projector. Four fresh launches in candidate, original, original,
candidate order received 20 cold copies each. The prior 0.04% prefill loss
did not repeat. Median prompt throughput improved from 4,398.39 to
4,401.88 tokens/s (+0.08%), with first token at 304.45 versus 304.06 ms.
The memory lock state differed from the earlier test.

A further fresh-server prefill check at 262,144 encountered varying VRAM
availability. The projector placed between 706 and 788 MiB of weights on
the card, so we excluded those four launches. The primary comparison
above had all 850 MiB on the card in every launch.

For a separate diagnostic we set `--vision-reserve 2048` on four temporary
servers. All four loaded the projector with zero weight tiles on the GPU.
Each ran five cold seeds per prompt with 16-token replies, before any
image or cache replays. Across both orders, prefill fell 1.24% on copy
and 0.90% on reasoning. Both losses repeated. Long prefill changed
direction between orders (−0.83%, +0.75%). This check used different
memory placement from the live route. It reinforces the decision to hold.
The next useful experiment is to trace prefill chunks and the final
partial chunk separately while controlling for launch order and VRAM use.

## Verification and reproduction

Release library tests passed for the candidate (78 passed, 3 ignored)
and original (77 passed, 3 ignored). The GPU partials test ran separately.
All 17 offline tuner and comparison tests passed. Formatting, source length,
Clippy, Ruff and whitespace checks passed. The two-hour soak remains deferred.
GPU clocks returned to automatic. No merge or deployment was made.

See the [release protocol](../bench/PROTOCOL.md#release-check-with-a-vision-projector).
The standard comparison with `--with-mmproj` flagged the first order and
passed the reverse order. The focused and deep comparisons are separate.
Private evidence, binary hashes and analysis scripts are in
`bench/results/KT-20261212-release/`.
