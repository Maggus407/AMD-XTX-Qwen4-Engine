# AMD-Engine review, 11 December 2026

**Keep the RX 7900 XTX and Unsloth UD-IQ4_XS as the default.**
Host checks passed. The second XTX now has a separate baseline for testing relative
changes on the rental. Neither XT card has a verified inference result. Confirm changes
that affect local performance with the [XTX regression check](../bench/PROTOCOL.md#xtx-regression-check)
and warm-cache replay on the development machine.

The review covered the current working tree, including in-progress multi-sequence changes.
It focused on model admission, weight placement, prompt and image reuse, HTTP request
handling, dependencies and build integrity. No shader source changed.

## RDNA3 memory fit

The device picker already recognized RADV Navi31 and Navi32. The main obstacle was the
19.10 GiB of weights before K/V, states, scratch, the desktop or reserve. Reducing context
alone cannot free weight memory. Device-name matching now prefers a complete model suffix
so a request for a 7900 XT can select it even when a 7900 XTX appears first. Use a numeric
index to disambiguate cards.

| Card | Experimental layers in RAM | Weight VRAM including BAR | Extra GPU-visible host RAM | Evidence |
| --- | ---: | ---: | ---: | --- |
| RX 7900 XTX | 0 by default | 19.10 GiB | 0 | 911 GPU checksums matched on the rental |
| [RX 7900 XT, 20 GB](https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xt.html) | 12 | 14.22 GiB | 4.88 GiB | Checked on an XTX only |
| [RX 7800 XT, 16 GB](https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7800-xt.html) | 22 | 10.16 GiB | 8.94 GiB | CPU plan verified, host budget too small on rental |

These examples leave roughly 5.8 GiB of nominal card capacity for everything else. The
actual Vulkan budget can be smaller. The host still needs the 11.5 GB PLE table, runtime
buffers and OS headroom. There is no automatic spill. The [planner](../crates/engine/src/weights/plan.rs)
has a separate zero-layer specialization. Only the three routed expert matrices per
selected trunk block move. The GPU reads them across PCIe, which could make long prefill
particularly slow. The format, shared experts, MTP block and shader math stay unchanged.

## Security and operations

| Priority | Finding | Action and limits |
| --- | --- | --- |
| High for shared deployments | The HTTP service has no authentication or TLS. Caches and timing information are shared within a process. | Kept loopback as the default, added a warning for other binds and removed absolute paths from model metadata. Keep clients trusted. Use separate processes for separate trust domains and an authenticated, rate-limited proxy if remote access is necessary. |
| High | The lockfile used serde_json 1.0.154. Axum enables its raw_value feature and the API parses JSON into Value. | Updated to 1.0.157. The [stack-overflow advisory](https://rustsec.org/advisories/RUSTSEC-2026-0650.html) is relevant to request parsing. Two other version matches involve [RawValue conversion](https://rustsec.org/advisories/RUSTSEC-2026-0649.html) and [boolean map keys](https://rustsec.org/advisories/RUSTSEC-2026-0659.html). Reachability of those two was not established. |
| High | The worker queue had no admission bound. Image limits were applied to the header reader, then decoding reopened the bytes. A fractional token limit could truncate to zero and violate a generation assertion. | Added eight shared POST slots including queued jobs and streaming responses. Excess work receives 503. Reused the limited decoder, checked resize geometry early, capped total image cells at 16,384 per request, and rejected fractional token limits and out-of-range floating-point sampling values. |
| Medium | Image identity in the prefix cache was shortened to 31 bits. Cold requests still consulted and populated the shared embedding cache. | Prefix matching now includes the full process-keyed 64-bit pixel ID, grid and pad type. Incomplete keys cannot contribute a partial hit. Cold requests use private embeddings. These changes do not guarantee erasure or tenant isolation. |
| Medium | Counts by type could miss swapped tensors. Malformed size fields could cause invalid arithmetic or indexing. | Added per-role tensor checks, GGUF range and alignment checks, metadata bounds and PLE geometry checks before inference. Use trusted read-only files. Layout validation cannot establish provenance or prevent changes to files while mapped. |
| Medium | Refused loads started large prefetches. Shared device and BAR budgets could omit the embedding. Upload read errors could leave arenas allocated. | Budget checks now precede PLE prefetch, combine shared heaps and check host placement headroom. The loader releases completed arenas and drains staging on upload failure. Later decoder allocations can still fail if budgets change. |
| Medium | CI unpacked a downloaded shader compiler without checking its contents. | Pinned the SHA-256 and verified the downloaded archive against [Khronos release metadata](https://github.com/KhronosGroup/glslang/releases/tag/16.6.0). |
| Low | Usage accounting could include discarded speculative tokens and omit the forced reasoning close. | The reported token sequence now follows the tokens sent to the sink. |

**Remaining limits.** The 64 MiB request-body cap and admission count do not provide a
global byte limit or connection deadline. Slow clients and simultaneous large requests can
still consume substantial resources. See [OWASP API4](https://owasp.org/API-Security/editions/2023/en/0xa4-unrestricted-resource-consumption/).
A cold request bypasses shared image reuse but does not purge prior sessions. Idle unload
releases GPU state while the HTTP application's tokenizer span cache can remain in RAM.
Health reports liveness and load state. It cannot certify readiness after a device fault.

## Additional Qwen4-35B-A3B quants

The current quant uses nine internal tensor formats. The original and updated MTP shards
both matched all 912 tensors. The [loader](../crates/model/src/verify/layout.rs) now checks
the name, dimensions, type and shard of each role at open. The
[CLI](../crates/cli/src/main.rs) can inspect candidates without starting a GPU workload.

```sh
cargo run --release --locked -p cli -- --model /path/to/first-shard.gguf quant-check
```

1. For the next quant, compare the tensor report with UD-IQ4_XS. Prioritize a layout
   that already has kernels for every changed role. Decode matrix-vector support alone
   is insufficient. Verify prefill, routed experts, output and shortlist, PLE and MTP.
2. Select an explicit layout at load time and specialize recorded commands. Keep new
   branches, conversions and allocations out of the existing XTX token loop. If necessary,
   isolate a slower general implementation in a separate build.
3. Validate each new layout against its own CPU reference, then run the logit gate and
   seeded generation with cache reuse and speculation. Keep rejecting unknown layouts.
4. Compare the original XTX quant before and after the change. Reject a repeatable slowdown
   even if another card or quant benefits. Inconclusive timing leaves the release on hold.

## Verification

- The initial checkout failed the line-count and format checks. Split sizing, constructors,
  buffer layout and planning into smaller modules without raising lint limits.
- Final CI-style `./check.sh --locked` with model paths pointing to absent fixtures reported
  156 passed, 110 ignored, zero failures. Model-dependent tests can return early in that mode.
  With the real fixtures, `./check.sh --locked --exclude reference` passed 143 tests.
  The full CPU reference suite ran earlier, and the final real-model llama.cpp CPU parity
  test passed again. These counts overlap.
- The model placement test checked 41 settings with and without BAR placement, all 911
  main-shard tensors, alignment, coverage, non-overlap and arena bounds. Both model shards
  and the vision projector matched the SHA-256 values in the README.
- HTTP tests covered cold requests, image handling, invalid inputs, saturation, disconnects
  and recovery. The release binary passed a loopback health, metadata and shutdown check
  with 12 host layers and no GPU load. A request for 41 layers exited with an error.
- Compared 153 registry package entries in Cargo.lock with a downloaded
  [RustSec database](https://github.com/RustSec/advisory-db) snapshot. Reviewed compound
  version ranges manually. No remaining affected version was identified. A pattern scan
  of exportable files found no common private-key or API-token signatures. Neither check
  covers private logs, repository history or every possible secret.
- Tested the offline benchmark comparator with a recorded run and altered copies.
  It flagged slower decode, slower prefill and higher first-token latency. It refused
  incomplete runs, changed output hashes and changed placement. These were tool tests.

## Second XTX test

The rental provided a Radeon RX 7900 XTX, Mesa RADV 26.2.4, a 256 MiB BAR, PCIe 4.0
×16, 16 GiB of system memory, no swap and a 0.7 CPU quota. The driver exposed a
7.513 GiB Vulkan host heap. GPU clocks stayed on automatic. The server could not lock
the 11.5 GB PLE table into RAM. I warmed the file cache before each endpoint sweep.
These results can flag problems but cannot clear the local speed gate.

I built the baseline and a snapshot of the working tree locally with the same toolchain.
The snapshot included ongoing multi-sequence changes. I used the same benchmark client,
verified both model SHA-256 values, and kept both endpoints on loopback. A subsequent
source-only split moved the resident memory reporting method into its own module.
The [second-machine instructions](../bench/PROTOCOL.md#testing-on-a-second-xtx)
describe how to transfer a build without the repository, model or private logs.

All four device checks passed, including wave32 and wave64 reductions and transfers
on all three heaps. The quant check matched all 912 tensors. The default upload took
26.60 s and placed all 911 main-shard tensors in 10 device arenas. The embedding did
not fit the small BAR. CPU and GPU hashes agreed for all 19.097 GiB of weights.

### Default XTX comparison

The order was baseline, candidate, candidate, baseline, with the functional tests
between the two pairs. The baseline was local commit `f67b82a`. The stripped binary
SHA-256 prefixes were `87305eea5b17` and `670b8c0eea46`. Each fresh server used one
sequence, 131,072 context, Q8 K/V, two drafts and zero host layers. After a 64-token
warm-up, each run used seeds 1–5 with 512 generated tokens per prompt, temperature 1,
top-p 0.95 and top-k 20. The numbers below are medians, always baseline → candidate.

| Pair | Prompt | Decode tokens/s | Prefill tokens/s | First token (ms) |
| --- | --- | ---: | ---: | ---: |
| 1 | Copy | 119.2 → 157.7 | 3,702 → 3,814 | 361 → 351 |
| 1 | Long | 148.1 → 157.7 | 4,335 → 4,166 | 4,508 → 4,690 |
| 1 | Reason | 153.1 → 165.7 | 2,493 → 2,467 | 183 → 175 |
| 2 | Copy | 160.0 → 142.2 | 3,878 → 3,510 | 345 → 384 |
| 2 | Long | 164.8 → 147.8 | 4,329 → 4,312 | 4,514 → 4,532 |
| 2 | Reason | 165.7 → 154.7 | 2,795 → 2,541 | 154 → 170 |

All 60 cold requests reported zero cache hits. For every prompt and seed, all four
runs agreed on output hash, length and finish reason. Draft acceptance was 73.5%,
76.1% and 73.2% respectively on all runs. The sampled VRAM range was 21,584–21,586
MiB and GTT stayed at 78 MiB on both builds. All four seven-request text replays
matched in message hashes and cache counts. Repeat latency varied from 20–25 ms on
the baseline and 22–43 ms on the candidate.

**The original cloud timing comparison was inconclusive.** Decode changed direction with run order. Long prefill was
3.9% and 0.4% slower, reasoning prefill 1.0% and 9.1% slower. The rental showed
CPU throttling and variable PLE gather times. The strict comparison tool rejected
the automatic clocks. These tests cannot separate measurement noise, concurrent
development changes and a regression. Repeat on the free development XTX with
fixed clocks, locked PLE and the normal serving context. Isolate the placement
and cache changes from multi-sequence work if the slowdown persists.

### CPU quota and the MTP head

The original automatic-clock snapshot used the current server build, with two
independent sweeps pooled into ten measurements per prompt. Median decode was
150.5 / 157.5 / 155.2 tokens/s on copy, long and reasoning. Both sweeps used the
updated December 7 MTP block at depth two. Each accepted 4,324 of 5,821 drafts.

The host measured long waits for submitted GPU work. Polling a Vulkan fence consumes
CPU quota. After the quota is exhausted, a thread can remain unscheduled even if
the GPU has completed the work. To test that explanation, I used the frozen source
with just the wait loop replaced by `vkWaitForFences`, then reran the original
binary on the same rental. Neither run moved experts to host memory.

| Same settings, five seeds | Poll | Block |
| --- | ---: | ---: |
| Copy decode, tokens/s | 157.0 | 258.8 |
| Long decode, tokens/s | 164.1 | 264.8 |
| Reasoning decode, tokens/s | 169.2 | 269.9 |
| Copy round p90, ms | 36.0 | 9.1 |
| Cgroup CPU seconds | 52.01 | 5.63 |
| Throttled periods / total | 743 / 743 | 2 / 535 |

CPU counters cover the whole cgroup during endpoint warm-up and the 15 measured
requests. Both builds matched the snapshot's message hashes, draft counts and
seven-step cache replay. The observed 60–65% decode gain addresses a rental-specific
limit. On an unrestricted CPU, blocking can introduce wake-up delays. The normal
build retains the existing loop. The [optional build](../bench/PROTOCOL.md#fractional-cpu-quotas)
selects blocking waits at compile time. No runtime policy check was added.

### Current rental reference (v2)

The packaged feature build ran twice with the frozen benchmark client and the
same settings. All 30 output hashes, draft counts and both seven-step cache replays
matched the polling reference. Throttling fell to 2 of 533 and 5 of 530 periods.
Both feature selections passed 143 host tests each with the reference crate excluded.

| Prompt | Decode, run 1 / run 2 | Pooled decode (tokens/s) | Pooled prefill (tokens/s) | Pooled first token (ms) |
| --- | ---: | ---: | ---: | ---: |
| Copy | 258.5 / 254.8 | 257.5 | 3,908 | 343 |
| Long | 261.7 / 263.9 | 262.8 | 4,354 | 4,489 |
| Reasoning | 266.6 / 266.3 | 266.4 | 3,054 | 142 |

Use the [automatic-clock comparison](../bench/PROTOCOL.md#relative-changes-on-an-automatic-clock-rental)
with this reference on this rental. The local machine has a separate baseline.
Kernel changes may carry over, while quota-sensitive host changes need independent
verification. Re-run the frozen binary when changing hosts.

### Host expert experiment on the rental

The 12-layer upload also matched all 911 tensors, with 14.222 GiB of weights in
VRAM and 4.875 GiB in GPU-visible system memory. A separate inference check used
the candidate for both placements, 65,536 context, Q8 K/V, the 407-token reasoning
prompt, seed 1 and 64 output tokens. The complete response message hashes matched.

| Host layers | Load (s) | Prefill (tokens/s) | Decode (tokens/s) | First token after load (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 26.38 | 2,173 | 169.9 | 202 |
| 12 | 41.00 | 293 | 52.1 | 1,439 |

These are single requests on one XTX. They show that the host route works on
this driver and can cost substantial speed. They do not predict performance on
an XT. Keep the default at zero even when other processes occupy VRAM.

### Cache and recovery

- At 131,072 context the first seven-step replay gave matching message hashes on
  both builds. A repeated 1,307-token prompt and a return after an uncached request
  each reused 1,306 tokens. Editing the beginning or extending the same user message
  gave zero reuse. These short prompts have no 2,048-token periodic checkpoint and
  rewriting the message changes the template before the end checkpoint.
- At 65,536 context the candidate reused 1,306 of 1,355 tokens for an actual chat
  follow-up. First-token latency was 86 ms warm and 396 ms cold. After disconnecting
  a stream, the follow-up succeeded in 105 ms to first token. The three answers matched.
- The projector matched its published SHA-256. All six image-cache requests passed.
  Repeating an image reused 1,058 of 1,059 tokens and skipped the vision encoder.
  A same-size colour change matched only 17 prefix tokens, reused none and encoded
  the new image. A cold request encoded it again. The initial cold request did not
  prime the shared cache. Returning to the first image recovered its original answer.
- After an eight-second idle timeout, health changed to unloaded and VRAM returned
  below 1 GiB. The next request reloaded the vision-enabled engine in 41.85 s and
  generated 64 tokens. Plan for this cold-start cost when choosing an idle timeout.
- Requesting 22 host layers needed 10.062 GiB including the server reserve and staging.
  With 7.498 GiB available, the server returned HTTP 503 and stayed healthy and unloaded.
  Check GPU-visible host memory separately from physical RAM.

## Hardware checklist

1. Save work, free the card and identify the correct index with `--list-devices`.
   Follow the [setup precautions](../docs/setup.md#before-the-first-run). Stop after a reset.
2. For each experimental card, set `AMD_ENGINE_DEVICE` to that index and run the upload
   verification on the free card. Substitute 22 for 12 for the 7800 XT example.

   ```sh
   TEST_HOST_EXPERT_LAYERS=12 cargo test --release --locked -p engine --test load -- --ignored --nocapture
   ```

3. Require zero checksum mismatches. Start with `--ctx 65536 --kv q8` and the same
   `--host-expert-layers` value. Record peak VRAM, host usage, GTT, first-token latency,
   prefill and decode. Compare fixed-seed outputs, cached continuations, edits, cancellations
   and idle reloads against the baseline. Run a separate image test.
4. On the XTX, compare two clean builds on the same configuration. Include a warm
   conversation at the serving depth. Do not publish a speed or support claim from
   placement calculations alone.
