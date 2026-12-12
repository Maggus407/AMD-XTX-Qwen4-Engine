# Test runtime audit, 12 December 2026

**Use one cold prompt per build and context for repeated decode checks, then verify reuse on every repeat.** Keep cold prefill, cache recovery, numerical parity and release measurements separate. For retrieval, the existing occasional-check policy in [the protocol](../bench/PROTOCOL.md#needle-retrieval-todo-nr-an-occasional-check) already keeps the half-hour run out of the edit loop.

## Follow-up on the local XTX

The initial audit used archived logs. The follow-up used a fresh loopback server per row and mode,
the same release control binary, automatic clocks and 2,048-token prefill chunks. Each case had one
greedy response and three samples. Times sum request wall time, excluding server startup and placement.

| Boundary | Context | Default four requests | With `--warm-repeats` | First sampled prompt processing |
|---|---:|---:|---:|---:|
| 32K before | 131,072 | 12.82 s | 6.80 s | 6,114 → 2.60 ms |
| 125K across | 131,072 | 49.28 s | 25.08 s | 24,140 → 3.17 ms |
| 250K after | 262,144 | No fresh control | 54.79 s | 3.22 ms warm |

All 20 requests found their secret. For the eight matched pairs, all recorded answer fields, token
counts, spans and outcome classes agreed apart from cache usage. The client truncates recorded answer
text at 400 characters. Both controls already reused seeds 2 and 3. The new mode saved one full
prefill per boundary, 30.22 seconds across the two matched cases. At 250K the first request took
53.20 seconds of prefill, then all three repeats reused 249,612 tokens each. The 250K case used
the historical six-size NR2 list. A CPU check overlapped the tail of that run. These are diagnostic
observations, with no claim about kernel speed or a measured whole-suite reduction.

Local records are under `bench/results/test-runtime-20261212/`. See the [commands and cache
semantics](../bench/PROTOCOL.md#needle-retrieval-todo-nr-an-occasional-check). The default path
keeps greedy boundary requests cold. The optional mode also allows cross-case prefix reuse.
Keep the default for cold correctness checks.

For everyday edits, `./check.sh --quick --offline --locked` took 3.07 seconds with cached builds,
147 passed, 113 ignored and 11 explicitly filtered out. This skips expensive CPU parity work,
including the PLE comparison. The normal check and CI still run their original coverage.

## Earlier audit

The remaining sections describe the evidence and estimates that motivated the changes.
The archived costs are not additional savings on top of the measurements above.

## What dropped from about 63 seconds to 12 milliseconds

The closest match is [the tiered 262,144-context run](2026-12-12-tier-and-submit.md#deep-prefix). I rechecked the four saved launches with `bench/results/KT-20261212-tier/check-deep.py`. Each processed 249,978 prompt tokens on seed 1 and reused 249,977 on seeds 2–5. The candidate's median time to first token was 62.988 seconds cold and 12.41 milliseconds warm. Generating all 512 tokens still took about two seconds per warm request. Four launches took 5 min 4 s overall.

At that rate, **four avoided prefills save about 4 min 12 s per five-seed launch** versus five cold requests. This is an estimate. The tiered run already took that saving. A different binary or a fresh server needs its own first prefill. A new prompt can reuse only a matching prefix available in the session.

For a decode comparison on a dedicated, already running server with enough context, use the existing client from the repository root.

```sh
cargo run --release --locked -p benchrun --bin bench-endpoint -- \
  --url http://127.0.0.1:18090 --prompts long250k --warm \
  --seeds 5 --n 512 --expect-prompt-tokens 249978
```

Check the actual counts for this workload and template. Require zero cached on seed 1 and one new token on each repeat. Report cold and warm time to first token separately. Compare the same seed across builds, including output hash, completion length and draft counters. The [client](../crates/benchrun/src/bin/bench-endpoint/main.rs) previously checked only the sum.
It now verifies one new token on repeats when both warm mode and expected counts are supplied. The unrelated novel warm-up and the in-process example's `--warm-ring` do not prime the long prompt's K/V cache.

## Where the 32 minutes went

The NR2 engine full run took 32 min 42 s by the timestamps in `bench/results/NR2-20261211/summary.txt`. Grouping `engine-full.jsonl` by border and seed gives the following totals. Wall time sums individual requests, excluding setup between requests.

| Requests | Count | Wall seconds | Prompt seconds | Zero cached |
|---|---:|---:|---:|---:|
| Ordinary, greedy | 58 | 891.72 | 882.93 | 19 |
| Ordinary, sampled repeats | 174 | 30.28 | 0.51 | 0 |
| Chunk boundary, greedy | 9 | 255.19 | 253.47 | 9 |
| Chunk boundary, sampled repeats | 27 | 768.65 | 759.72 | 27 |
| Total | 268 | 1,945.84 | 1,896.64 | 55 |

Prompt processing accounts for 97.5% of request time. The 250K cases alone account for 19 minutes. Removing sampled runs everywhere would sacrifice 174 ordinary repeats to save just 30 seconds beyond dropping the boundary repeats.

**The boundary repeats are the first place to investigate.** [The current client](../tools/needle.py#L335) intends one cold read followed by three cached samples. I verified the outgoing cache flags with a mock. [The server](../crates/server/src/engine_worker/run.rs#L119) gives a cache-disabled request a temporary session with no checkpoints or parking. That greedy request cannot prime seed 1. Seeds 2 and 3 should be able to reuse seed 1. The archived run used a modified client and saw zero reuse on all 27 samples. Its records do not establish that all 27 misses persist today.

The historical seed 1 rows cost 253 seconds of prompt work across nine boundaries.
That is an estimate of the opportunity if all nine behave like the fresh probes. The other
506 seconds on seeds 2 and 3 cannot be counted again because those repeats already hit
the cache in both fresh controls. The 174 non-boundary samples together cost just 30 seconds.

The paired llama.cpp run also merits a correction to the protocol's explanation. The two llama JSONL files show all 207 sampled repeats reused over 100 tokens and together spent only 10.6 seconds in prompt processing. The 69 greedy requests spent 2,824 seconds there. Reuse across changed prompts was poor. Reuse across identical prompts worked. Rerunning the external baseline is most useful when a fresh comparison is required.

## Choose a check by change

| Change | First check | Wider evidence to retain |
|---|---|---|
| Host logic, API, parser | Run the affected crate and test target, e.g. `cargo test --release --locked -p server --lib` | Workspace checks before integration, explicit model parity when relevant |
| Decode or kernel shape | Focused correctness test, then repeated decode on the same tokens | Fresh baseline and candidate, reverse order, identical output checks, cold release protocol |
| Prefill, K/V, checkpoint or tier behavior | Probe the affected boundary, including cold, repeat and edited prefix. Assert counts | Actual target depth and layout, including tiered 262K when affected. A short prompt at a large context limit does not exercise deep history |
| Retrieval after a batch | `--suite gate --max-size 16000` selects 8 cases. `--suite gate` selects 24 at 16K, 64K and 125K | Full matrix when warranted, including the 250K cases. Keep an external comparison occasional |
| Release performance | Standard cold copy, long and reason, five seeds each | Preserve zero cached tokens, pinned clocks, matched settings and [XTX comparison](../bench/PROTOCOL.md#xtx-regression-check) |

### Two ways a quick run can give false confidence

* **Retrieval coverage.** The previous runner could report success after an empty selection, failed
  placement or isolated request error. These now fail. The historical preflight used `--only border`,
  which previously matched zero IDs and now selects nine. The full default includes 200K and has
  77 cases. NR2 specified `--sizes 4000,16000,32000,64000,125000,250000` and selected 67.
* **Local versus CI coverage.** [check.sh](../check.sh) runs release workspace tests. Local [file discovery](../crates/gguf/src/locate.rs) can activate expensive CPU tests even without a GPU. In the saved December 11 workspace log, incremental, parity, video, vision tower, image logits and tokenizer comparison took 406.13 of 409.73 seconds summed across test binaries, excluding build time. Running those same six compiled binaries with unavailable fixture paths took roughly 1–5 ms each and reported passes despite early returns. Make fixture-dependent checks explicit and require their inputs in the dedicated parity run. Keep coverage counts separate. The [tokenizer comparison](../crates/tokenizer/tests/vs_llama.rs#L11) starts a reference process per case, a candidate for batching or versioned expected IDs.

## Verification

The two needle self-tests, offline client regression tests and quick workspace check passed.
The saved deep comparison passed its checks for all 20 historical responses as well.
The full parity suite and complete retrieval matrix were not rerun.
