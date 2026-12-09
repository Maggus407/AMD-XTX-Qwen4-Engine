# Math and inference outside the engine

8 December 2026 · Updated 9 December 2026 · AMD-Engine · Qwen4-35B-A3B on RX 7900 XTX

**The best way to make this setup finish sooner is to give the tuned engine less work per task.** For coding sessions, keep the prompt prefix reusable and make new tool results smaller before they enter the conversation. For math and benchmark analysis, give the model a typed CPU tool that can compute and verify several results in one call. Keep reasoning effort on high for this model. Judge work reduction by wall time per correctly completed task.

## Measured CPU cost of preparing a follow-up

The chat API now reuses token IDs for exact text spans between `<|im_start|>` markers. An exact match can survive edits elsewhere in the history. At startup the cache checks that the GGUF's special-token vocabulary makes this a safe boundary. It retains up to 4 MiB of text and IDs from the latest eligible request, with a cap of 4,096 spans. Short prompts, oversized prompts, concurrent callers while the cache is in use, and `cache_prompt: false` use the full tokenizer. [Cache](../crates/server/src/api/prompt_tokens.rs) · [Request preparation](../crates/server/src/api/prepare.rs)

| CPU request preparation, median | Full tokenization | Reuse |
| --- | ---: | ---: |
| Captured Qwen Code patch request, 12,557 tokens | 2.38 ms | 0.70 ms |
| 128,022-token follow-up | 19.23 ms | 0.48 ms |
| 250,002-token follow-up | 38.47 ms | **0.95 ms** |
| Cold 249,978-token request | 38.33 ms | 41.33 ms |
| Sum across 64 growing file-read requests | 829.64 ms | **76.39 ms** |

On the Ryzen 9 7950X, all **852 timed preparations** returned identical rendered bytes and token IDs across the two paths with high reasoning effort. The timing starts with parsed JSON and includes message normalization, template rendering and tokenization. Six passes alternated the order of the two paths. The 128K and 250K cases used a constructed follow-up to the project's long prompts. The growing conversation used the recorded arguments and text from G2's first 64 successful file reads, one read per turn, ending at 173,051 tokens. It saved **0.75 s** of CPU time. The cold 250K request paid **3.00 ms** to populate the cache. [Integrated replay data](../bench/results/prompt-replay-20261208/server-prepare.tsv) · [Replay runner](probes/prompt-cache/run.sh)

The HTTP integration test compared the worker's token IDs with full tokenization for an initial request, a repeat, a cache opt-out, an edited history and concurrent chats. It used the real model tokenizer and a scripted worker. The replay times cover request preparation only. [HTTP test](../crates/server/tests/http.rs)

## Where the recorded coding session spent tokens

The proxy kept request counts. The separate Qwen Code client stream kept tool calls, file-read text and visible reasoning. Its 124 assistant turns align with the 124 HTTP completions. All 123 batches of tool results also match the consecutive request message-count increments. This makes two other costs measurable on the recorded task. [Client stream](../bench/results/G2-20261208/qwen.jsonl) · [Request records](../bench/results/G2-20261208/requests.jsonl) · [Replay results](../bench/results/prompt-replay-20261208/g2.json)

- **Visible reasoning accounted for about 51% of completion tokens.** Retokenizing the thinking bodies gave 32,226 tokens against 63,084 server-reported generated tokens. Counting each body separately excludes markup and can differ at token boundaries. Two verification turns alone contained 9,035 and 7,003 visible reasoning tokens and took 37.6 and 29.2 seconds across their complete requests.
- **31 of 103 recorded file reads repeated the same arguments and identical text.** Their bodies contained 87,608 tokens. In a fixed-action replay, replacing them with short references to the original tool calls costs 1,364 body tokens, a difference of **86,244** if the originals remain accessible. Every repeated read crossed at least one history clear since its previous identical read. A policy that invalidates references on every clear would have replaced **zero**. This replay counts tool-body tokens only. It gives no measured task speedup, and retaining the originals can increase context depth. [Audit script](probes/prompt-cache/read_replay.py)

## What the 256K session measured

The controlled T4 run reached 305.7 tok/s on the shallow copy workload with a 262,144-token window and 260.4 tok/s median at 249,978 populated tokens across two seeds (249.6 and 271.2). In the separate G2 Qwen Code session, with the same window and 219,960 tokens maximum observed depth, qualifying replies averaged 246–254 generated tok/s across the 120K–220K depth bands. Those rates use whole request time and are lower bounds on decode throughput. G2 was one documentation task at high effort. [T4 results](../bench/results/T4-20261208/analyze.txt) · [G2 analysis](../bench/results/G2-20261208/analyze.txt) · [T2 and G2 notes](../TODO.md)

| Recalculated from the G2 request log | Result |
| --- | ---: |
| Chat requests and time inside them | 124 / 445.8 s |
| Logical prompt tokens / cached tokens | 14.48M / 14.00M (96.7%) |
| Fresh prompt tokens | 482,651 |
| Fresh tokens on the two requests after history clearing | 168,463 (34.9% of fresh tokens) |
| Whole request time for those two requests | 66.1 s (14.8% of in-request time) |
| Tokens generated by the five longest replies | 38,969 (61.8% of all generated tokens) |

Qwen Code cleared 32 old tool results twice in G2. The recorded configuration then disabled this size-based clearing, so 66.1 s describes the two old-run requests and cannot be booked as a new saving. G2 ended before full compaction. Its roughly one second between requests also leaves little room for faster tool execution on this particular trace unless batching removes model turns. [G2 request log](../bench/results/G2-20261208/requests.jsonl) · [G2 configuration and follow-up](../TODO.md)

**Fix the measurement before the next A/B.** The server at the G2 commit emitted a finish event with `timings`, followed by a separate event with `usage`. The proxy scans backward and stops at the first event containing either field, so it captures usage and drops timings. All 124 saved chat requests have empty timings. A synthetic replay of the proxy's parsing block reproduced the loss. Have the bench collector capture both events independently, then use `prompt_ms` and `predicted_ms` for prefill and decode. The proxy's first byte is a transport timestamp. [G2 proxy](../bench/results/G2-20261208/proxy.py) · [Server stream](../crates/server/src/api/chat.rs#L303) · [Server timing fields](../crates/server/src/api/report.rs)

## 1. Reduce prefill with append-only tool results

For each request, fresh prefill tokens are `U = P − C`, where `P` is prompt length and `C` is the prefix the server actually reuses. If a history edit removes `R` prompt tokens and forfeits `L` reusable tokens, the change in fresh work is `L − R` for that request at fixed subsequent inputs. Removing 20K tokens while losing an 80K-token hit adds 60K fresh tokens. At 2,500 prefill tok/s that is roughly 24 s of extra prefill. The true session trade-off also includes subsequent reuse, decode depth, compaction, and any additional tool calls. [Physical Cost of Context, Nov 2026 revision](https://arxiv.org/abs/2610.34763) · [T4 prefill rates](../bench/results/T4-20261208/analyze.txt)

Change the tool's first response. For builds and tests, send exit status, counts, and the first occurrence of each distinct diagnostic with file and line. Keep the full output under a result ID and expose exact range retrieval. For file reads, return requested spans with path, line numbers and a file revision identifier. Keep those responses stable once appended. These are exact projections of the original results, but the model sees less evidence and can take a different path. Saving 10K genuinely fresh tokens is about **4–5 s of prefill** at the two deep T4 rates, before any follow-up reads. [T4 prefill rates](../bench/results/T4-20261208/analyze.txt)

The November revision of *The Physical Cost of Context* reported that one rolling history policy cut logical prompt volume by 33.3% while raising uncached prefill by 608.5% and wall time by 36.9% in its mini-SWE-agent comparison. July's CoACT instead compresses observations before they enter history and reported 33% lower average total token use on its SWE-bench Verified sample with a trained compressor. The comparable experiment here is deterministic projection with full-result retrieval, scored on uncached work, recovery reads and task success. A November preprint, *Context Has a Price*, separately shows why follow-up actions and cache state must be included in the comparison. [Physical Cost of Context, Table 2](https://arxiv.org/html/2610.34763v1) · [CoACT, Table I](https://arxiv.org/html/2607.02911v1) · [Context Has a Price](https://arxiv.org/abs/2611.22238)

## 2. Execute exact math on the CPU

Prototype one typed, read-only tool for the math this project already repeats. Accept a list of operations and return compact results in one call. Useful first operations are exact ratios and unit conversions, percentile and median calculations with a named interpolation convention, grouped benchmark statistics, and validation of numerical claims against result files. For example, a comparison can return sample count, both medians, percentage delta and the spread in one result. Preserve byte counts as integers, distinguish GB from GiB, and round only when formatting. Restrict symbolic evaluation to a bounded expression format if users need algebra.

For a pure calculation with already structured inputs, return the computed result directly. When the model must interpret a question or explain a result, keep that part in the model and run the arithmetic through the tool. A tool call breaks even when:

```text
avoided decode tokens / decode rate
  > CPU execution + extra turn overhead + extra fresh tokens / prefill rate
```

Count the generated tool arguments and follow-up answer when calculating avoided decode tokens. At 250 tok/s, 200 net avoided decode tokens are worth 0.8 s before the costs on the right. Batch small calculations in one call and use the exact-result path where the caller already knows the operation. PAL established the program-and-execute approach. SymCode at EACL 2026 reported accuracy gains of up to 13.6 percentage points on its math benchmarks with symbolic execution. ACL 2026's *Beyond Accuracy* found that tool-call count alone misses the costs of long results and cache eviction. These results motivate an accuracy and latency comparison on the project's own arithmetic tasks. [PAL](https://arxiv.org/abs/2211.10435) · [SymCode](https://aclanthology.org/2026.findings-eacl.76/) · [Beyond Accuracy](https://aclanthology.org/2026.acl-long.339/)

## Compiler and cache research

- **Protocol grammars.** XGrammar-2 (2026) compiles reusable grammar fragments for dynamic tool schemas. Consider schema-keyed compilation only if structured output becomes a requirement and schema work or invalid-call retries show up in the trace. Generation-time masking would need a sampler integration, so the first relevant comparison is the existing forced-call path and API-side validation. [XGrammar-2](https://arxiv.org/abs/2601.04426) · [Forced-call implementation](../crates/server/src/api/prepare.rs#L127)
- **Tensor algebra.** EquiForge (September 2026) uses equality saturation to search algebraic and tiling alternatives. One example moves a row scale across a matrix multiplication, `(sX)W = s(XW)` in real arithmetic, enabling fusion. The reported gains use NVIDIA hardware, generated kernels, and a relative output error tolerance of 0.01. Moving the scale can change rounding or intermediate ranges, and the paper's mHC comparison uses `torch.compile` as its baseline. Its numbers give no runtime estimate for the tuned Vulkan shaders. For the parallel Mesa A/B, treat numerical parity and end-to-end timing as the acceptance tests. The repository already has a procedure for comparing the existing shaders across ACO versions. [EquiForge evaluation](https://arxiv.org/html/2609.12330v1) · [Local compiler audit](../bench/results/P1-20261208/README.md)
- **Hybrid-state compression.** AutoCache (2 December 2026) combines low-rank reconstruction, quantization and entropy coding and reports 222.6× whole-cache compression on Qwen3.5-9B on RULER at 32K. That is a storage result under a benchmark accuracy target. Applying the technique to live state would touch the engine's sparse attention and gated-delta recurrent paths. Its relevance outside the engine would be a parked or persisted snapshot, if restore time and memory pressure later justify that work. [AutoCache evaluation and byte accounting](https://arxiv.org/html/2612.03651v1) · [Local model architecture](00-context-and-targets.md)

## First comparisons

1. **Validate telemetry offline.** Feed a synthetic finish event and usage event to the benchmark collector. Confirm both survive. In card runs collect fresh and cached prompt tokens, server prefill and decode time, time to first generated token, tool time, total time and final task outcome.
2. **Measure context policy under current settings.** Compare full tool results with compact first responses and exact result retrieval. Use the same task set, model and 256K route, with independent cache state per arm. Include the G2 read-heavy task, an edit-and-test task, and a run that crosses full compaction. A fixed tool-output replay isolates token and cache effects. Live tasks with the same acceptance tests capture retries, changed actions and patch quality.
3. **Measure CPU math at high reasoning effort.** Compare model-only versus typed CPU math on the same fixtures. Require exact numerical answers on fixtures and the same task acceptance criteria across both versions. Count fallback calls and report time per successful task.

The prompt preparation timings come from the CPU replay. G2 and T4 figures come from the archived card runs. The repeated-read calculation holds the recorded actions fixed.
