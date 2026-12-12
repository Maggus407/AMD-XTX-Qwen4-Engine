# AMD-Engine

An inference engine for exactly one model on one GPU family:
**Qwen4-35B-A3B** (Unsloth `UD-IQ4_XS` GGUF, arch `qwen4exp`) on the **Radeon RX 7900 XTX** (24 GB).
Rust host, hand-written Vulkan compute kernels (GLSL, RADV), an OpenAI-compatible server.

It exists because a single-purpose engine can be much faster than a general one:

| | llama.cpp (Vulkan, same machine) | This engine |
| --- | --- | --- |
| Decode | 136–147 tok/s | about 300 tok/s |
| Prefill | about 2,200 tok/s | about 5,000–5,250 tok/s |
| Model load, warm / cold page cache | — | 1.5 s / 4.4 s |

Development machine, 131072 context, Q8_0 K/V cache, MTP speculation depth 2, 5-seed medians.
Time to first token: about 53 s for a cold 250K-token prompt, 45–60 ms for a new turn in a running
conversation at any depth. A needle-in-a-haystack suite up to 250K tokens found every needle.
Context sizes: 65536, 131072, or 262144 (the last keeps older K/V history in host memory).

<details>
<summary><b>Measurement details and speed with a full context</b></summary>

**The table above**

- Decode: 305 / 297 / 300 tok/s on three prompts, warm.
- Prefill, cold, with 2,048-token chunks (`PF_MAX_TOK=2048`, as the Qwen Code route runs it): 5,240 tok/s
  on a 1.3K prompt and 5,242 on 20K (medians of 20 seeds), 5,024–5,031 on 128K. The default 1,024-token
  chunks are somewhat slower. With `--prefill split`, the more exact form, it was 2,500–2,750 (measured
  before the latest prefill kernels).

**Full context** (one prompt of that length, then 512 generated tokens; 2 seeds each)

| Prompt length | Server context | Decode | Prefill | Time to first token | llama.cpp decode |
| --- | --- | --- | --- | --- | --- |
| 64K (65,291 tokens) | 131072 | 322 tok/s | 2,654 tok/s | 25 s | 131 tok/s |
| 128K (127,998 tokens) | 131072 | 300 tok/s | 2,460 tok/s | 52 s | not measured |
| 128K (127,998 tokens) | 262144 | 279 tok/s | 2,483 tok/s | 52 s | not measured |
| 256K (249,978 tokens) | 262144 | 260 tok/s | 1,926 tok/s | 130 s | not measured |

The prefill and time-to-first-token columns were measured with `--prefill split`. With the default
(`--prefill f16`) and the current kernels (2,048-token chunks, cold):

| Prompt | Server context | Prefill | Time to first token |
| --- | --- | --- | --- |
| 20K (19,505 tokens) | 131072 | 5,199–5,244 tok/s | about 3.7 s |
| 128K (127,998 tokens) | 131072 | 5,024–5,031 tok/s | about 25 s |
| 256K (249,978 tokens) | 262144 | 4,710–4,712 tok/s | 53 s |

**Time to first token in a running conversation** (`--ctx 262144`, prompt cache on, which is the default)

Only a cold prompt is read in full. A conversation that goes on reads its new tokens:

| Request | Time to first token |
| --- | --- |
| A new turn of 15–62 tokens behind 65K tokens of conversation | 44–55 ms |
| The same behind 250K tokens | 48–59 ms |
| The last turn sent again, at 250K | about 10 ms |
| Back to a conversation that another one had displaced, 128K–247K | 81–169 ms |
| A new conversation on a system prompt already seen (8.2K of 9.8K tokens shared) | 343 ms (about 2 s cold) |
| First request of the process, 466-token prompt, model already loaded | 139 ms |

The model load (about 1.5 s warm) falls on the first request, or on the server's start with `--preload`.

Decode speed depends on the text, because it sets how many speculated tokens are accepted: that is
why the 64K prompt decodes faster than the short ones. A 262144 server is as fast as a 131072 one
while the conversation is short, and slower past about 120K tokens, where it starts reading old K/V
history from host memory.

</details>

## Read this first

- **It can reset your GPU.** One test (`spec_equals_plain`) reset the card several times when run
  next to a desktop session. A reset closes your compositor and everything in it. Save your work
  before the first runs.
- **The default configuration targets 24 GB.** The main weights take 19.10 GiB of VRAM before
  decoder buffers. An [experimental host-memory option](#smaller-rdna3-cards) is available for
  testing on the RX 7900 XT and RX 7800 XT.
- **One model file.** Another quantisation or another model is refused when it is opened.
- **Hardware coverage is limited.** The engine has run on two RX 7900 XTX systems,
  including a [rented XTX with Mesa RADV](research/2026-12-11-rdna3-review.md).

<details>
<summary>More on what is and is not verified</summary>

- The RX 7900 XTX remains the only tested card. The default picker recognizes RADV Navi31,
  Navi32 and Navi33 and chooses the largest device-local heap. Detection alone says nothing
  about whether a particular configuration fits.
- Server, tools and tests no longer assume the development machine's paths; the scripts under
  `tools/` still do (see [Benchmark](#benchmark)).
- The raw benchmark logs are not in this repository; the numbers are quoted in `TODO.md`.

</details>

## Quick start

You need a free RX 7900 XTX on Linux with Mesa RADV, Rust, `glslangValidator` 16.6 or newer, and the
two model shards (32 GB).

```sh
git clone https://github.com/Maggus407/AMD-XTX-Qwen4-Engine.git
cd AMD-XTX-Qwen4-Engine
cargo build --release -p server -p cli

# No GPU needed: prints the model configuration if the files are found and are the right ones.
target/release/amd-engine info

# The server. Nothing touches the GPU until the first chat request, which loads the model.
target/release/amd-engine-server --port 8090 --ctx 131072
```

```sh
curl http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "amd-engine",
  "messages": [{"role": "user", "content": "Write a haiku about VRAM."}],
  "max_tokens": 2000
}'
```

The model reasons before it answers: the reasoning comes in `reasoning_content` and counts against
`max_tokens`, so a small limit can end the reply before any `content` (`finish_reason: "length"`).
`"chat_template_kwargs": {"enable_thinking": false}` in the request skips the reasoning, and
`"reasoning_effort"` (`low`, `high`, `xhigh`), top level or inside `chat_template_kwargs`, sets how
much of it there is.

`"response_format": {"type": "json_object"}` (or `json_schema`) does not constrain the model, but the
answer is cut down to the JSON itself, streamed or not: no code fence, nothing after it.

Endpoints: `/v1/chat/completions` (streaming and tool calls), `/v1/models`, `/tokenize`,
`/apply-template`, `/metrics`, `/slots`, and Anthropic's `/v1/messages` (with `count_tokens`), which
Claude Code speaks. `thinking_budget_tokens` caps the reasoning, as in llama-server. `--reasoning-budget N` gives a
request without one a budget of N tokens, at most three quarters of its `max_tokens`, and `--no-tools-note`
tells a request that has neither tools nor a system message that it has none.

The default is one generation at a time. Experimental `--seqs 2` lets two cached text
requests run together. Image requests and requests with `"cache_prompt": false` run
alone. See [sizing the multi-agent cache](#sizing-the-multi-agent-cache) before
enabling the second slot.

The server admits eight concurrent POST requests across routes, including queued jobs
and open chat streams. When full it returns HTTP 503. Each request may contain at most
16,384 image embeddings in total.

**Keep the service on `127.0.0.1` for trusted local clients.** It has no authentication and
shares prompt and image caches within the process. `"cache_prompt": false` bypasses reuse for
that request. It does not erase earlier conversations. Use separate processes for separate
trust domains.

## Checking another Qwen4 quant

Inference currently accepts only the Unsloth `UD-IQ4_XS` layout. Both known MTP revisions
use it. To inspect another trusted Qwen4-35B-A3B file without opening the GPU, run

```sh
cargo run --release --locked -p cli -- --model /path/to/first-shard.gguf quant-check
```

This checks the model configuration, tensor names, block types, shapes, shard placement and
format counts. A different layout exits with an error. A match does not establish weight
integrity or numerical parity. See the [XTX performance gate](bench/PROTOCOL.md#xtx-regression-check)
for the requirements on future formats.

## Smaller RDNA3 cards

The RX 7900 XTX default keeps the main weights on the card. The experimental server flag
`--host-expert-layers N` puts the routed expert matrices of the first N trunk layers in
GPU-accessible host RAM. The GPU still computes the products. PCIe traffic can slow both
prefill and decode substantially. No card switches to host experts automatically.

| Card | Example flags for testing | Weight VRAM | Additional host RAM |
| --- | --- | ---: | ---: |
| RX 7900 XTX | default | 19.10 GiB | 0 |
| RX 7900 XT | `--ctx 65536 --kv q8 --host-expert-layers 12` | 14.22 GiB | 4.88 GiB |
| RX 7800 XT | `--ctx 65536 --kv q8 --host-expert-layers 22` | 10.16 GiB | 8.94 GiB |

These figures come from the weight placement plan. Leave room for the decoder, K/V cache,
desktop, host lookup table and staging buffers. Check the Vulkan host heap separately.
The server requires another 1.125 GiB of host budget for staging and reserve when placing
experts there. On a second XTX, 12 host layers passed upload verification and a short
generation check, with a large speed penalty. The XT cards have **no hardware validation
yet**. Check `--list-devices`
and use `--device INDEX` on multi-GPU systems.
See the [review and hardware checklist](research/2026-12-11-rdna3-review.md) before testing.

## Setup in detail

<details>
<summary><b>What you need</b></summary>

| Item | Requirement |
| --- | --- |
| GPU | Radeon RX 7900 XTX (24 GB). About 21.7 GiB of VRAM must be free at 131072 context, so the desktop on the same card may hold at most roughly 2.4 GiB |
| OS / driver | Linux with Mesa RADV. Developed on Arch Linux, kernel 7.3, Mesa 26.3.1. The driver must offer `VK_KHR_cooperative_matrix` |
| Host RAM | Developed with 62 GiB. The engine keeps an 11.5 GB lookup table in RAM, and the 20.5 GB weight file sits in the page cache |
| Build tools | Rust 1.99.1 through `rustup` (pinned in `rust-toolchain.toml`), the Vulkan loader, and `glslangValidator` from glslang 16.6 or newer (package `glslang`). Ubuntu 24.04 ships 15.1, which fails on one kernel: take the release from <https://github.com/KhronosGroup/glslang/releases> |
| Model | Both shards of `Qwen4-35B-A3B-UD-IQ4_XS`, 32 GB together (see "Get the model") |

</details>

<details>
<summary><b>Get the model</b></summary>

The files are Unsloth's, from <https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF>. Put them into one
directory:

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20,516,282,464 | `9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832` |
| `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `Qwen4-35B-A3B-mmproj-BF16.gguf` (only for image input) | 902,822,144 | `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e` |

The engine looks for the first shard in `./models/`, `~/.local/share/amd-engine/` and `~/Downloads/`;
`--model FILE` or `AMD_ENGINE_MODEL=FILE` names any other place. The second shard is found beside
the first.

The first shard changed on 2026-12-07, when Qwen replaced the draft (MTP) block; the hash above is
the file since then. A download from before (`513d029c…`) runs too, with fewer accepted drafts and
so a lower decode speed; `amd-engine info` says which one a file is.

</details>

<details>
<summary><b>Before the first run</b> (free the card, pin the clocks, check the upload)</summary>

1. **Free the card.** Stop every other program that holds VRAM (other model servers, games). Check
   with `cat /sys/class/drm/card*/device/mem_info_vram_used`.
2. **Pin the GPU clocks** for full speed (as root; it returns to `auto` after a reboot). Find the
   7900 XTX's `cardN` first: on the development machine it is `card1`, and the scripts in `tools/`
   assume that.
   ```sh
   echo high | sudo tee /sys/class/drm/card1/device/power_dpm_force_performance_level
   ```
3. **Check the upload** on an otherwise free card. This compares a GPU hash of each weight with
   the file. For experimental placement, prefix the command with `TEST_HOST_EXPERT_LAYERS=12`
   or the layer count you plan to use.
   ```sh
   cargo test --release -p engine --test load -- --ignored --nocapture
   ```
4. Optional: let the server lock its lookup table in RAM (`ulimit -l unlimited`, or
   `LimitMEMLOCK=infinity` in a systemd unit). Without it the server prints "n-gram table not
   locked" and still works. The table takes about 11 GB of RAM while the model is loaded.

   In a `systemctl --user` unit that line alone does nothing, because your user's own limit (often
   8 MB) caps it. Raise that too, then log in again:
   ```sh
   sudo mkdir -p /etc/systemd/system/user@$(id -u).service.d
   printf '[Service]\nLimitMEMLOCK=infinity\n' | sudo tee /etc/systemd/system/user@$(id -u).service.d/memlock.conf
   sudo systemctl daemon-reload
   ```

</details>

<details>
<summary><b>Server options</b></summary>

`amd-engine-server --help` lists every option; an option it does not know is refused. The ones
most often needed:

| Flag | Meaning |
| --- | --- |
| `--model FILE` | the first shard, if it is not in one of the places the engine looks in |
| `--ctx 65536 \| 131072 \| 262144` | context size (default 131072). `16384` and `32768` start as well and leave more VRAM to the desktop; they have not been measured |
| `--seqs 1 \| 2` | resident conversations (default 1). Experimental two-slot mode can run two text generations together. At 262144 each keeps the full context. Smaller contexts are split in half. |
| `--host ADDR`, `--port N` | where to listen (127.0.0.1, 8090) |
| `--device INDEX\|NAME`, `--list-devices` | which card to open, if the default (the RDNA3 card with the most VRAM) is not the right one |
| `--host-expert-layers N` | experimental host placement for routed expert weights, 0 to 40 (default 0) |
| `--spec 0…3` | speculation depth with the model's own MTP block (default 2) |
| `--preload` | load the model into VRAM at start instead of with the first chat request |
| `--park N` | keep up to N conversations in host memory alongside the resident conversations (0–64, default 3). Set to 0 to disable parking. |
| `--park-budget GIB` | shared budget for parked token IDs, checkpoints and packed caches (1–1024 GiB, default 4). Tiered host planes are separate. |
| `--host-cache-budget GIB` | optional limit on host KV and checkpoint buffers (1–1024 GiB), including resident and parked planes, packed caches, spares and temporary overlap. The Vulkan heap reserve still applies. |
| `--idle-unload SECONDS` | free the card after this long without a request |
| `--alias NAME` | the model name in responses (default `amd-engine`), for clients that expect a particular one |
| `--temp`, `--top-p`, `--top-k`, `--presence-penalty` | sampling defaults for requests that leave the field out (otherwise the model card's values) |
| `PF_MAX_TOK=2048` (environment) | prompt tokens per prefill chunk (default 1024): faster on long prompts, needs more VRAM |
| `--mmproj FILE` | image input: `image_url` parts (data: URIs, base64) through the vision tower of FILE, 1024 tokens per image (`--image-min-tokens`, `--image-max-tokens`); its weights go on the card as far as more than `--vision-reserve` MiB (256) of VRAM stay free, the rest is streamed from host memory |

### Sizing the multi-agent cache

Each request has its own token allowance. A child can fill its context even if the
parent is near its limit. The parent still needs room for the child's result when
you send that result back. At the limit the server returns HTTP 400. With one
position left it allows one output token.

If `cache_events` shows evictions with `reason: "shelf_budget"` and you have
RAM to spare, try `--park-budget 16`. Raise `--park` for `"shelf_count"` evictions.
[Matthew Lenz (@matthewlenz)](https://github.com/matthewlenz) contributed both
options in [PR #9](https://github.com/Maggus407/AMD-XTX-Qwen4-Engine/pull/9).
In his single-card test with three sub-agents, raising the budget from 4 to
16 GiB reduced full rereads of the main 95K-token prompt from three to zero.

With one resident slot, two conversations longer than the on-card KV ring can
trade places directly. Only one such conversation fits on the shelf at once.
An unrelated third request can evict the parked parent even with unused shelf
space. Its next turn then has to read the prompt again. Look for an `evict`
event with `reason: "handover"`. Increasing `--park` alone cannot prevent it.
For two long conversations and occasional side requests, see the
[one-slot and two-slot tests](tools/multiagent/README.md).

At `--ctx 262144 --kv q8 --seqs 2` the resident KV planes alone require 5,984 MiB
of RAM. A parked long conversation or a spare set of planes adds another 2,992 MiB.
Allow room for checkpoints and copies on top of that. The server rejects a host cache
limit below the resident minimum before loading the model. During a request it can
release unused buffers, skip a checkpoint or decline to park a conversation. A
refused park leaves the other parked conversations intact. Later requests may
have to read more prompt tokens again.

The two budgets overlap. `--park-budget` counts the contents of the shelf, including
the parked token IDs. `--host-cache-budget` counts the requested sizes of Vulkan host
cache buffers. Leave additional RAM for model pages, the n-gram table, token IDs,
allocation overhead and other processes.

Check `/v1/models` under `data[0].meta.engine` for `park`, `park_budget_bytes`,
`resident_host_kv_bytes` and `host_cache_budget_bytes` (null when omitted).
Chat responses include the following fields under `timings`, also in the last
streamed chunk.

- `cache_events` lists parking attempts, evictions and restores in order. A park
  reports its reason, sequence length, unthinned charge, previous shelf bytes,
  handover mode and whether it changed older entries. An eviction identifies the
  victim length. A restore with `branch: true` and `retained: false` consumed the
  original entry even if `evicted_n` is zero.
- `cache_memory` is a snapshot for the whole decoder. `total_bytes` includes the
  resident, spare and parked planes, active and free checkpoints and packed
  payloads with parked checkpoints. `shelf_bytes` counts the parked payloads and
  token IDs. `peak_bytes`, `reclaimed_bytes` and host cache cap `refusals` cover
  the time since the model loaded. `park_refused` applies to this request.

When a client disconnects, the worker releases its share of the admission
permit when it handles the cancellation.
`/metrics` reports queued or running jobs in `amd_engine_requests_pending`.
`amd_engine_requests_disconnected_total` counts jobs whose client was gone when
the worker finished successfully. Engine failures are counted separately.

</details>

<details>
<summary><b>If it does not start</b></summary>

| Message | Meaning |
| --- | --- |
| `model not found (tried …)` | none of the listed paths holds the first shard: `--model FILE` |
| `not the Unsloth UD-IQ4_XS quantisation …` | another quant of the model; only UD-IQ4_XS runs |
| `architecture …, expected qwen4exp` / `unsupported model: …` | another model |
| `no RDNA3 Radeon card on the RADV driver … found …` | the card is not an RX 7000 on Mesa's RADV; the message lists what the Vulkan loader offers |
| `… has no VK_KHR_cooperative_matrix …` | the Mesa version is too old for the card |
| `cannot load: … need … GiB, only … GiB free` (HTTP 503 on the first request) | check which heap is short. For device memory, free VRAM or reduce context. For host memory, free RAM or reduce host expert layers |
| `glslangValidator not found` (while building) | install the `glslang` package |
| `shader compile failed: … extension not supported` (while building) | glslang is older than 16.6 |

</details>

<details>
<summary><b>Qwen Code</b></summary>

`tools/qwen-code/settings.json` is a provider entry for the `qwen` CLI. Its `baseUrl` points at
port 8080 (a llama-swap router on the development machine); change it to the port you started the
server on.

</details>

<details>
<summary><b>Let an AI agent set it up</b> (a prompt to paste)</summary>

Paste this into a coding agent (Claude Code, Qwen Code, …) started in an empty directory on the
machine with the card:

```text
Set up the AMD-Engine inference engine from
https://github.com/Maggus407/AMD-XTX-Qwen4-Engine on this machine and get one chat completion out
of it. Work step by step and stop at the first step that fails; explain what failed instead of
working around it.

Rules:
- This quick start uses an RDNA3 Radeon card with 24 GB (the RX 7900 XTX is the only one it has run
  on) with Mesa RADV on Linux. If this machine has no such card, stop and say so: a card with less
  VRAM needs a separate experimental setup.
- Never run sudo yourself. When a step needs root, show me the exact command and wait.
- Do not start any GPU workload while another program holds more than about 2.4 GiB of VRAM. Check
  /sys/class/drm/card*/device/mem_info_vram_used first and tell me what to close.
- The first GPU runs can reset the card and close my desktop session. Tell me to save my work
  before the first one, and wait for my go-ahead.
- Do not change power limits, clocks or voltages of the card, apart from the performance level in
  step 6. Do not modify system packages without asking.
- After any amdgpu reset or ring timeout in `journalctl -k`, stop. Do not repeat the run.

Steps:
1. Read README.md of the repository. Check the hardware and software: GPU model and its cardN
   under /sys/class/drm, kernel, Mesa version, that `vulkaninfo` lists VK_KHR_cooperative_matrix
   for the RADV device, free RAM, `glslangValidator`, `rustup`. Report what is missing and how to
   install it on this distribution.
2. Clone the repository and build: `cargo build --release -p server -p cli`.
3. Find the two model shards (Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf and
   -00002-of-00002.gguf; README section "Get the model"). If they are not on disk, ask me where I
   put them or whether to download them; do not download 32 GB without asking. Check their SHA-256
   against the README. Set AMD_ENGINE_MODEL to the first shard unless it is in one of the places
   the engine looks in.
4. Run `target/release/amd-engine info` (no GPU) and show me the output.
5. The scripts in tools/ assume the card is card1. If it is a different cardN here, tell me, and
   use the right path in every command you run.
6. Ask me to pin the clocks:
   echo high | sudo tee /sys/class/drm/<cardN>/device/power_dpm_force_performance_level
7. After my go-ahead, check the upload:
   `cargo test --release -p engine --test load -- --ignored --nocapture`
   It must end with "mismatches []".
8. Start `target/release/amd-engine-server --port 8090 --ctx 131072` in the background, wait for
   it to listen, send one chat completion with curl, and show me the answer and the `timings`
   block (tokens per second). Check `journalctl -k` for amdgpu messages afterwards.
9. Summarise: versions found, load time, decode speed, anything that differed from the README.
```

</details>

## Benchmark

The requests of `bench/PROTOCOL.md` against a running server; the prompt files are in
`bench/workloads/`:

```sh
target/release/amd-engine-server --ctx 131072 &          # port 8090
cargo run --release -p benchrun --bin bench-endpoint -- --prompts copy,long,reason
```

<details>
<summary>What it does and what it writes</summary>

One warm-up request (`--no-warmup` skips it), then every prompt with seeds 1 to 5 and 512 generated
tokens each. It prints decode and prefill tokens per second per prompt and writes every request to
`bench/results/endpoint-STAMP.jsonl`, with the commit, the model files' hashes, driver versions and
the card's state in the first line. `--help` lists the options; `bench/workloads/README.md` describes
the prompts (`long80k`, `long128k`, `long250k` and replayed Qwen Code requests for deeper contexts).

The numbers at the top of this page were taken with the clocks pinned ("Before the first run",
step 2) and nothing else on the card.

`tools/bench-b7.sh` and the other scripts in `tools/` are the development machine's own runs: they
assume its `card1`, its services and a text console. Read them before running one.

</details>

## Tests

`./check.sh` runs the format check, clippy and `cargo test --workspace --release`. The tests that
run by default need no GPU; those that read the model skip without it.

<details>
<summary>GPU tests and llama.cpp parity tests</summary>

Everything that needs the card is `#[ignore]`d and run on purpose, one test at a time, on a free
card, e.g.

```sh
cargo test --release -p engine --test load -- --ignored --nocapture
```

Some parity tests compare against llama.cpp and skip unless a CPU build of it is found
(`AMD_ENGINE_LLAMA_REF`, see `crates/gguf/src/locate.rs`).

</details>

<details>
<summary><b>Long-context retrieval</b> (needle in a haystack, up to 250K tokens)</summary>

One line is hidden in a long prompt (a config constant, a function asked for by name, a number in a
table, a cross-reference) and the model is asked for it: at 4K to 250K tokens, at 5 % to 95 % depth and
at the end, with similar and contradicting distractors, and placed before, across and after a prefill
chunk border. Each case runs greedy and with 3 seeds. The engine as served (`--ctx 262144`, the default
`--prefill f16`, 2,048-token chunks, Q8_0 K/V) beside llama.cpp on the same requests:

| Suite | This engine | llama.cpp (131072) |
| --- | --- | --- |
| 54 cases up to 125K × 4 runs | 216 of 216 found | 216 of 216 found |
| 13 cases at 250K × 4 runs | 52 of 52 found | not run (context too small) |
| 15 cases with the old "secret passphrase" wording × 4 runs | 58 found, 2 declined | 57 found, 3 declined |

No needle was lost by either engine. "Declined" is the model reading the line and refusing to repeat
it, because a passphrase in a comment looks like an injected instruction to it; the other wordings drew
no refusal.

A second check forces the right answer token by token and looks inside (21 cases up to 125K, 18 of them
also on llama.cpp's CPU build): the needle's blocks are among the 512 that sparse attention selects in
897 of 900 (answer token, layer) pairs on both engines, short in the same two cases, and the answer's
log-probability is level (engine minus llama.cpp: +0.15 nats on the mean).

```sh
# against a running server, 24 cases at 16K / 64K / 125K (full now has 77, see bench/PROTOCOL.md for NR2)
python3 -I tools/needle.py --url http://127.0.0.1:8090 --out gate.jsonl --suite gate
python3 -I tools/needle-report.py gate.jsonl
```

This is an occasional check, not part of `./check.sh`. Details: `TODO.md` section NR and
`bench/PROTOCOL.md`.

</details>

## Where things are

<details>
<summary>Repository layout</summary>

| Path | What |
| --- | --- |
| `crates/gpu` | Vulkan layer: memory, pipelines, pre-recorded command buffers |
| `kernels/` | the GLSL compute kernels |
| `crates/engine` | decode, prefill, attention, MoE, speculation, K/V cache |
| `crates/server` | the OpenAI-compatible server |
| `crates/gguf`, `model`, `tokenizer`, `template`, `quant` | file format, configuration, tokenizer, chat template, block formats |
| `crates/reference` | CPU reference the kernels are checked against |
| `bench/` | the benchmark protocol and its prompt files |
| `TODO.md`, `TODO-history.md` | the plan, every measurement, and what was tried and dropped |
| `research/` | specifications, prior art and audits |

</details>

## Licence

MIT, see `LICENSE`. Parts are ported from llama.cpp (MIT), and four of the benchmark prompts contain its
source text; `THIRD-PARTY-NOTICES.md` lists them with its licence. The design also draws on Strata (MIT)
and hipfire (Apache-2.0), ideas only.
