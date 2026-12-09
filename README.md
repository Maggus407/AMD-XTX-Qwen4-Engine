# AMD-Engine

An inference engine for exactly one model on exactly one GPU:
**Qwen4-35B-A3B** (Unsloth `UD-IQ4_XS` GGUF, arch `qwen4exp`) on the **Radeon RX 7900 XTX**.
Rust host, hand-written Vulkan compute kernels (GLSL, RADV), an OpenAI-compatible server.

It exists because a single-purpose engine can be much faster than a general one. Measured on the
development machine (131072 context, Q8_0 K/V cache, MTP speculation depth 2, 5-seed medians):

| | llama.cpp (Vulkan, same machine) | This engine |
| --- | --- | --- |
| Decode | 136–147 tok/s | about 300 tok/s (305 / 297 / 300 on three prompts, warm) |
| Prefill | about 2,200 tok/s | 2,600–2,750 tok/s |
| Model load, warm / cold page cache | — | 1.5 s / 4.4 s |

Context sizes: 65536, 131072, or 262144 (the last keeps older K/V history in host memory).

Speed with a full context (one prompt of that length, then 512 generated tokens; 2 seeds each):

| Prompt length | Server context | Decode | Prefill | Time to first token | llama.cpp decode |
| --- | --- | --- | --- | --- | --- |
| 64K (65,291 tokens) | 131072 | 322 tok/s | 2,654 tok/s | 25 s | 131 tok/s |
| 128K (127,998 tokens) | 131072 | 300 tok/s | 2,460 tok/s | 52 s | not measured |
| 128K (127,998 tokens) | 262144 | 279 tok/s | 2,483 tok/s | 52 s | not measured |
| 256K (249,978 tokens) | 262144 | 260 tok/s | 1,926 tok/s | 130 s | not measured |

Decode speed depends on the text, because it sets how many speculated tokens are accepted: that is
why the 64K prompt decodes faster than the short ones above. A 262144 server is as fast as a 131072
one while the conversation is short, and slower past about 120K tokens, where it starts reading old
K/V history from host memory.

## Status: read this first

- **It has only ever run on one machine.** Nothing here was tested on another 7900 XTX, another
  distribution or another Mesa version. Expect to fix paths and assumptions.
- **It only supports this card and this model file.** The device is picked by the name
  "7900 XTX". Other GPUs, other quantisations and other models do not work and are out of scope.
- **It can reset your GPU.** One test (`spec_equals_plain`) reset the card several times when run
  next to a desktop session. A reset closes your compositor and everything in it. Save your work
  before the first runs.
- The raw benchmark logs are not in this repository; the numbers are quoted in `TODO.md`.

## What you need

| Item | Requirement |
| --- | --- |
| GPU | Radeon RX 7900 XTX (24 GB). About 21.7 GiB of VRAM must be free at 131072 context, so the desktop on the same card may hold at most roughly 2.4 GiB |
| OS / driver | Linux with Mesa RADV. Developed on Arch Linux, kernel 7.3, Mesa 26.3.1. The driver must offer `VK_KHR_cooperative_matrix` |
| Host RAM | Developed with 62 GiB. The engine keeps an 11.5 GB lookup table in RAM, and the 20.5 GB weight file sits in the page cache |
| Build tools | Rust 1.99.1 through `rustup` (pinned in `rust-toolchain.toml`), `glslangValidator` (package `glslang`), the Vulkan loader |
| Model | Both shards of `Qwen4-35B-A3B-UD-IQ4_XS` (`…-00001-of-00002.gguf`, 20.5 GB, and `…-00002-of-00002.gguf`, 11.5 GB) in the same directory |

## Build and run

```sh
git clone https://github.com/Maggus407/AMD-XTX-Qwen4-Engine.git
cd AMD-XTX-Qwen4-Engine
cargo build --release -p server -p cli

# Path of the first shard. Default: ~/Downloads/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
export AMD_ENGINE_MODEL=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf

# No GPU needed: prints the model configuration if the files are readable.
target/release/amd-engine info

# The server. Nothing touches the GPU until the first chat request, which loads the model.
target/release/amd-engine-server --port 8090 --ctx 131072
```

```sh
curl http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "amd-engine",
  "messages": [{"role": "user", "content": "Write a haiku about VRAM."}],
  "max_tokens": 200
}'
```

Endpoints: `/v1/chat/completions` (streaming and tool calls), `/v1/models`, `/tokenize`,
`/apply-template`, `/metrics`. One request at a time. There is no authentication: keep it on
`127.0.0.1`.

Useful server flags (all in the header of `crates/server/src/main.rs`):

| Flag | Meaning |
| --- | --- |
| `--ctx 65536 \| 131072 \| 262144` | context size |
| `--spec 0…3` | speculation depth with the model's own MTP block (default 2) |
| `--idle-unload SECONDS` | free the card after this long without a request |
| `--mmproj FILE` | image input: `image_url` parts (data: URIs, base64) through the vision tower of FILE, 1024 tokens per image (`--image-min-tokens`, `--image-max-tokens`) |

### Before the first run

1. **Free the card.** Stop every other program that holds VRAM (other model servers, games). Check
   with `cat /sys/class/drm/card*/device/mem_info_vram_used`.
2. **Pin the GPU clocks** for full speed (as root; it returns to `auto` after a reboot). Find the
   7900 XTX's `cardN` first: on the development machine it is `card1`, and the scripts in `tools/`
   assume that.
   ```sh
   echo high | sudo tee /sys/class/drm/card1/device/power_dpm_force_performance_level
   ```
3. **Check the upload**, once. This loads all weights and compares a hash of every tensor on the
   card with the file:
   ```sh
   cargo test --release -p engine --test load -- --ignored --nocapture
   ```
4. Optional: let the server lock its lookup table in RAM (`ulimit -l unlimited`, or
   `LimitMEMLOCK=infinity` in a systemd unit). Without it the server prints "n-gram table not
   locked" and still works.

### Qwen Code

`tools/qwen-code/settings.json` is a provider entry for the `qwen` CLI. Its `baseUrl` points at
port 8080 (a llama-swap router on the development machine); change it to the port you started the
server on.

## Where things are

| Path | What |
| --- | --- |
| `crates/gpu` | Vulkan layer: memory, pipelines, pre-recorded command buffers |
| `kernels/` | the GLSL compute kernels |
| `crates/engine` | decode, prefill, attention, MoE, speculation, K/V cache |
| `crates/server` | the OpenAI-compatible server |
| `crates/gguf`, `model`, `tokenizer`, `template`, `quant` | file format, configuration, tokenizer, chat template, block formats |
| `crates/reference` | CPU reference the kernels are checked against |
| `TODO.md`, `TODO-history.md` | the plan, every measurement, and what was tried and dropped |
| `research/` | specifications, prior art and audits |

## Let an AI agent set it up

Paste this into a coding agent (Claude Code, Qwen Code, …) started in an empty directory on the
machine with the card:

```text
Set up the AMD-Engine inference engine from
https://github.com/Maggus407/AMD-XTX-Qwen4-Engine on this machine and get one chat completion out
of it. Work step by step and stop at the first step that fails; explain what failed instead of
working around it.

Rules:
- This engine only supports a Radeon RX 7900 XTX with Mesa RADV on Linux. If this machine has no
  such card, stop and say so.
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
   -00002-of-00002.gguf). If they are not on disk, ask me where to get them or where I put them;
   do not download 32 GB without asking. Set AMD_ENGINE_MODEL to the first shard.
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

## RX 7900 XT (20 GiB) Adaptation & Results

Branch `7900xt-moe-cache-streaming` adapts this engine for a **20 GiB Radeon RX 7900 XT** (tested headless on Debian 13, kernel `6.12.118`, Mesa `26.1.6` RADV, 62 GiB host RAM):

### What was added
- **Device & dynamic MoE VRAM budgeting** ([crates/gpu/src/lib.rs](crates/gpu/src/lib.rs), [crates/engine/src/weights.rs](crates/engine/src/weights.rs), [crates/server/src/engine_worker.rs](crates/server/src/engine_worker.rs)): Matches `7900` devices, computes dynamic VRAM reserve from KV cache + prefill scratch + `900 MiB` `MoeCache` target + `DEVICE_KEEP`, prioritizes `blk.40` (MTP) + broadest trunk layers in `Heap::Device`, and spills the sparsest MoE layers (`[15, 19, 20, 24]` at `64K --kv q8` or `[15, 19, 20, 24, 27]` at `64K --kv f16`) to `Heap::Host` (GPU-readable via Vulkan BDA).
- **Aged-LFU GPU MoE cache** ([crates/engine/src/moe_cache.rs](crates/engine/src/moe_cache.rs), [kernels/inc/mvr_iq4_xs_walk.glsl](kernels/inc/mvr_iq4_xs_walk.glsl), [kernels/inc/mvr_q4_k_walk.glsl](kernels/inc/mvr_q4_k_walk.glsl)): Caches hot experts of spilled layers in `Heap::Device` using `Heap::Bar` `u64[256]` pointer tables (`w_stride == 0`), CPU-cached `Heap::Host` `ids_bar` readbacks, `ReusableCmd` miss DMAs, and per-layer hit/miss instrumentation.
- **Ring-ahead double-buffered prefill streaming** ([crates/engine/src/decode/prefill/run.rs](crates/engine/src/decode/prefill/run.rs), [crates/gpu/src/exec.rs](crates/gpu/src/exec.rs)): Borrows `MoeCache::pool` as a 2-slot (`A`/`B`) ring during prefill, overlapping `dma_queue` host→device transfers with `compute_queue` via Vulkan timeline semaphores.
- **Host PLE optimization** ([crates/gguf/src/model.rs](crates/gguf/src/model.rs), [crates/model/src/ple.rs](crates/model/src/ple.rs)): 4-thread parallel prefetch of the 11.5 GB n-gram table and zero-allocation `embedding_into` (`0.06–0.10 ms/round`).
- **Opt-in chunked WMMA GDN** (`PF_GDN_WMMA=1`, [kernels/pf_gdn_prep.comp](kernels/pf_gdn_prep.comp), [kernels/pf_gdn_scan.comp](kernels/pf_gdn_scan.comp)): Ported from `gdn-wmma.cu`; `pf_gdn_delta.comp` remains default as it is both faster and FP32-exact.

### Measured Results (`--ctx 65536`, `UD-IQ4_XS`, `PF_MAX_TOK=2048 PF_F16=1 PF_ATTN_WMMA=1`, `DEVICE_KEEP=64 MiB`)

| Config | KV Cache | `MoeCache` | Prefill (`2,005` tok) | Decode (`200` tok) | Median Round |
| --- | --- | --- | ---: | ---: | ---: |
| **Default (`--kv f16`)** | `1,452 MiB` | `519` slots (`843.4 MiB`, `40.5%`) | **`2,801.6 tok/s`** (`715.7 ms`) | **`182.6 tok/s`** (cold) | `12.03 ms` |
| **`--kv q8 --mmproj`** (`llama-swap` default, dynamic `4` spilled) | `792 MiB` | `~668` slots (`~1,085 MiB`, `65%`) | **`2,634.2 tok/s`** (`761.1 ms`) | **`197.1 tok/s`** (cold) / **`191.8 tok/s`** (warm, `t=0.6`) | **`11.26 ms`** / **`10.97 ms`** |

*(With dynamic VRAM reserve + `--kv q8` + sparse-layer spill order, `36/40` trunk layers + `blk.40` stay resident, `trunk_wait` drops to `10.00–10.24 ms/round`, `ple` on a warm page cache is `7 µs/round`, and `--mmproj mmproj-BF16.gguf` runs vision on GPU with weights in `Heap::Host`, borrowing `396 MiB` of prefill scratch.)*

Long-context protocol benchmarks (`bench/workloads/long128k.txt` and `long250k.txt`, `512` generated tokens, `temp=1.0, top_p=0.95, top_k=20, seed=1, cache_prompt=false`, `--kv q8 --spec 2`):

| Workload | Server context | `MoeCache` | Prefill | Decode | TTFT |
| --- | --- | --- | ---: | ---: | ---: |
| `long128k` (`127,998` tok) | `131072` | `437` slots (`5` layers, `93.3%` hit) | **`1,887.6 tok/s`** | **`186.8 tok/s`** | `67.8 s` |
| `long128k` (`127,998` tok) | `262144` | `437` slots (`5` layers, `93.3%` hit) | **`1,869.4 tok/s`** | **`181.9 tok/s`** | `68.5 s` |
| `long250k` (`249,978` tok) | `262144` | `437` slots (`5` layers, `93.4%` hit) | **`1,512.8 tok/s`** | **`187.8 tok/s`** | `165.3 s` |

## Credits & Licence

- **Upstream engine**: [Maggus407/AMD-XTX-Qwen4-Engine](https://github.com/Maggus407/AMD-XTX-Qwen4-Engine)
- **7900 XT adaptations draw on**:
  - `rdna3-qwen4-opt` for dynamic per-layer MoE VRAM budgeting and GPU MoE LRU/LFU caching.
  - `Avalon` (and `llama.cpp` / `Strata`, MIT) for ring-ahead double-buffered prefill streaming (`moe-ring-ahead.h`) and chunked WMMA GDN (`gdn-wmma.cu`).

MIT (declared in `Cargo.toml`). The design draws on llama.cpp and Strata (both MIT) and hipfire
(Apache-2.0).
