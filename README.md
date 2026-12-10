# AMD-Engine

An inference engine for exactly one model on one GPU family:
**Qwen4-35B-A3B** (Unsloth `UD-IQ4_XS` GGUF, arch `qwen4exp`) on the **Radeon RX 7900 XTX**; other
RDNA3 cards are accepted but untested.
Rust host, hand-written Vulkan compute kernels (GLSL, RADV), an OpenAI-compatible server.

It exists because a single-purpose engine can be much faster than a general one. Measured on the
development machine (131072 context, Q8_0 K/V cache, MTP speculation depth 2, 5-seed medians):

| | llama.cpp (Vulkan, same machine) | This engine |
| --- | --- | --- |
| Decode | 136–147 tok/s | about 300 tok/s (305 / 297 / 300 on three prompts, warm) |
| Prefill | about 2,200 tok/s | 3,600–3,850 tok/s on prompts of 1.3K to 128K tokens; 4,100–4,350 on prompts up to 20K with `PF_MAX_TOK=2048` (`--prefill split`, the more exact form: 2,500–2,750) |
| Model load, warm / cold page cache | — | 1.5 s / 4.4 s |

Context sizes: 65536, 131072, or 262144 (the last keeps older K/V history in host memory).

Speed with a full context (one prompt of that length, then 512 generated tokens; 2 seeds each):

| Prompt length | Server context | Decode | Prefill | Time to first token | llama.cpp decode |
| --- | --- | --- | --- | --- | --- |
| 64K (65,291 tokens) | 131072 | 322 tok/s | 2,654 tok/s | 25 s | 131 tok/s |
| 128K (127,998 tokens) | 131072 | 300 tok/s | 2,460 tok/s | 52 s | not measured |
| 128K (127,998 tokens) | 262144 | 279 tok/s | 2,483 tok/s | 52 s | not measured |
| 256K (249,978 tokens) | 262144 | 260 tok/s | 1,926 tok/s | 130 s | not measured |

The prefill and time-to-first-token columns of this table were measured with `--prefill split`. With
the default since 2026-12-09 (`--prefill f16`) a 20K prompt runs at 3,842 tok/s (5.1 s to the first
token), a 64K prompt at 3,805 tok/s (17 s) and a 128K prompt at 3,800 tok/s (34 s) on a 131072 server
(1,024-token chunks, cold, medians of 5 seeds).

Decode speed depends on the text, because it sets how many speculated tokens are accepted: that is
why the 64K prompt decodes faster than the short ones above. A 262144 server is as fast as a 131072
one while the conversation is short, and slower past about 120K tokens, where it starts reading old
K/V history from host memory.

## Status: read this first

- **It has only ever run on one machine.** Nothing here was tested on another 7900 XTX, another
  distribution or another Mesa version. Expect to fix paths and assumptions.
- **It was built for this card and this model file.** The device is picked by RADV's family tag:
  Navi31 (RX 7900 XTX / XT / GRE), Navi32 (RX 7800 XT / 7700 XT) or Navi33 (RX 7600 series), the
  one with the most VRAM if there are several. Only the 7900 XTX has ever run it; every memory
  budget and every measured number is for its 24 GB, and a card with less VRAM will most likely
  refuse to load the model at the documented context sizes. Other GPU generations, other
  quantisations and other models do not work and are out of scope.
- **It can reset your GPU.** One test (`spec_equals_plain`) reset the card several times when run
  next to a desktop session. A reset closes your compositor and everything in it. Save your work
  before the first runs.
- The raw benchmark logs are not in this repository; the numbers are quoted in `TODO.md`.

## What you need

| Item | Requirement |
| --- | --- |
| GPU | Radeon RX 7900 XTX (24 GB); other RDNA3 cards (Navi31/32/33) are accepted but untested. About 21.7 GiB of VRAM must be free at 131072 context, so the desktop on the same card may hold at most roughly 2.4 GiB |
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
| `--mmproj FILE` | image input: `image_url` parts (data: URIs, base64) through the vision tower of FILE, 1024 tokens per image (`--image-min-tokens`, `--image-max-tokens`); its weights go on the card as far as more than `--vision-reserve` MiB (256) of VRAM stay free, the rest is streamed from host memory |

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
- This engine only supports RDNA3 Radeon cards (RX 7000 series) with Mesa RADV on Linux, and was
  only ever tested on the RX 7900 XTX. If this machine has no such card, stop and say so; if it has
  one with less than 24 GB, tell me before loading the model.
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

## RX 7900 XT (20 GiB) support

Branch `7900xt-moe-cache-streaming` adapts this engine for a 20 GiB Radeon RX 7900 XT (tested headless on Debian 13, kernel 6.12.118, Mesa 26.1.6 RADV, 62 GiB host RAM).

What was added:

- Dynamic MoE VRAM budgeting ([crates/gpu/src/lib.rs](crates/gpu/src/lib.rs), [crates/engine/src/weights.rs](crates/engine/src/weights.rs), [crates/server/src/engine_worker.rs](crates/server/src/engine_worker.rs)): matches `7900` devices, computes the VRAM reserve from KV cache, prefill scratch, a 900 MiB `MoeCache` target, and `DEVICE_KEEP`, keeps `blk.40` (MTP) and the broadest trunk layers in `Heap::Device`, and spills the sparsest MoE layers (`[15, 19, 20, 24]` at 64K/256K `--kv q8 --mmproj`, or `[15, 19, 20, 24, 27]` at 64K `--kv f16`) to `Heap::Host`.
- Shared KV-slot and MoE pool ([crates/engine/src/attn/slots.rs](crates/engine/src/attn/slots.rs), [crates/engine/src/moe_cache.rs](crates/engine/src/moe_cache.rs), [crates/engine/src/decode/tier.rs](crates/engine/src/decode/tier.rs)): for `ctx > 65536`, keeps a 64K hot KV ring in VRAM (`924 MiB` at 256K `--kv q8`) plus `4,096` cold-block slots whose `187 MiB` `attn_promote` planes are shared with the tail of `MoeCache::pool`. Short prompts (`≤ 63,488` tokens) use all `580` `MoeCache` slots; longer prompts shrink `MoeCache` to `464` slots on demand and restore `580` slots when returning to a short context.
- Aged-LFU GPU MoE cache ([crates/engine/src/moe_cache.rs](crates/engine/src/moe_cache.rs), [kernels/inc/mvr_iq4_xs_walk.glsl](kernels/inc/mvr_iq4_xs_walk.glsl), [kernels/inc/mvr_q4_k_walk.glsl](kernels/inc/mvr_q4_k_walk.glsl)): caches hot experts of spilled layers in `Heap::Device` using `Heap::Bar` `u64[256]` pointer tables, CPU-cached `Heap::Host` `ids_bar` readbacks, reusable DMA commands, and per-layer hit/miss counters.
- Ring-ahead double-buffered prefill streaming ([crates/engine/src/decode/prefill/run.rs](crates/engine/src/decode/prefill/run.rs), [crates/gpu/src/exec.rs](crates/gpu/src/exec.rs)): borrows `MoeCache::pool` as a 2-slot ring during prefill to overlap `dma_queue` host-to-device transfers with `compute_queue` via Vulkan timeline semaphores.
- Host PLE optimization ([crates/gguf/src/model.rs](crates/gguf/src/model.rs), [crates/model/src/ple.rs](crates/model/src/ple.rs)): 4-thread parallel prefetch of the 11.5 GB n-gram table and zero-allocation `embedding_into` (`0.06–0.10 ms/round`).
- Opt-in chunked WMMA GDN (`PF_GDN_WMMA=1`, [kernels/pf_gdn_prep.comp](kernels/pf_gdn_prep.comp), [kernels/pf_gdn_scan.comp](kernels/pf_gdn_scan.comp)): ported from `gdn-wmma.cu`; `pf_gdn_delta.comp` remains the default as it is faster and FP32-exact.

- Park/resume fix ([crates/engine/src/spec/session.rs](crates/engine/src/spec/session.rs), [crates/server/src/engine_worker.rs](crates/server/src/engine_worker.rs)): `Session::park_live()` releases live-session GPU state before the session is cleared, so a warm→cold→warm conversation resumes at 95.4 % KV-cache hit instead of re-prefilling from scratch; checkpoint cadence tightened to every 1,024 tokens / 48 slots.
- Upstream sync (merge of `26bdcce`, the 2026-12-10 upstream commit): fused prefill kernels (mixer up+mix, expert gate+up+SwiGLU) and dense GEMM forms land on this branch; short-prompt prefill +4.6 % and decode +4.7 % here, long128k better across the board. The new kernel parity gates (`hc_upmix`, `i8_gemm`) pass on the XT card.
- Known behaviour: after a deep prefill the first ~100 decode rounds pay an expert-DMA cold-start storm (~1–1.5 ms/round) while the `MoeCache` LFU warms up (attributed in `bench/results/B8-20261209-212817/NOTES.md`); a pre-warm fix is parked in `7900xt_todo.md`.
VRAM and host RAM layout at 256K (`--ctx 262144 --kv q8 --mmproj`):

```mermaid
flowchart TD
    subgraph VRAM["RX 7900 XT VRAM (20,464 MiB)"]
        direction LR
        W["Resident Weights\n17,558 MiB\n36/40 MoE + MTP"]
        KV["KV 64K Ring\n927 MiB\n11 layers (Q8_0)"]
        PF["Prefill Scratch\n400 MiB\nShared w/ Vision"]
        DEC["Decoder + Keep\n225 MiB"]
        POOL["Shared Pool\n943 MiB"]
    end

    POOL -->|"≤ 63,488 tok"| SH["580 MoE LFU Slots\n(or 2-slot prefill ring)"]
    POOL -->|"> 63,488 tok"| DP["464 MoE Slots (756 MiB)\n+ 4,096 KV Slots (187 MiB)"]

    subgraph HOST["Host RAM (PCIe / Vulkan BDA)"]
        direction LR
        HMOE["4 Spilled MoE Layers\n1,664 MiB (L15, 19, 20, 24)"]
        HKV["Full 256K KV Planes\n2,992 MiB"]
        HPLE["PLE N-gram + Vision\n11.5 GB + BF16"]
    end

    HMOE -->|"Miss DMA / Ring"| POOL
    HKV -->|"attn_promote"| DP
```

Measured on the 7900 XT (65536 context, `UD-IQ4_XS`, `PF_MAX_TOK=2048 PF_F16=1 PF_ATTN_WMMA=1`, `DEVICE_KEEP=64 MiB`):

| Config | KV cache | MoeCache | Prefill (2,005 tokens) | Decode (200 tokens) | Median round |
| --- | --- | --- | --- | --- | --- |
| Default (`--kv f16`) | 1,452 MiB | 519 slots (843.4 MiB, 40.5% hit) | 2,801.6 tok/s (715.7 ms) | 182.6 tok/s (cold) | 12.03 ms |
| `--kv q8 --mmproj` (4 spilled layers) | 792 MiB | ~668 slots (~1,085 MiB, 65% hit) | 2,634.2 tok/s (761.1 ms) | 197.1 tok/s (cold) / 191.8 tok/s (warm, t=0.6) | 11.26 ms / 10.97 ms |

With dynamic VRAM reserve, `--kv q8`, and sparse-layer spill order, 36/40 trunk layers plus `blk.40` stay resident, `trunk_wait` is 10.00–10.24 ms/round, `ple` on a warm page cache is 7 µs/round, and `--mmproj mmproj-BF16.gguf` runs vision on GPU with weights in `Heap::Host` using 396 MiB of prefill scratch.

Speed with a full context at the serving config (`--ctx 262144 --kv q8 --spec 2 --mmproj`; `bench/workloads/long128k.txt` and `long250k.txt`, 512 generated tokens, `temp=1.0, top_p=0.95, top_k=20, seed=1, cache_prompt=false`; post-merge tip `58897be`, except the 131072 row measured pre-merge at `8adbda1` — hot-ring config unchanged):

| Workload | Server context | MoeCache | Prefill | Decode | Time to first token |
| --- | --- | --- | --- | --- | --- |
| short (1,923 tokens) | 262144 | 580 slots (4 layers) | 3,254.6 tok/s | 181.2 tok/s | 0.6 s |
| long128k (127,998 tokens) | 131072 | hot ring 64K + 4,096 slots (4 layers) | 2,434.6 tok/s | 196.6 tok/s | 52.6 s |
| long128k (127,998 tokens) | 262144 | 463 shared slots (4 layers) | 2,367.8 tok/s | 199.2 tok/s | 54.1 s |
| long250k (249,978 tokens) | 262144 | 463 shared slots (4 layers) | 1,734.0 tok/s | 184.1 tok/s | 144.2 s |

Single-run numbers; decode varies ±2–5 % run-to-run on this box.

## Credits and licence

Upstream engine: [Maggus407/AMD-XTX-Qwen4-Engine](https://github.com/Maggus407/AMD-XTX-Qwen4-Engine). The 7900 XT adaptations also draw on [Theblackcat98/rdna3-qwen4-opt](https://github.com/Theblackcat98/rdna3-qwen4-opt) (dynamic per-layer MoE VRAM budgeting and GPU MoE LRU/LFU caching) and `Avalon` (`moe-ring-ahead.h` and `gdn-wmma.cu`).

MIT (declared in `Cargo.toml`). The design draws on llama.cpp and Strata (both MIT) and hipfire (Apache-2.0).
