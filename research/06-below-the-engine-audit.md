# 06 — Below-the-engine audit: where gains above 1 % are still available

Written 2026-12-08.

## Context

The engine's own kernels are tuned. The question was whether the layers around it (graphics API,
driver, compiler, OS, power, memory, storage, harness) still hide gains well above 1 % for prefill,
decode or memory use. Nothing was run on the card and nothing was changed: this is built from the
repo's own measurements (`TODO.md`, `TODO-history.md`, `bench/results/`) and a read-only inspection
of the machine on 2026-12-08. Expected gains marked "estimate" are not measured; every candidate
needs its own card run before it counts.

## The one fact that decides everything

The card is busy for about 98 % of a decode round and for all of a prefill chunk.

| Share of a decode round (7.0–9.2 ms) | Measured |
| --- | --- |
| GPU spans (draft + verify window) | 97.8–98.4 % |
| All host work (submit, readback, n-gram gather, checkpoint, streaming) | 64–184 µs = 0.8–2.2 % |
| Dispatch and barrier overhead inside the GPU span | about 100 µs = 1.5 % |

So anything that only speeds up the CPU side or the API calls is capped near 2 % in total. Gains
above 1 % can only come from three places: more clock on the card, more free VRAM, and fewer
tokens or bytes processed per request.

## Ranked candidates

| # | Layer | Change | Expected gain | Confidence | Cost / risk |
| --- | --- | --- | --- | --- | --- |
| 1 | Display routing | Move the desktop off the 7900 XTX to the iGPU | 262144 route: +7 % decode at 128K depth, more at 250K; removes the reset risk; unlocks larger prefill chunks | high for VRAM, unmeasured for contention | cables or compositor config; iGPU may not manage 4K144 |
| 2 | Card power and clocks | Raise the power cap, undervolt, raise memory clock | +3–10 % decode and prefill (estimate) | medium: never measured on this engine | **ruled out by the user, 2026-12-08** (card lifetime) |
| 3 | Storage / loader | Cold model load by file reads on parallel streams | disk part 1.65× on the host (measured); the 38 s itself is not explained by the disk, see below | medium | loader code only; branch `cold-load` |
| 4 | Limits | `memlock` for hand-started servers | removes 0.4–1.0 ms per token stalls when the n-gram table is evicted | high | one limits file (needs sudo) |
| 5 | Compiler | A/B a newer Mesa (ACO) from a build under `/home` | unknown, ± a few % | low | no system change; one card run |
| 6 | Harness | Measure a real Qwen Code session before more decode work | redirects effort; prefill probably dominates wall time | — | done the same day by another session (G2, commit c4b9f44) |

### 1. The desktop shares the inference card

Measured today with the engine unloaded: the desktop holds **1.94 GB of VRAM** on the 7900 XTX
(compositor plus its clients). Both monitors hang on the card. The iGPU has nothing connected and is
idle.

What that VRAM is worth to the engine:

- K/V costs 11,968 B per token. The 262144 route keeps 122,880 cells on the card and 2,992 MiB of
  history in host memory, read over PCIe at 30–33 GB/s (that is the Gen4 x16 link limit, so it
  cannot be tuned away).
- The whole 262144 history needs about 1,590 MiB more on the card. The desktop holds more than that.
  With the card dedicated, the tier is not needed at 262144 at all.
- Measured cost of the tier today (T4): 278.7 vs 300.9 tok/s at 128K depth (−7.4 %), 260.4 tok/s at
  250K. Prefill at 128K–250K averages about 650 ms per chunk against 374 ms shallow; part of that
  is the tier.
- 131072 has only 415 MiB free after load; a desktop above about 2.4 GiB makes the server answer
  503. The 1 GiB BAR window was 757 MB full while the engine ran, and `load` has already refused
  once with a browser open.
- X1's 2,048-token prefill chunk failed for lack of room; larger chunks are estimated at 5–10 %
  prefill (X1, open).
- Stability: `spec_equals_plain` next to the desktop reset the GPU in 3 of 7 runs, 0 of 2 from the
  console. A dedicated card removes the shared-GFX case entirely.

Not measured anywhere: what compositing costs the engine while the screen is busy (video, scrolling).
Benchmarks run with an idle desktop, so real use may be slower than the tables.

Two ways in, cheapest first:

- **Clients on the iGPU, monitors stay.** Start the large desktop clients on the iGPU's render node.
  That could free about 1.3 GB (113K cells, almost the whole tier) without touching cables. Whether
  the compositor imports cross-GPU buffers smoothly is untested here.
- **Monitors on the mainboard outputs.** Frees all 1.94 GB. Unverified: whether the board's
  outputs and the iGPU drive the monitors acceptably. Games would need render offload.

This is already parked in `TODO.md` X and `research/05` as "Phase 10". The numbers above are the
argument for un-parking it: it is the largest gain left that needs no kernel work.

### 2. The card runs into its power cap

**Decision 2026-12-08: not pursued.** The user wants the card to last and rules out a raised power
cap, higher clocks and undervolting. The section stays as a record of what was read.

Read from hwmon while the engine was generating:

| Value | Under load | Limit available |
| --- | --- | --- |
| Board power | 338 W | cap 339 W; allowed up to 402 W (+18.6 %) |
| Core clock | 2,464 MHz | level max 2,526; overdrive range to 2,895+ |
| Memory clock | 1,249 MHz | overdrive to 1,500 |
| Core voltage offset | 0 mV | down to −450 mV |
| Junction / memory temp | 83 °C / 74 °C | fan at 1,764 RPM, target 82 °C |

Why it should matter here: B8 and K6 found the round at 42–49 % of the bandwidth roof with the
routed-expert, mixer and GDN kernels bound by instructions, not bytes. Instruction-bound kernels
follow the core clock. Dense mat-vecs sit at 87–98 % of the roof and follow the memory clock.
Prefill is compute-bound (WMMA at 40–46 of 50–57 peak).

Why the estimate is cautious: `research/02` cites one llama.cpp report with no gain from 305 → 402 W
on this card. That was llama.cpp's kernels; this engine has never been measured against clocks
beyond `auto` vs `high` (equal after the ramp).

Test, one card run: A/B at (a) stock, (b) cap 402 W, (c) cap 402 W + −50…−75 mV, (d) + memory clock
1,350. Per step: the bit-identity gates first, then `round_profile` and the endpoint set. A step
that fails a gate or resets is discarded. `pp_power_profile_mode` is `BOOTUP_DEFAULT`; try `COMPUTE` in the same run (probably nothing with
the level forced high).

### 3. Cold load

The recorded cold load is 37.89 s for 32 GB (L7, first request after a reboot), about 0.85 GB/s.

Measured on the host, 2026-12-08, on an uncached copy of shard 1 (no GPU):

| Read path | Alone | With a second stream like the n-gram pre-read |
| --- | --- | --- |
| Drive, direct reads | 6.3–6.7 GB/s | — |
| Copy from the mapping (the loader until now) | 3.55 GB/s | 2.72 GB/s |
| File reads on 4 streams (`Model::read_at`, branch `cold-load`) | 5.86 GB/s | 4.58 GB/s |
| Warm, both shards cached | 19.3 → 26.6 GB/s | — |

So the first version of this section was wrong: the page-fault path is not a 0.5 GB/s path. Disk
reads explain about 8–12 s of the 37.89 s with the old loader and 5–7 s with the new one. Where the
other 25 s went (first use of the driver after boot, the card-side copy, something else on the
drive) is not known from the host; `bench/results/A1-20261208/run.sh` on the branch times a cold
load on the card with both paths.

Card result (`bench/results/A1-20261208/` on branch `cold-load`, both shards dropped from the page cache
before each cold load): server load cold 6.78 / 6.80 s → 4.35 / 4.35 s, warm 1.65 → 1.47 s; the hash of
all 911 tensors on the card matches on both paths. A cold page cache alone gives 6.8 s with the old
loader, so the 37.89 s after the reboot was mostly not the disk read and is not reproduced.

A side effect of the new path: shard 1 is no longer touched through the mapping, so the process's
resident size should fall from 31.7 GB to about 12 GB. The page cache still holds the file.

Related, memory rather than speed: the process shows 31.7 GB RSS, of which 31.3 GB is the mapped
GGUF. Shard 1 (20.5 GB) is never read again after upload; `research/05` planned to release it and
the code does not. It is clean cache, so it is not a leak, but with `vm.swappiness=180` the kernel
prefers pushing desktop memory into zram over dropping it. Releasing it trades 19 GB of RAM for a
cold reload after every idle unload (seconds instead of 1.5 s).

Further out: prompt state saved to disk. A 250K-token prefill takes 130 s; its K/V and state are
about 3 GB, a second or two to read back. Checkpoints already exist in host memory.

### 4. Hand-started servers cannot lock the n-gram table

`ulimit -l` is 8 MB in an interactive shell, `infinity` only under the llama-swap unit. A server
started by hand (every bench server) logs "not locked", and a cold row costs 0.4–1.0 ms per token
(TODO L7), which is 10–30 % of a token when it happens. Raising the limit for the user removes a
source of noise in every benchmark. Needs `! sudo` for a `limits.d` entry, or start bench servers
through `systemd-run --user`.

### 5. Compiler: one A/B worth doing, the rest is closed

Machine code comes only from Mesa's ACO at pipeline creation (26.3.1, which is the newest release).
P2 showed its schedulers are on and worth 1–3 %. Mesa main (27.0.0-devel, 5734e2284c92) is built in
`~/mesa-ab` and selected per process with `VK_DRIVER_FILES`, so the A/B changes nothing on the system.
Offline comparison of the decode kernels on the null device (`tools/shaderstats.sh window`): the two
compilers differ by −5 % to +6 % in instruction count per kernel, in both directions (`attn_sparse`
1,924 → 1,873, `mv_q6_k` 272 → 282, `hc_down_q8_0` at 1 column 909 → 866 and 12 instead of 8 waves
per SIMD). No clear direction: only the card can say, and the bit-identity gates must pass first.

Card result (same run): the gates pass bit for bit under Mesa main, and it is 0.7–0.9 % **slower** in
decode (306.9 / 297.9 / 299.7 → 304.7 / 295.3 / 297.5 tok/s on copy / long / reason, two alternating
runs each, repeatable to 0.3 %); prefill is equal. Dropped: stay on the system's Mesa.
`spirv-opt` in the build is not worth trying: NIR repeats those passes.

### 6. Harness: decode is no longer where a session spends its time

At 300 tok/s a 500-token answer takes 1.7 s. A 20K-token tool result takes 7 s of prefill; Qwen
Code's memory side query (8,413 tokens after every answer) costs 3.09 s cold. No real Qwen Code
session has been timed (G2 open). Until one is, prefill (X1, at 2,700 of the 3,500 target) and the
side-query path are more likely to move wall time than another decode kernel.

## Checked and not worth pursuing

Each of these is capped by the 0.8–2.2 % host share or was already measured.

| Item | Why not |
| --- | --- |
| Vulkan → HIP/ROCm, hipGraph, raw KFD/PM4 | measured in the spike: HIP launch 2.44 µs vs 0.11–0.19; `TODO.md` P closed it |
| Fence reuse, timeline semaphores, more queues, less spinning | all of submit + wait is about 76 µs per round (0.9 %) |
| Megakernel / fewer barriers | everything removed still leaves only 101–105 µs |
| Rust LTO, `target-cpu=native`, another allocator | host work is 64 µs per round |
| CPU governor, EPP, C-states, mitigations, SMT | same cap; the submit thread spins, so it never sleeps |
| Resizable BAR for speed | BAR traffic is 12 B per column; it is a robustness fix (BAR full), not a speed-up. the firmware offers only up to 1 GiB today |
| PCIe | already Gen4 x16, the card's maximum |
| Huge pages for the n-gram table | gather is 15–25 µs per round |
| ASPM, power profile, fan curve | microseconds or a few watts; fold into the run for candidate 2 |

## Housekeeping found on the way

- The desktop's idle daemon suspends after 30 minutes idle, which can cut a long unattended run. Fixed on branch
  `cold-load`: `tools/bench-b7.sh`, `bench-prefill.sh` and `console-prefill.sh` now hold an idle and
  sleep inhibitor for their run.
- No protocol (cold, 5-seed) B7 run exists since K6; M4's "0.50 ms to go" in `TODO.md` is stale.
  The newest warm medians are 305.4 / 297.3 / 299.7: within 1 % of M4 on long and reason, not past it.
- Another session's T3 card run was live during this audit; `bench/results/T3-20261208/` is unfinished.

## Verification

- The report itself: every number above traces to `TODO.md`, `TODO-history.md`,
  `bench/results/{T3,T4,B7,X1}-*`, or a sysfs/procfs read on 2026-12-08. Estimates are marked.
- Each candidate, when taken up: parity and bit-identity gates first, then `round_profile` at
  20K / 64K / 126K and the endpoint set at 131072 (plus 262144 for candidate 1), against the same
  run's stock baseline. Card runs only with the model unloaded and the user away, one approval per script.
