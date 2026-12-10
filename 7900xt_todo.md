# 7900 XT TODOs — branch `7900xt-moe-cache-streaming`

Tracker for the XT adaptation's open items, kept separate from `TODO.md` (the XTX-era
plan, frozen here). Tags follow `TODO.md` conventions: `host` = no GPU needed ·
`card` = needs the free GPU. Numbers are measured on the 20 GiB RX 7900 XT box.

## Open

- [ ] XT1 `card` **Confirm the expert-DMA cold-start storm in serving config.** Serve
  `long128k` with `--round-log`; compare per-round ms of the first ~100 rounds against
  later ones. The example's numbers are pessimistic (331-slot MoeCache vs serving's
  580); the storm costs ensure Δ +2,360 µs/round cold there (B8-20261209-212817).
  Gates XT2.
- [ ] XT2 `card` **Pre-warm MoeCache across the prefill→decode transition** — only if
  XT1 confirms. Seed the cache from prefill's ring-ahead expert streaming, or run dummy
  `ensure`s at decode start; measure per `bench/PROTOCOL.md`. Ceiling ~3–6 % of early
  deep-decode rounds (~1–1.5 ms/round for the first ~100 rounds after a deep prefill).
  Every risky change gets a switch and keeps the plain path (TODO.md rules).
- [ ] XT3 `host` **`round_profile` fidelity.** Align the example's reserve / MoeCache
  sizing with serving's `dyn_reserve` so expert numbers stop being pessimistic: example
  331 slots vs serving 580; the KV_SLOTS=0 run (B8-20261209-211951) showed how
  size-sensitive prefill is — 41.8 s vs 12.7 s at 20K depth when the cache shrank to
  218 slots.
- [ ] XT4 `card` **Depth-prefill mystery** (carried, parked): XT prefill drops
  3,255 → 2,368 tok/s from short to 128K (−27 %, post-merge) while XTX stays flat; residency and
  tiering ruled out. No prefill profiler exists (`bench.rs`: "no prefill path yet").
  Cheap zero-code first step: `PF_MAX_TOK=4096` probe at depth (F-section item).
  Biggest remaining TTFT item: 54.1 s at 128K (ctx 262144) vs 0.62 s short.
  External claim to verify before investing: "Avalon" reports 6,258 tok/s prefill on the
  same GPU (vs our 3,110–3,255 short / 2,286–2,435 at 128K; their cited 2,817 baseline
  matches no current measurement). If real, prefill has ~2× kernel-level headroom and the
  P-section's 5–8 % ceiling for compiler/hipBLASLt work is too pessimistic; the
  chunk-size hypothesis tests with the PF_MAX_TOK probe above.
- [ ] XT5 `host` **(droppable)** Why deep prefill leaves a less decode-aligned expert
  cache (LFU decay vs PCIe contention with cold KV reads) — only matters if XT2's design
  needs it.

## Settled on this branch — do not re-litigate

- Hot-ring trigger `> 65536` + `park_live()` + checkpoint cadence: committed `6087a8f` /
  `8adbda1`. ctx 131072 gets hot 65536 + 4,096 slots and the 4-layer spill budget holds;
  beats the ctx-262144 baseline at 128K (short +26 %, long128k +9.7 %, TTFT 57.7 →
  52.6 s). Warm→cold→warm resumes at 95.4 % hit.
- `--spec 3` rejected (`746ab85`): +1.7–2.5 % decode for 3.3× TTFT — depth steals MoeCache
  slots (580→361) and prefill ring (2→1). Spec 2 stays.
- KV-side VRAM tuning is dead in both directions: more slots ≤ 1 % gain / −6 % decode;
  smaller ring −14/−15 % prefill / +16–18 % TTFT. 64K hot ring / 4,096 slots correctly
  sized.
- Depth-decode first-touch attributed to the `ensure()` expert-DMA cold-start storm;
  slot/promote warmth ruled out by the KV_SLOTS=0 probe; `tier_before` ≈ 0 even at depth.
  Instrumentation committed `954603b` / `61693de`; details in
  `bench/results/B8-20261209-{211951,212817}/NOTES.md`.
- 300 tok/s is unreachable on the 20 GB card (XT ceiling ~95 TFLOPS vs XTX 122.9;
  realistic all-resident ceiling ~230 tok/s). RGP tracing is banned on this machine (it
  locked the GPU; required a reboot).
- Upstream sync: merged `26bdcce` (2026-12-10 — fused prefill kernels F13–F15, vision/video) as
  `58897be`, after LF-normalising the scp'd decode sources (`168c1df`) and passing the new
  `handed` flag to `Session::make_room` from `park_live()`. Post-merge bench: short +4.6 %
  prefill / +4.7 % decode (3,254.6 / 181.2), long128k better across the board (2,367.8 /
  199.2 / TTFT 54.1 s), long250k −2 % (noise). Results:
  `bench/results/7900xt-58897be-20261209-215412-postmerge.*`.
- Legacy GPU parity gates (`prefill_vs_steps`, `window_vs_steps`, spec `slots` / `two_turns`)
  never fit the 20 GiB box — XTX-era harness constants: the 1 GiB load reserve leaves 156 MiB
  free against 196 MiB needed, and single buffers of 3.99 / 5.74 GB exceed `ARENA_MAX` (2 GiB).
  Dropped per owner; do not re-litigate. The new upstream kernel gates `hc_upmix` + `i8_gemm`
  pass on XT. Fixtures provisioned: `~/Tiel/prompts/{long,reason,doc}.txt` copied from
  `bench/workloads/long128k.txt`.