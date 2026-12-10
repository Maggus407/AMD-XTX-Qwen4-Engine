# Depth-decode first-touch findings (B8 round_profile probes, 2026-12-09)

## Observation logged from the KV_SLOTS=0 probe run (trunk-probe-slots0.log)

- **Prefill crawl**: with `KV_SLOTS=0` the example's prefill slowed dramatically —
  20K depth: 41.8 s vs 12.7 s in the with-slots run; 100K depth: 92.4 s vs 63.2 s.
  Cause: `KV_SLOTS=0` also shrank the expert cache (slot planes share the MoeCache
  pool tail): 218 slots vs 332. The smaller cache thrashes prefill's ring-ahead
  expert streaming (constant re-DMA, PCIe-bound).
- **Fidelity caveat**: the example's MoeCache (332 slots with attention slots,
  218 without) is smaller than serving's 580 slots, so the example's expert-path
  numbers are pessimistic vs serving.
- **Serving impact estimate**: serving sits at the small-gap end of the first-touch
  effect: ~1–1.5 ms/round class for roughly the first ~100 rounds after a deep
  prefill ≈ 3–6 % amortized on long generations — real, but modest.

## Supporting numbers (window call, µs/round)

| Regime | First untimed pass | Later repeat | Gap |
|---|---|---|---|
| 20K / 2col (with slots) | 8,955–9,521 round | ~9,247 | none (noise) |
| 100K / 2col (with slots, 332 expert) | 10,822 | ~9.3K equiv | −1,539 (round) |
| 100K / 3col (with slots) | 12,457 | — | −978 (round) |
| 100K / 2col (KV_SLOTS=0, 218 expert) | 13,941 | 9,773 | −4,168 |
| 100K / 3col (KV_SLOTS=0) | 13,028 | 12,150 | −878 |

Warm-state phase accounting (slots=0, 100K/2col): window call 9,366 = tier 0 +
ensure 994 (96 calls) + runs 8,498 (120 calls) + rest ≈ 0. `tier_before` ≈ 0 even
at depth in every run (ring-mirror hypothesis retracted).

## Mechanism status

- Attention slot/promote warmth: **ruled out** — the first-touch gap persists (and
  grows ~3×) without the attention slot cache.
- Expert-cache cold start (`ensure()` synchronous host→card DMA storm in the first
  windows at a new depth region): **confirmed by direct attribution** — gap tracks
  inversely with MoeCache size (332 slots → −1.5 ms; 218 slots → −4.3 ms), and the
  first-pass phase run (B8-20261209-212817, serving-like 331-slot cache) splits it:
  100K/2col first pass `tier 0 + ensure 2,784 + runs 8,799` (window call 11,251 µs)
  vs warm `ensure 424 + runs 8,552` (window call 8,834). Cold excess ≈ ensure Δ
  +2,360 µs/round ≈ the measured repeat gap (−2,072 µs round); runs Δ only ~250 µs
  (no GPU-side contention inflation), tier 0 in both passes.
- The 20K-vs-100K asymmetry is explained by the same component: first-pass ensure
  premium at 20K is only ~0.2–0.7 ms (748 vs 506 warm) → no visible gap. Why deep
  prefill leaves a less decode-aligned expert cache (LFU decay vs PCIe contention
  with cold KV reads) stays open but does not block the conclusion.
- Serving-relevant fix direction if pursued: pre-warm MoeCache across the
  prefill→decode transition. Unproven payoff (~3–6 % of early deep-decode rounds).