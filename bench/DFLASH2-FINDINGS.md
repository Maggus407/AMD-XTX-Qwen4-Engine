# DFlash2 on the RX 7900 XTX

On 2026-12-07 the existing MTP decoder was faster on all four workloads tested. The experiment used the Qwen4-35B-A3B UD-IQ4_XS target, Q8_0 target KV, a 65,536-token context, auto clocks and one request at a time. The base engine revision was `8f90611`.

| Uncached prompt | MTP tok/s | DFlash2, 3 proposals tok/s | DFlash2, 7 proposals tok/s |
|---|---:|---:|---:|
| Reasoning, 407 tokens | 261.5 | 193.5 | 206.7 |
| Copy, 1,307 tokens | 258.8 | 199.6 | 183.0 |
| Long, 19,505 tokens | 267.9 | 161.8 | 161.8 |
| Long, 65,291 tokens | 245.6 | 173.2 | 157.8 |

These are median committed decode rates over five seeds at temperature 1, top-p 0.95 and top-k 20. The output cap was 512 for the first three workloads and 192 for the last. Workspace tests overlapped part of the shorter-prompt run. The populated 64K run ran separately. Neither run covered the planned held-out coding suite. [Three-prompt results](results/dflash2-native-64k-04/summary.json) · [Populated 64K results](results/dflash2-native-64k-populated-01/summary.json)

## What cost time

Across 960 output tokens on the populated 64K prompt, MTP averaged 2.40 committed tokens per round in 9.62 ms. Three-proposal DFlash2 averaged 2.36 in 13.76 ms. Drafting took 2.35 ms versus 0.86 ms for MTP, and target verification took 11.20 ms versus 8.74 ms. Seven-proposal DFlash2 averaged 2.31 in 14.54 ms. The four-position verifier could check three proposals plus the anchor per pass. Only 50 of 416 rounds reused a tail from an earlier seven-proposal block. [Round traces and per-seed timings](results/dflash2-native-64k-populated-01/)

## If we revisit this

1. Reuse the RadixArk BF16 sidecar from revision `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`. The SHA-256 of `model.safetensors` is `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`.
2. Compare mixed target features, draft logits and selected proposals to a reference on identical inputs. Both widths matched the target's first 64 greedy output IDs on all four prompts. That checks emitted tokens. The verifier can preserve those tokens even when the drafter proposes poorly.
3. Measure a native eight-position verification pass against the four-position version on identical blocks. Include the cost of rejected proposals. At the observed 14.54 ms per round, matching 245.6 tok/s would require about 3.57 committed tokens per round. Remeasure that threshold if the wider pass changes the cost.
4. Repeat on representative coding prompts. RadixArk reported 3.91 output tokens per verification on SPEED-Bench coding with eight-position verification, an NVFP4 target, GB300 and concurrency 64. Acceptance depends on the workload and implementation. [RadixArk evaluation](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2#evaluation-results)
