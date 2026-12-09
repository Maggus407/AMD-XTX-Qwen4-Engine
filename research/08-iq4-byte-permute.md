# An exact four-weight lookup for the RX 7900 XTX

8 December 2026

**Building the IQ4 weights directly as FP16 in registers cut the affected kernel's GPU time by 2.96% on the RX 7900 XTX.** Across eight runs, whole-prefill time fell by 0.28% on average, with opposite results in the two run orders. The kernel improvement reproduced. A whole-prefill gain at this scale remains uncertain. [Signed-byte compiler patch](probes/iq4-prefill/mesa.patch) · [Direct FP16 extension](probes/iq4-prefill/fp16.patch) · [Shipping shader](../kernels/gemm_exps_iq4_xs.comp)

## Physical RX 7900 XTX results

The original and patched drivers used the same release binary, model, prompt and automatic GPU power setting. Each of the eight timing processes warmed up, then processed six 1,024-token chunks with a 131,072-token context allocation, Q8 cache and serving MTP enabled. The rows below are means per chunk over four runs per driver. The kernel row sums 80 GPU dispatches per chunk. The wall row times the prefill call in a separate pass with GPU timestamps disabled and excludes CPU prompt-embedding gathering. [Forward-order measurements](../bench/results/iq4-permute-20261208/abba/timings.txt) · [Reverse-order measurements](../bench/results/iq4-permute-20261208/baab/timings.txt)

| Measured quantity | Original | Direct FP16 | Change |
| --- | ---: | ---: | ---: |
| IQ4 expert gate/up GPU time per chunk | 75.47 ms | 73.23 ms | −2.96% |
| Whole-prefill wall time per chunk | 357.88 ms | 356.87 ms | −0.28% |
| Prefill throughput over timed calls | 2,861 tok/s | 2,869 tok/s | +0.28% |

The kernel took less time in all four adjacent control–candidate pairs, with reductions from 1.63% to 4.23%. For whole prefill, the first four-run block (control–candidate–candidate–control) was 0.11% slower with the patch. The reversed block was 0.68% faster. These measurements cover the first 6,144 prompt tokens. They establish a kernel-level gain. The end-to-end API and 256K decode paths were outside this benchmark. [Per-depth times and run metadata](../bench/results/iq4-permute-20261208)

The physical compiler reported applying the rewrite. In both completed blocks, each driver produced identical float32 logits over the entire 248,320-token vocabulary at 512 positions after a 2,560-token prefill. All four 508,559,408-byte dumps had SHA-256 `17a4f3245661dc37e7ba9596debb5e65089876821c552fd38ef2f9b2882d4949`. One preliminary attempt at the reversed block stopped between parity tests when VRAM briefly exceeded the runner's idle threshold. Its timings are excluded. [Hardware parity log](../bench/results/iq4-permute-20261208/baab/candidate-parity.log) · [Binary hashes](../bench/results/iq4-permute-20261208/binaries.sha256)

## Result on the production prefill shader

I compiled identical SPIR-V with the same Mesa commit, `5734e2284c92`, using ACO, Navi31 and wave32. The drivers differed only in the experimental NIR pass. The SPIR-V SHA-256 was `b94513fcd736a7ee766404e5b1b0e59c30bcb514e9b160a16cb447f2908aa72c`, identical to the module embedded in the release prefill test. Mesa's no-op DRM device allowed all three compiles to run offline. The figures below describe the whole compiled shader. [Build and controls](probes/iq4-prefill/build.sh) · [Engine pipeline selection](../crates/engine/src/decode/prefill/build.rs)

| ACO statistic | Control | Signed-byte lookup | Direct FP16 |
| --- | ---: | ---: | ---: |
| Instructions | 767 | 732 | **678** |
| Vector memory instructions | 102 | 70 | **70** |
| Vector ALU instructions | 458 | 478 | **422** |
| Machine code, bytes | 4,660 | 4,488 | 4,340 |
| VGPRs / waves per SIMD | 168 / 9 | 168 / 9 | 168 / 9 |
| Scratch bytes / spilled registers | 0 / 0 | 0 / 0 | 0 / 0 |
| Estimated latency, lower is better | 24,917 | 24,261 | 23,405 |
| Estimated inverse throughput, lower is better | 13,852 | 14,012 | **13,564** |

The signed-byte variant used eight pairs of byte permutes. ACO then emitted integer-to-FP32 and FP32-to-FP16 conversions. That version's inverse-throughput estimate worsened by 1.16%. For the second variant, each of the 16 known weights is represented by its low and high FP16 bytes. Four permutes perform both byte lookups for four weights. Two more interleave the four low and four high bytes into two ready-to-store pairs. This costs more permutes but removes the per-weight conversions. The resulting shader uses fewer vector ALU **and** vector memory instructions than the control. [Direct FP16 lowering](probes/iq4-prefill/fp16.patch)

**Correctness.** I traced the expressions feeding all four FP16 shared-memory weight stores in the final NIR from each driver. Each packed input word saw all 65,536 four-index combinations, with the unused nibbles varied too. The control and both variants each matched an independently indexed and FP16-packed reference on **2,097,152 weight values**. I also compiled the adjacent three-product IQ4 shader as a negative control. Its complete compiler dumps were byte-identical across drivers. [Tile verifier](probes/iq4-prefill/verify_tiles.py) · [Original weight unpacking](../kernels/inc/w16s_iq4_xs.glsl)

## How two eight-byte tables can represent sixteen weights

Each 4-bit IQ4 code selects one of 16 signed integers from −127 to 113. An AMD `v_perm_b32` instruction has room for eight table bytes across two source registers. Its four selectors act independently, so it can produce four result bytes in one instruction. Selectors 0–7 read a byte directly. Selectors 8–11 replicate the sign bit of source bytes 1, 3, 5 or 7, selector 12 produces zero, and selectors 13–15 produce all ones. The familiar two-table implementation looks up both halves and builds a mask to choose the right result for each byte. [IQ4 shader and codebook](../kernels/mvr_iq4_xs.comp) · [Mesa instruction semantics](https://gitlab.freedesktop.org/mesa/mesa/-/blob/5734e2284c92/src/compiler/nir/nir_opcodes.py) · [AMD RDNA 3 ISA](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna3-shader-instruction-set-architecture-feb-2023_0.pdf)

The alternative is to **precompute what the other lookup will contribute**. For index 13, for instance, the low table produces `0xff`. Store the bitwise complement of weight 13 at position 5 of the high table. XOR the two outputs and the original weight reappears. For selectors 8–11 the correction depends on another stored byte's sign. Encoding positions 7 down to 0 resolves those dependencies because the referenced position `2i + 1` is always greater than `i` for `i = 0…3`. This construction works for any 16-entry table of byte values.

```text
q = four indices, each in the low nibble of its own byte
lo = PERM(0x091522cf, 0x40529881, q)
hi = PERM(0x8ea6ba35, 0x26190dfe, q XOR 0x08080808)
four signed IQ4 values = lo XOR hi
```

These constants encode all 16 signed weight bytes. The direct FP16 variant applies the same construction twice, once to each byte of a half-precision value. The GGUF supplies the original indices. The compiler pass recognizes the exact shader hash, codebook bytes and nibble extraction. Register-based dequantization has prior art. FLUTE studies how the memory path for table lookups affects quantized inference. The two variants here exploit the precomputed XOR correction. [FLUTE](https://arxiv.org/abs/2407.10960) · [Local prior-art audit](03-prior-art-strata.md)

## Isolating the instruction sequence

The CPU probe read the 16 values from the actual shader and checked all `16⁴ = 65,536` four-index combinations against direct indexing. A second check compiled the byte-permute evaluator from Mesa's NIR source at commit `5734e22` for the CPU and reproduced every result. I then used AMD Clang 24.0.0git, target `gfx1100`, at `-O3` to compile the isolated fragments. The counts below are static assembly instructions. Each row pair has identical inputs and output types. [Reproducible probe](probes/iq4_perm.py)

| Fragment | Vector ALU instructions | Shared-memory loads |
| --- | ---: | ---: |
| Four prepared indices → packed bytes, ordinary two-table mask selection | 7 | 0 |
| Four prepared indices → packed bytes, XOR encoding | **4** | **0** |
| Four low nibbles of a weight word → four FP32 values, shared float table | 11 | 4 |
| Four low nibbles of a weight word → four FP32 values, XOR encoding | 14 | 0 |

The first pair isolates the encoding improvement. The second illustrates a separate decode trade-off. The decode shader reads float values from workgroup shared memory. The XOR path extracts and converts signed bytes, which consumes much of its advantage in LLVM. Both float fragments are stand-alone functions. The shared-table version takes a table base pointer, while the production compiler can know the shared array's offset. These fragment counts exclude scalar setup, waits and delay instructions. [Current decode row loop](../kernels/inc/mvr_iq4_xs_walk.glsl) · [K10 measurements](../bench/results/K10-20261208/analyze.txt)

From the repository root, the first command verifies the encoding and the other two reproduce the assembly on this machine.

```sh
python3 research/probes/iq4_perm.py
python3 research/probes/iq4_perm.py --emit-c > /tmp/iq4-perm-probe.c
/opt/rocm/llvm/bin/clang -target amdgcn-amd-amdhsa -mcpu=gfx1100 -nogpulib -O3 -S /tmp/iq4-perm-probe.c -o /tmp/iq4-perm-probe.s
```

## Reproducing the driver comparison

The first command builds all three process-local drivers into a new directory, compiles both prefill shaders and replays the weight-tile check. Use a Mesa checkout containing the pinned commit. The second command compares the stock and direct FP16 drivers on the physical card and requires an idle window.

```sh
research/probes/iq4-prefill/build.sh ~/mesa-ab/src target/iq4-fresh
research/probes/iq4-prefill/run-card.sh target/iq4-fresh
research/probes/iq4-prefill/run-card.sh target/iq4-fresh BAAB
```

The third command repeats the comparison with the order reversed. Each block records raw per-depth JSONL files and a timing summary in a fresh directory under `target/`. [Card runner](probes/iq4-prefill/run-card.sh) · [Timing summary](probes/iq4-prefill/summarize.py) · [Profiler](../crates/engine/tests/prefill.rs)
