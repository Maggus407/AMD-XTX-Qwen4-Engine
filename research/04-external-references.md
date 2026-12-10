# 04 — External references for a single-model Qwen4-35B-A3B engine (RX 7900 XTX)

Research date: 2026-12-04 (model release day). Desk research only; nothing was installed or run.

## 0. How to read this file

Verification levels used below:

- **[RAW]** — I downloaded the raw file (JSON / Markdown / source / PDF text) and read the values directly. Exact.
- **[PAGE]** — I opened the page through a fetch tool that returns a model-written summary of the page. Numbers are
  as reported by that summary; treat them as accurate but re-check any figure before it becomes a design constant.
- **[SEARCH]** — seen only in search-result snippets or second-hand in another page. Weak.
- **not verified** — could not open, or the page did not contain the claimed content.

Raw copies used for [RAW] items are in the session scratchpad (ephemeral, may vanish on reboot):
`/tmp/claude-1000/s/501200516489/scratchpad/hf/` (HF configs, READMEs),
`/tmp/claude-1000/s/501200516489/scratchpad/src/` (`modeling_qwen4_moe.py`, `configuration_qwen4_moe.py`, `qwen4exp.cpp`, llama.cpp sources),
`/tmp/claude-1000/s/501200516489/scratchpad/paper/paper.txt` (Strata paper text),
`/tmp/claude-1000/s/501200516489/scratchpad/pr7790.json` (Strata PR body).

Local baseline to beat (measured by the project owner, not by this research): llama.cpp master, Vulkan, RX 7900 XTX,
UD-IQ4_XS, 131072 ctx, q8_0 KV, MTP depth 2 = **136–147 tok/s decode, ~2200 tok/s prefill**.

---

# Part A — Authoritative model documentation

## A1. Official model card, files, config

### A1.1 Model card — `Qwen/Qwen4-35B-A3B`
- URL: https://huggingface.co/Qwen/Qwen4-35B-A3B — repo created 2026-12-03T02:45Z, last modified 2026-12-04T04:11Z, sha `849378c8db0d4537b7c6731738147378729d8920` **[RAW: HF API + README.md]**
- Licence: **apache-2.0** (LICENSE file 11,544 bytes). Pipeline tag image-text-to-text. Safetensors param count: **56,823,261,808 BF16** (+35 I64).
- Model overview, quoted from README.md:
  - "Number of Parameters: 35B with 3B activated, plus 20B n-gram embedding and 2B MTP"
  - Hidden Dimension 2048; Token Embedding 248320 (padded); "N-gram Embedding: 10,000,000 (bigrams/trigrams at layer 2)"
  - Number of Layers 40; "Hidden Layout: 10 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE))"
  - Gated DeltaNet: "Number of Linear Attention Heads: 32 for V and 16 for QK", head dimension 128
  - Qwen Sparse Attention: 16 Q heads, 2 KV heads, head dim 256, RoPE dim 64; "Indexer Structure: MQA with 4 Query Heads and 1 Shared Key Head", indexer head dim 128; "Budget: 512 blocks or 2048 tokens"
  - MoE: 256 experts, "8 Routed + 1 Shared", expert intermediate dim 512
  - "Gated Residual: Number of Branches: 4, Bottleneck Rank: 256"
  - "MTP: 1 layer, trained with multi-steps"
  - "Context Length: 1,048,576 natively."
- Recommended sampling (README, quoted):
  - Thinking: `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`
  - Non-thinking: `temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0`
- Reasoning effort: `reasoning_effort` ∈ {`xhigh`, `high` (default), `low`, `off`}; `preserve_thinking` on by default;
  `enable_thinking=False` ≡ `reasoning_effort="off"`. "the model may judge a task simple enough to answer directly without thinking, even at non-`off` reasoning effort levels."
- Output limits recommended: reasoning 262,144 tokens, final response 131,072 tokens.
- Serving engines named: SGLang, vLLM, TokenSpeed (production); llama.cpp, ollama, unsloth, mlx-vlm, LiteRT-LM (local) "as well as by specialized inference engines for Qwen4".
- Citation block: tech report "On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability" (Qwen Team, Aug 2026).
- **Not on the model card:** no mention of NVFP4 KV cache, no FP8 mention (separate repo), no GitHub repo link, no arXiv link, the words "engram"/"PLE" do not appear (it says "n-gram embedding").
- Relevance: the authoritative shape/sampling spec. The engine must default to top-k 20 / top-p 0.95 / temp 1.0 in thinking mode.

### A1.2 File list of the official repo **[RAW: HF tree API]**
- 33 safetensors shards, total repo 113,675,734,287 bytes (~113.7 GB BF16). No separate "n-gram table" file: the table is inside the shards (shards 13–30 are ~3.22 GB each; that run is consistent with the 41 GB BF16 table, but the shard→tensor map was not opened).
- Other files: `config.json` (3,831 B), `generation_config.json` (201 B), `tiktoken.model` (4,827,458 B), `encoding_qwen4.py` (32,745 B), `tokenization_qwen4.py` (14,766 B), `processing_qwen4.py` (31,336 B), `qwen4_detector.py` (7,781 B, SGLang tool-call parser), `tokenizer_config.json`, `preprocessor_config.json`, `video_preprocessor_config.json`, `README-tokenizer.md`, and `tokenizer-compat/` {`chat_template.jinja` 11,897 B, `tokenizer.json` 13,305,274 B, `vocab.json`, `merges.txt`, `tokenizer_config.json`}.
- MTP weights are in the main checkpoint under the `mtp.*` prefix (the transformers model lists `^mtp\.` in `_keys_to_ignore_on_load_unexpected`, i.e. the HF reference code does **not** run the MTP head).

### A1.3 `config.json` (text_config) — exact values **[RAW]**
URL: https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json

| key | value | | key | value |
|---|---|---|---|---|
| architectures | `Qwen4MoeForConditionalGeneration` | | model_type | `qwen4_moe` / text `qwen4_moe_text` |
| hidden_size | 2048 | | num_hidden_layers | 40 |
| vocab_size | 248320 | | max_position_embeddings | 1048576 |
| layer_types | 10 × [linear, linear, linear, full_attention] | | full_attention_interval | 4 |
| num_attention_heads | 16 | | num_key_value_heads | 2 |
| head_dim | 256 | | partial_rotary_factor | 0.25 (→ 64 rotary dims) |
| rope_theta | 10000000 | | mrope_section / interleaved | [11, 11, 10] / true |
| linear_num_key_heads | 16 | | linear_num_value_heads | 32 |
| linear_key_head_dim | 128 | | linear_value_head_dim | 128 |
| linear_conv_kernel_dim | 4 | | mamba_ssm_dtype | float32 |
| output_gate_type | sigmoid | | hidden_act | silu |
| num_experts | 256 | | num_experts_per_tok | 8 |
| moe_intermediate_size | 512 | | shared_expert_intermediate_size | 512 |
| hc_count | 4 | | hc_lowrank | 256 |
| indexer_budget | 2048 | | indexer_compress_ratio | 4 |
| indexer_n_heads | 4 | | indexer_kv_heads | 1 |
| indexer_head_dim | 128 | | rms_norm_eps | 1e-06 |
| ngram_size | 3 | | heads_per_ngram | 8 |
| ngram_vocab_size_base | 10000000 | | make_ngram_vocab_size_divisible_by | 512 |
| ple_layer_ids | [2] (1-based) | | ple_embed_dim | 2048 |
| ple_conv_kernel_size | 4 | | split_ngram_parts | 128 |
| mtp_num_hidden_layers | 1 | | mtp.layer_types | ["full_attention"], hybrid true, rope_theta 1e7 |
| mtp_use_dedicated_embeddings | false | | tie_word_embeddings | false |
| bos_token_id / eos_token_id | 248044 / 248044 | | dtype | bfloat16 |
| transformers_version | 5.26.0.dev0 | | router_aux_loss_coef | 0.001 |

Defaults that are *not* in config.json but come from `configuration_qwen4_moe.py` **[RAW]**: `seed = 1234` (n-gram hash seed), `norm_topk_prob = True`.

Vision config: depth 27, hidden 1152, intermediate 4304, 16 heads, patch 16, temporal patch 2, spatial merge 2, out_hidden 2048, num_position_embeddings 2304. Token ids: image 248056, video 248057, vision_start 248053, vision_end 248054.

### A1.4 `generation_config.json` **[RAW]**
`bos_token_id 248044`, `do_sample true`, `eos_token_id [248046, 248044]`, `pad_token_id 248044`, `temperature 1.0`, `top_k 20`, `top_p 0.95`.

### A1.5 Tokenizer and chat template **[RAW: README-tokenizer.md, tokenizer_config.json, chat_template.jinja]**
- "Qwen4 uses the same BPE vocabulary as the Qwen3.5 series", loaded through `tiktoken` (`tiktoken.model`). Reference encoder is Python (`encoding_qwen4.py`, needs `trust_remote_code=True`).
- Special ids: `<|endoftext|>` 248044 (pad), `<|im_start|>` 248045, `<|im_end|>` 248046 (eos), `<think>` 248068. `model_max_length` 1048576. `add_bos_token` false.
- Pre-tokenize regex (from tokenizer_config): `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
- Reference prompt for `reasoning_effort="high"` (exact ids printed in README-tokenizer.md):
  `<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n…<|im_end|>\n<|im_start|>assistant\n<think>` — i.e. the effort level is a **system-message sentence**, and the generation prompt ends with the `<think>` control token (248068).
- **Gotcha:** the reference encoder tokenizes user text with special tokens disallowed, so a literal `<think>` typed by the user becomes ordinary pieces (` <`, `think`, `>` = 361, 26003, 29). The Jinja compat path cannot reproduce that exactly: "although it produces the same formatted text, the resulting token IDs can be different". An engine that takes pre-rendered text must tokenize message bodies without special-token parsing.
- Tool-call wire format (from `response_template` in tokenizer-compat): `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>…</tool_call>`; reasoning between `<think>`…`</think>`.
- The Strata PR found the GGUF pre-tokenizer kind `qwen4` to be "the qwen35 split with `ignore_merges` (whole-piece lookup before BPE)" **[RAW: PR body]**.

### A1.6 FP8 checkpoint — `Qwen/Qwen4-35B-A3B-FP8` **[RAW: tree API, config.json]**
- URL: https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8 — 33 shards, repo total 60,201,793,333 bytes (~60.2 GB).
- `quantization_config`: `quant_method "fp8"`, `weight_block_size [128, 128]`, `activation_scheme "dynamic"`, `weight_per_tensor false`. `modules_to_not_convert` lists lm_head, embed_tokens, every hyper-connection matrix, every GDN projection/conv, router `mlp.gate`, the shared expert and its gate — so in practice **only the routed experts (and the n-gram table) are block-FP8**; all dense paths stay BF16.
- vLLM's numbers for it **[PAGE]**: FP8 model 39.7 GB GPU-resident + 20.5 GB n-gram table; BF16 72.7 GB + 41 GB table.
- Relevance: tells us which tensors the vendor considers quantization-safe (routed experts, n-gram table) and which it keeps at full precision (hyper-connections, GDN, router).

### A1.7 "Trained for an NVFP4 KV cache"
- Source of the claim is the **vLLM day-0 blog**, not the model card: the page says the model "is trained for an NVFP4 KV cache", NVFP4 is "3.6x smaller than BF16", a 1M-token context needs about 8 GiB of NVFP4 cache vs 80 GiB for BF16 full attention in all 40 layers **[PAGE]**.
- Not found on the HF model card, the HF blog, or the SGLang cookbook (the SGLang page describes an NVFP4 *weights* checkpoint, "NVFP4 routed experts + FP8 PLE", and an FP8 indexer cache, but no NVFP4 KV). The tech-report abstract does not mention it either. **Treat as single-source.**
- Relevance: it suggests K/V tolerate ~4.5-bit block-scaled quantization, which supports using a compact KV format on a 24 GB card (llama.cpp q8_0 KV is the conservative choice already in the baseline).

### A1.8 Official blog / GitHub / paper
- HF blog "Qwen4": https://huggingface.co/blog/qwen4 (source https://github.com/huggingface/blog/blob/main/qwen4.md) **[PAGE]**. States "~35B main parameters and ~3.8B active parameters per token" plus "~20.5B Per-Layer N-gram Embedding (PLE) parameters"; describes QSA, gated residuals, PLE (16 rows per token: 8 lookups for the last two tokens, 8 for the last three); llama.cpp command `llama serve -hf ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M --spec-type draft-mtp --spec-draft-n-max 3` with "22%" speedup on an M5 with Q4.
- Tech report: **arXiv:2608.30320**, "On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability", submitted 2026-08-31, 36 authors (first Zihan Qiu, last Dayiheng Liu) — https://arxiv.org/abs/2608.30320 **[PAGE, abstract only]**. Covers Gated DeltaNet + one full-attention layer in four, QSA with a compressed indexer at micro-block granularity, four-branch "Gated Residual", single-layer n-gram embedding prefetched from host memory, Muon optimizer. Abstract does not mention MTP or NVFP4. Full PDF not read.
- Qwen blog https://qwen.ai/blog?id=qwen4-35b-a3b — **not verified** (JS-rendered, fetch returned only the word "Qwen"). Same for https://qwen.ai/blog?id=qwen4-max.
- Official GitHub repo/README specific to Qwen4: **not found / not verified**. The model card links none.
- No Qwen4-specific arXiv paper found; the card cites only the Aug-2026 tech report and itself.

---

## A2. Reference implementations

### A2.1 Hugging Face transformers **[RAW source + PAGE for PR]**
- PR: https://github.com/huggingface/transformers/pull/51678 "Add qwen4", author vasqu, opened and merged 2026-12-03 (commit `e5f7ee3`).
- Files (raw URLs fetched OK):
  - https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py (2,779 lines)
  - https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/configuration_qwen4_moe.py (352 lines)
  - Docs pages `en/model_doc/qwen4` and `en/model_doc/qwen4_moe`. A dense `qwen4` model family also exists (directory not opened).
- Key classes: `Qwen4MoeTextGatedDeltaNet`, `torch_recurrent_gated_delta_rule`, `torch_chunk_gated_delta_rule`, `Qwen4MoeTextQSAIndexer`, `select_compression_indices`, `Qwen4MoeTextAttention`, `Qwen4MoeTextGatedResidual`, `Qwen4MoeTextNGramEmbedding`, `Qwen4MoeTextPLELayer`, `Qwen4MoeTextTopKRouter`, `Qwen4MoeTextSparseMoeBlock`, `Qwen4MoeTextDecoderLayer`.
- **No MTP in transformers** (mtp.* weights ignored). The MTP reference is llama.cpp's `graph_mtp`.
- Relevance: this is the numerical ground truth for every component in A3; use it to generate test vectors.

### A2.2 llama.cpp
| PR | Date | What it added | Verification |
|---|---|---|---|
| [#27742](https://github.com/ggml-org/llama.cpp/pull/27742) "model: add Qwen3.8-Flash-Next (qwen4exp)", danielhanchen | opened 2026-08-26, merged ~08-27 | Arch `qwen4exp`, converter, graph: GDN (sigmoid output gate), MoE via `build_moe_ffn`, interleaved M-RoPE (`LLAMA_ROPE_TYPE_IMROPE`), hyper-connections, PLE (host-side hash in `set_input` + `ggml_get_rows`), QSA with an optional third cache in `llama_memory_hybrid`. No ggml op changes. Reported: wikitext-2 PPL 4.0068 vs 4.0126 reference; QSA bit-identical to dense below budget; above budget (8192 tokens) diverges on 3% of positions; indexer selection mean Jaccard 0.975. | [PAGE] |
| [#27941](https://github.com/ggml-org/llama.cpp/pull/27941) "qwen4exp: fix seq_cp, block position keying, mtmd input, cuda abort, add tests" | Sep 2026 | State-copy / PLE-state / multimodal fixes | [SEARCH] |
| [#28243](https://github.com/ggml-org/llama.cpp/pull/28243) first MTP attempt | closed | Superseded by #29761 | [PAGE, second-hand] |
| [#29761](https://github.com/ggml-org/llama.cpp/pull/29761) "Qwen4Exp: add MTP", am17an | opened 2026-09-30, merged 2026-10-01 | `--spec-type draft-mtp`, `--spec-draft-n-max`. Author benchmark DGX Spark, IQ4_XS, n-max 3: decode 28.36 → 43.88 t/s (1.55×), acceptance 0.640. MTP context uses `llama-hybrid-idx` memory. | [PAGE] |
| [#31185](https://github.com/ggml-org/llama.cpp/pull/31185) "feat: external PLE file loading", pwilkin | opened 2026-10-26, merged 2026-11-09 (`5f490d7`) | `--ple` / `--shard` (aliases) to load the n-gram table from a separate GGUF; converter flags `--ple-only`, `--no-ple`. Note from author: PLE "is read randomly all the time", so put it on the fast drive. | [PAGE] |
| [#33626](https://github.com/ggml-org/llama.cpp/pull/33626) "model: qwen4", ngxson (co-authors Sigbjørn Skjæret, Pedro Cuenca, Pascal) | opened and merged 2026-12-03 (`74e7f44`) | Maps HF `Qwen4Moe*` onto the existing `qwen4exp` graph; fused tensors (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`), in-file MTP block (`nextn_predict_layers=1`), `qwen4` pre-tokenizer, chat template + `reasoning_effort`. Labels: model, testing, server, conversion. PR body is one line ("Matching upstream transformers PR: huggingface/transformers#51678"); no perf numbers. | [PAGE] |

- Source file: https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen4exp.cpp (1,514 lines **[RAW]**), plus `src/models/delta-net-base.cpp`, `src/llama-memory-hybrid-idx.cpp`, `conversion/qwen4exp.py`.
- Official GGUFs: https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF **[RAW tree]** — Q4_K (3 shards: 10.9 MB metadata + 27.99 GB + 4.90 GB), Q8_0 (10.9 MB + 42.62 GB + 6.37 GB), `mmproj-Qwen4-35B-A3B-Q8_0.gguf` 614 MB, `mtp-Qwen4-35B-A3B-{BF16 3.76 GB, Q8_0 2.01 GB, Q4_0 1.07 GB}.gguf`.
- Relevance: the only open implementation of the MTP head and of the GGUF tensor naming the engine will load. It is also the baseline being beaten.

### A2.3 vLLM
- Day-0 blog: https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b (2026-12-04) **[PAGE]**. Base support since August: https://github.com/vllm-project/vllm/pull/53896. Recipe: https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B. Details in B5.
- Flags of note: `--kv-cache-dtype nvfp4`, `--attention-config.indexer_kv_dtype fp8`, MTP with 3 speculative tokens and `index_share_for_mtp_iteration`, `--tool-call-parser qwen4`, `--reasoning-parser qwen4`.

### A2.4 SGLang
- Flash-Next blog: https://www.lmsys.org/blog/2026-08-26-qwen-flash-next (2026-08-26) **[PAGE]**. Best plain-language + precise description of QSA, Gated Residual kernels, PLE offload, IndexShare MTP (details in A3 and B10).
- Qwen4 cookbook: https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B **[PAGE]**. Checkpoint sizes "about 106 GiB (BF16), 56 GiB (FP8), 44 GiB (NVFP4), including PLE". RTX 5090 with PLE in host RAM: 248.74 tok/s end-to-end, accept length 3.30, 2.25 ms median TPOT, 27.72 GiB peak VRAM. AMD recipe (MI350X/MI355X only) uses AITER + FlyDSL env vars.

### A2.5 MLX
- HF blog MLX section **[PAGE]**: oMLX has "custom Metal kernels for QSA and the gated residual", MTP, PLE offload to SSD; quants `mlx-community/Qwen4-35B-A3B-oQ4e`; mlx-lm text support "on its way to the official repository".
- Unsloth PR https://github.com/unslothai/unsloth/pull/21281 (merged 2026-12-04) patches `qwen4_moe` onto the existing mlx-lm `qwen4_exp` model; upstream https://github.com/ml-explore/mlx-lm/pull/2128 ("qwen4_exp: accept the indexed_attention layer type") **[PAGE]**. Parity: max |logit diff| 3e-6 with fp32-folded norms.
- Unsloth guide speed for MLX 4-bit on M5 Max: 75 tok/s decode at 512-token prompt, 69 at 4,096 **[PAGE]**.

---

## A3. Architecture components — precise descriptions

All formulas below are from `modeling_qwen4_moe.py` **[RAW]** unless marked; GGUF tensor names are from the local header dump (`research/gguf-header-shard1.txt`) and `qwen4exp.cpp` **[RAW]**.

### A3.0 Whole-model data flow
```
x0 = token_embd[token]                       # 2048
H  = repeat(x0, 4)                           # 4 residual streams, 8192 values ("hyper-connection" state)
for layer l in 0..39:
    if l == 1 (HF ple_layer_ids=[2], GGUF ple.layers=[1]):  H += PLE(H, token history)
    (m, H, w) = GatedResidual_attn(H)        # m: 2048 mixed input, w: 4 injection weights
    y = GDN(m)  if l % 4 != 3  else QSA(m)
    H[c] += w[c] * y        for c in 0..3
    (m, H, w) = GatedResidual_mlp(H)
    y = MoE(m)
    H[c] += w[c] * y
h_out = GatedResidual_head(H)   (mix only, no injection)   # GGUF output_hc_{norm,down,up}
logits = output.weight @ h_out                              # 248320; untied from token_embd
```
There is **no separate final RMSNorm**: the head mixer's group RMSNorm plays that role (confirmed in `qwen4exp.cpp` summary: "There is no separate output norm").

### A3.1 Gated DeltaNet recurrent layers (30 of 40 layers)
- Paper: Yang, Kautz, Hatamizadeh, "Gated Delta Networks: Improving Mamba2 with Delta Rule", arXiv:2412.06464, ICLR 2025 — https://arxiv.org/abs/2412.06464 **[PAGE]**. Gating gives fast memory erasure; the delta rule gives targeted overwrites.
- Plain language: instead of keeping every past token (a KV cache), each layer keeps a fixed-size associative memory matrix per head. Each new token (a) decays the memory, (b) reads what the memory currently predicts for its key, (c) writes back only the error. Cost per token is constant regardless of context length.
- Shapes for this model: key heads 16 × 128 (key_dim 2048), value heads 32 × 128 (value_dim 4096); each key head serves 2 consecutive value heads (`repeat_interleave`). State per layer = 32 heads × 128 × 128 FP32 = 524,288 floats = **2 MiB**; 30 layers = 60 MiB (derived). Plus a conv state of 3 previous inputs × 8192 channels.
- Per-token computation (decode path, `torch_recurrent_gated_delta_rule`):
  1. `qkv = in_proj_qkv(m)` (2048 → 8192 = 2048 q + 2048 k + 4096 v); `z = in_proj_z(m)` (→ 4096); `b = in_proj_b(m)` (→ 32); `a = in_proj_a(m)` (→ 32).
     GGUF fuses these: `attn_qkv_gate.weight [2048, 12288]` = [qkv | z]; `ssm_beta_alpha.weight [2048, 64]` = [b | a].
  2. Causal depthwise conv over time, kernel 4, on the 8192 qkv channels, then SiLU (`ssm_conv1d.weight [4, 8192]`).
  3. `beta = sigmoid(b)`; `g = -exp(A_log) * softplus(a + dt_bias)` (per value head; `ssm_a`, `ssm_dt.bias`, both [32]); decay = `exp(g)`.
  4. L2-normalize q and k per head (eps 1e-6); `q /= sqrt(128)`.
  5. `S = S * exp(g)`; `kv_mem = Sᵀk` (sum over key dim); `delta = (v - kv_mem) * beta`; `S += k ⊗ delta`; `o = Sᵀq`.
  6. Output: `y = out_proj( RMSNorm(o) * sigmoid(z) )` per value head of 128 (`ssm_norm.weight [128]`, `ssm_out.weight [4096, 2048]`). Qwen4 uses a **sigmoid** output gate (`output_gate_type: "sigmoid"`), where Qwen3.5's GDN used SiLU.
- Everything in the recurrence is done in FP32 (`mamba_ssm_dtype: float32`).
- Verification need: the reference keeps intermediate states so speculative tokens can be rolled back (`get_recurrent_states_to_keep`). An MTP-verifying engine must snapshot or keep per-position states for the verify window.

### A3.2 Qwen Sparse Attention (QSA) with the indexer (10 of 40 layers + the MTP block)
- Lineage: DeepSeek-V3.2's "DeepSeek Sparse Attention" lightning indexer (cited as ref. 21 in the Strata paper; llama.cpp shares `build_attn_mask_top_k` "between DSA and QSA"). Qwen's variant scores 4-token blocks instead of single tokens.
- Plain language: a cheap side network decides, for each new token, which ≤ 2048 past tokens are worth attending to. Normal attention then runs only over those. Cost per token is bounded no matter how long the context is; the full K/V of every token is still stored, because any block may be selected later.
- Main attention: `q_proj` 2048 → 16 heads × 256 × 2 (GGUF `attn_q.weight [2048, 8192]`): half is the query, half is a per-element **output gate**; `k_proj`, `v_proj` 2048 → 2 × 256 (`attn_k`, `attn_v` `[2048, 512]`); RMSNorm on q and k per head (`attn_q_norm`, `attn_k_norm` [256]); M-RoPE on q, k; GQA with 8 query heads per KV head; scaling 256^-0.5; `out = o_proj( attn_out * sigmoid(gate) )` (`attn_output.weight [4096, 2048]`).
- Indexer (`Qwen4MoeTextQSAIndexer`): one projection 2048 → (4 + 1) × 128 (GGUF splits it: `indexer.q_proj.weight [2048, 512]`, `indexer.k_proj.weight [2048, 128]`).
  1. Query: RMSNorm per head (`indexer.q_norm`), then RoPE at the current position.
  2. Keys: raw 128-d key per token. Tokens are grouped in fours; block key = **mean of the 4 raw keys (in FP32) → RMSNorm (`indexer.k_norm`) → RoPE at the position of the block's first token**.
  3. Score of block b: `score_b = Σ_{h=0..3} relu(q_h · k_b) / sqrt(128)`.
  4. Only complete blocks are candidates. Select top `budget / 4 = 512` blocks, expand each to its 4 tokens (2048 positions).
  5. Always add the unfinished tail block (0–3 most recent tokens) outside the budget → at most **2051** attended positions.
- Softmax and value aggregation use the original uncompressed K/V; compressed keys serve only as the index (SGLang blog **[PAGE]**).
- Per-token cache growth (derived from shapes): 10 layers × (512 K + 512 V) values + 10 × 32 indexer values (one 128-d key per 4 tokens) + raw tail keys. The MTP block has its own attention + indexer cache.
- llama.cpp implements selection as a `-inf` mask over the whole KV cache and runs dense masked attention (`build_attn_qsa`), i.e. it does **not** gather the 2051 rows — an obvious cost at long context that a custom engine should avoid. SGLang gathers ("a paged scorer compacts the selected K/V").
- Below 2048 tokens of context QSA equals dense attention (llama.cpp #27742: "bit-identical to dense on BF16 and F32").

### A3.3 Hyper-connections / "Gated Residual" (count 4, low rank 256)
- Paper lineage: Zhu et al., "Hyper-Connections", arXiv:2409.19606 (submitted 2024-09-29) — https://arxiv.org/abs/2409.19606 **[PAGE]**: replace the single residual stream with several streams whose connection strengths are learned. Qwen's tech report calls its variant "Gated Residual" (four branches read through an elementwise gate) and does not use the word hyper-connections; the config and GGUF keys do (`hc_count`, `hyper_connection.*`). DeepSeek-V4 has a related but differently parameterised version (llama.cpp keeps "`hc_*_norm/down/up/inject` separate from DeepSeek-V4's `hc_*_fn/base/scale`").
- Plain language: the model carries 4 parallel copies of the hidden state. Before each sublayer it computes, from the state itself, a per-element gate that blends the 4 copies into one 2048-vector input ("Mix"). After the sublayer it adds the output back into each copy with its own learned scalar weight ("Combine").
- Exact math (`Qwen4MoeTextGatedResidual`), with H the 8192-vector:
  - `Hn = RMSNorm_group(H)` — RMS computed per 2048-group, weight per element (`hc_attn_norm.weight [8192]`).
  - `lo = SiLU( W_down · Hn / 4 )` — 8192 → 256.
  - `gate = sigmoid( W_up · lo )` — 256 → 8192 (`hc_attn_up.weight [256, 8192]`).
  - `m = mean over the 4 streams of ( gate_c ⊙ Hn_c )` — the 2048 input to the sublayer. **The sublayer input is built from the normalized streams.**
  - `w = 2 · sigmoid( W_inject · Hn / 4 )` — 8192 → 4 scalars. "2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add."
  - After the sublayer: `H_c ← H_c + w_c · y` (un-normalized H is updated).
  - GGUF fuses `W_down` and `W_inject` into `hc_attn_down_inject.weight [8192, 260]` (256 + 4 output rows; one matmul). Same again for `hc_ffn_*`. The head mixer (`output_hc_*`, and `nextn.hc_head_*` for MTP) has no inject part.
- Cost note (derived): per layer two mixers × (8192×260 + 256×8192) ≈ 8.45 M weights, all dense, read for every token → ~338 M weights over 40 layers. This is a large fixed share of per-token bytes; Strata's census for Flash-Next lists "Gated residual (hyper-connections) 1.3 GB" read per token.
- SGLang's fast kernels: Mix uses a split-K GEMM with SiLU/Sigmoid/gating/reduction fused in the epilogue (12.36 → 6.03 µs at M=4 on B300); Combine splits each row along the hidden dimension across two kernels with bitwise-identical FP32 accumulation order (4.17 → 2.13 µs) **[PAGE]**.

### A3.4 Hashed n-gram per-layer embedding ("engram" / PLE)
- Lineage: DeepSeek "Engram" — Cheng et al., "Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models", arXiv:2601.07372 (2026-01-12) — https://arxiv.org/abs/2601.07372 **[PAGE]**: modernized N-gram embedding with O(1) lookup, "deterministic addressing allows prefetching from host memory with negligible overhead". "PLE" is the transformers/llama.cpp name (also used for Gemma's per-layer embeddings); Unsloth calls the file "engram".
- Table: `per_layer_token_embd.weight [128, 160003584]` = 20,480,458,752 values (20.5 B). 16 hash heads × ~10 M rows each, row width 128. Row count per head = the first 16 primes ≥ 10,000,000: head_vocab_sizes `[10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]`, offsets cumulative, total padded up to a multiple of 512.
- Hash (exact, `Qwen4MoeTextNGramEmbedding.forward`), with `t0` = current token, `t1` = previous, `t2` = the one before, all int64 with wrap-around:
  - `mix2 = (t0·M0) XOR (t1·M1)`; `mix3 = mix2 XOR (t2·M2)`
  - heads 0–7 (bigram): `row = (mix2 mod P_h) + offset_h`; heads 8–15 (trigram): `row = (mix3 mod P_h) + offset_h`
  - `torch.remainder` semantics (non-negative result for a positive modulus) on **signed** int64 products.
  - Multipliers for this model (GGUF `ple.layer_multipliers`): `[23703573157769, 20109073645365, 8052911324071]`. They derive from splitmix64 with seed 1234; odd, < 2^63 / vocab.
  - History is cut at segment boundaries: positions before the start, or before/at the previous EOS (`<|endoftext|>` 248044, GGUF `ple.eos_token_id`), are replaced by the EOS id. For image positions llama.cpp uses `ple.image_token_id` 248056.
- Layer math (`Qwen4MoeTextPLELayer`), `e` = the 16 rows concatenated (2048 values):
  - `key_c = RMSNorm_group( key_proj · e )` for each of the 4 streams (`ple_key.weight [2048, 8192]`, `ple_norm_key`)
  - `value = value_proj · e` (`ple_value.weight [2048, 2048]`)
  - `query_c = RMSNorm_group(H)_c` (`ple_norm_query`)
  - `g_c = (key_c · query_c) / sqrt(2048)`; `g_c ← sign(g_c) · sqrt(max(|g_c|, 1e-6))`
  - `gv_c = sigmoid(g_c) · value` (one scalar gate per stream)
  - `out = gv + SiLU( causal_depthwise_conv( RMSNorm_group(gv) ) )` with kernel 4 and **dilation 3** (`conv_dilation = ngram_size`), so the conv state holds the last (4−1)×3 = 9 positions (`ple_conv1d.weight [4, 8192]`, `ple_norm_conv`).
  - `H ← H + out`, applied at the start of the second decoder layer, before its attention mixer.
- Per token only 16 rows × 128 values are read (≤ 4 KB at BF16). Every engine keeps the table off the GPU: vLLM "pinned host memory", rows "gathered on a side stream while the layer before the N-gram layer runs"; SGLang pinned host + UVA gather kernel, −0.07 % throughput; Strata SSD + OS page cache, read "one step ahead"; ds4 reads rows straight from the GGUF on disk.
- State an engine must carry: the last 2 token ids and the 9-position conv history (llama.cpp needed a fix so "the PLE conv state" carries across batches).
- The MTP draft block does **not** use PLE (SGLang: "Only the one-layer MTP draft model disables it").

### A3.5 MoE: 256 experts, top-8, plus a shared expert
- Router (`Qwen4MoeTextTopKRouter`): `logits = W_r · m` (GGUF `ffn_gate_inp.weight [2048, 256]`, kept F32 in the Unsloth files) → **softmax over all 256 in FP32** → top-8 → renormalize the 8 probabilities to sum 1 (`norm_topk_prob = True`).
- Expert: SwiGLU, `down( SiLU(gate·m) ⊙ (up·m) )`, 2048 → 512 → 2048. GGUF stacks: `ffn_gate_exps`, `ffn_up_exps` `[2048, 512, 256]`, `ffn_down_exps [512, 2048, 256]`.
- Shared expert: same shape (512), always on, scaled by `sigmoid(w_s · m)` — a single scalar gate (`ffn_gate_inp_shexp.weight [2048]`).
- `y = Σ_{i∈top8} p_i · expert_i(m) + sigmoid(w_s·m) · shared(m)`.
- Derived size: one expert = 3 × 1,048,576 = 3.15 M weights; 9 active per layer → 28.3 M per layer → **~1.13 B expert weights touched per token** (≈ 0.6 GB at ~4.25 bpw). Routed experts total 40 × 256 × 3.15 M = 32.2 B.
- Tie-breaking/precision matters: Strata's router kernel uses "an FP64 ordered sum and rank-ordered normalization" to stay bit-exact with its portable path.

### A3.6 MTP (`nextn`) head and draft verification
- Lineage: Gloeckle et al., "Better & Faster Large Language Models via Multi-token Prediction" (ICML 2024); verification is standard speculative decoding (Leviathan et al., ICML 2023). Both cited by the Strata paper.
- Structure (llama.cpp `graph_mtp` **[RAW]**): one extra decoder block stored as `blk.40.*` with full (QSA) attention + MoE + its own hyper-connection mixers, plus `nextn.eh_proj [4096, 2048]`, `nextn.enorm [2048]`, `nextn.hnorm [8192]`, `nextn.hc_head_{norm,down,up}`. It shares `token_embd` and `output.weight` with the main model (`mtp_use_dedicated_embeddings: false`).
- One draft step:
  1. Inputs: the embedding `e` of the most recently chosen token, and `h` = the 8192-wide 4-stream residual from the previous step (first step: the main model's final residual **before** the head mixer, llama.cpp `t_h_nextn`).
  2. `H_c = eh_proj · concat( RMSNorm(e), RMSNorm(h_c) )` for each stream c (4096 → 2048). Equivalent split form noted by Strata: `fc_embedding·enorm(e) + fc_hidden·hnorm(h)`.
  3. One block: attn mixer → QSA attention → combine → ffn mixer → MoE → combine.
  4. The resulting H is the `h` for the next draft step ("trained with multi-steps", so it is applied recurrently); logits = `output.weight · head_mix(H)` with the draft-specific head mixer.
- Verification: the main model then runs once over [last accepted token, draft 1, …, draft n]. With greedy decoding a draft is kept while it equals the main model's argmax; the first mismatch is replaced by the main model's own token, so each pass yields accepted + 1 tokens and output is identical to non-speculative greedy. With sampling, either rejection sampling (exact) or draft-must-equal-sampled-token (acceptance drops: Strata measured 0.566 at temperature 0.7 vs 0.99 greedy on a counting prompt).
- State handling: recurrent GDN states and the PLE/conv histories must be rolled back to the last accepted position after a rejection; QSA KV entries of rejected drafts must be discarded.
- Measured acceptance for this model:
  - Unsloth guide **[PAGE]**: ~0.89 at n-max 1, 0.68 at 2, 0.48–0.51 at 3; "Depths 3 and 4 were slower than depth 2"; depth 2 is their default.
  - vLLM **[PAGE]**: MTP-3, "2.25 tokens are accepted per step on average" at 1 request on one B300; a decode step ≈ 4 ms (main model verifies 4 positions, MTP layer drafts 3).
  - Strata PR #7790 **[RAW]**: `--spec 2` acceptance 0.775, 1.78 tokens/round; by content at spec 2/4/6: counting 0.993/0.694/0.436, factual 0.804/0.379/0.220, creative 0.549/0.296/0.165.
  - SGLang cookbook **[PAGE]**: accept length 3.30–3.49 (their metric includes the bonus token, 4 draft tokens).
- SGLang "IndexShare MTP": run the indexer once per iteration and reuse the selection for all draft steps ("Indexer invocations per iteration drop from N to 1 … accept length is unchanged"). Strata limits the MTP layer's attention to the last 32,768 positions and uses a reduced draft vocabulary (40,525 likely tokens for Flash-Next).

### A3.7 M-RoPE
- Lineage: multimodal RoPE from Qwen2-VL; the interleaved layout from Qwen3-VL (llama.cpp `LLAMA_ROPE_TYPE_IMROPE`). Papers not re-fetched in this session.
- Config: `rope_theta 1e7`, `partial_rotary_factor 0.25` → only the first 64 of each head's 256 dims are rotated (32 frequency pairs); `mrope_section [11, 11, 10]` assigns the 32 pairs to (temporal, height, width) with `mrope_interleaved: true` (the three axes' frequencies are interleaved rather than laid out in three contiguous bands). GGUF: `rope.dimension_count 64`, `rope.dimension_sections [11, 11, 10, 0]`, `rope.freq_base 1e7`.
- For text-only input all three position ids are equal to the token index, so M-RoPE reduces to ordinary 1-D RoPE over 64 dims with the standard frequency schedule. A text-only engine needs only that case; images need the 3-D ids from `get_rope_index`.
- The indexer reuses the same cos/sin tables truncated to its 128-d heads (query at its own position; block key at the block's first position).

---

## A4. Unsloth GGUF repo and guide

### A4.1 Repo `unsloth/Qwen4-35B-A3B-GGUF` **[RAW: tree API, README, engram/README.md]**
- URL: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF — 86 files, ~992 GB. "Unsloth Dynamic v3.1 GGUFs". Strata pinned revision `742bc191ff171a5678cc369d5d82436612426e23`.
- Every quant is two files: shard 1 = whole model incl. in-file MTP block; shard 2 = **only** `per_layer_token_embd.weight`.

| Quant | shard 1 (bytes) | table in shard 2 |
|---|---|---|
| UD-IQ1_S | 9,752,076,384 | IQ4_NL 11,520,258,240 |
| UD-IQ1_M | 10,825,818,208 | IQ4_NL |
| UD-IQ2_XXS | 11,876,524,128 | IQ4_NL |
| UD-IQ2_XS | 12,954,108,000 | IQ4_NL |
| UD-IQ2_S | 14,020,075,616 | IQ4_NL |
| UD-IQ2_M | 15,092,736,096 | IQ4_NL |
| UD-Q2_K_XL | 16,161,538,144 | IQ4_NL |
| UD-IQ3_XXS | 17,214,963,808 | IQ4_NL |
| UD-IQ3_S | 18,288,935,008 | IQ4_NL |
| UD-Q3_K_XL | 19,360,743,520 | IQ4_NL |
| **UD-IQ4_XS** | **20,516,282,464** | IQ4_NL |
| UD-IQ4_NL | 21,581,766,752 | IQ4_NL |
| UD-Q4_K_S | 22,655,508,576 | IQ4_NL |
| UD-Q4_K_M | 23,664,328,800 | IQ4_NL |
| UD-Q4_K_XL | 24,719,106,144 | IQ4_NL |
| UD-Q5_K_S / _M / _XL | 25.90 / 27.02 / 27.84 GB | Q5_1 15,360,344,256 |
| UD-Q6_K / _XL | 29.19 / 30.45 GB | Q8_0 21,760,487,616 |
| UD-Q8_K_XL | 40,530,169,952 | Q8_0 |
| Q8_0 | 38,232,743,776 | Q8_0 |
| BF16 | 3 shards 36.1 + 35.7 + 41.0 GB | BF16 (third shard 40,960,917,696) |

- Other files: `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (2,006,805,984 B, standalone drafter), `mmproj-BF16.gguf` 902,822,144 B, `mmproj-F16.gguf` 899,283,200 B, `mmproj-F32.gguf` 1,786,304,768 B, `imatrix_unsloth.gguf_file` 389 MB.
- Engram variants (`engram/`, quoted table): BF16 40.96 GB (RMSE 0); Q8_0 21.76 GB (relative RMSE 0.0053); Q5_1 15.36 GB (0.0377); IQ4_NL 11.52 GB (0.0758). "The table rows are 128 values wide, and K-quants (Q5_K, Q6_K) need rows that are a multiple of 256, so this table cannot be stored as Q5_K or Q6_K." Files end in `.gguf_file`; swap with llama.cpp `--ple <file>` or by stamping `split.no/split.count` with `engram/set_split.py`.
- Guide's KLD check of table precision on UD-Q4_K_XL **[PAGE]**: BF16 0.0352, Q8_0 0.0352, Q5_1 0.0358, IQ4_NL 0.0375 mean KLD — "a Q8_0 table reduced mean KLD by about 6%"; BF16 gives nothing over Q8_0. Since the table lives in system RAM, **using the Q8_0 table costs no VRAM** (needs ~21.8 GB RAM or SSD page cache).

### A4.2 Per-tensor quant types in UD-IQ4_XS
Source: the local header dump `research/gguf-header-shard1.txt` (911 tensors; type counts F32 335, Q8_0 302, Q6_K 81, IQ4_XS 80, Q5_K 48, Q4_K 40, BF16 24, F16 1). Unsloth does not publish a per-tensor table; the mapping below is from the dump's one-example-per-pattern list, and the block-40 assignment is **inferred** so that the counts add up exactly (it also matches the guide's "UD-IQ4 and UD-Q4: MTP head precision Q5_K, 0.59 GB").

| Tensors | Type | Count check |
|---|---|---|
| `blk.0–39.ffn_gate_exps`, `ffn_up_exps` (routed experts, in-projections) | **IQ4_XS** | 40 × 2 = 80 |
| `blk.0–39.ffn_down_exps` (routed experts, out-projection) | **Q4_K** | 40 |
| `blk.*.attn_qkv_gate` (GDN fused q/k/v/z, 30 layers), `token_embd`, `blk.40.nextn.{eh_proj, hc_head_down, hc_head_up}`, and the whole MTP block 40 (3 expert stacks, 3 shared-expert, 4 attention, 2 hc_up, 2 hc_down_inject) | **Q5_K** | 30 + 1 + 3 + 14 = 48 |
| `blk.0–39.hc_attn_up`, `hc_ffn_up`, `output.weight` (LM head) | **Q6_K** | 80 + 1 = 81 |
| `blk.0–39.hc_*_down_inject` (80), `ssm_beta_alpha` (30), `ssm_out` (30), shared expert gate/up/down (120), QSA `attn_q/k/v/output` (40), `output_hc_down`, `output_hc_up` | **Q8_0** | 302 |
| `indexer.q_proj`, `indexer.k_proj` (11 each), `ple_key`, `ple_value` | **BF16** | 24 |
| `ple_conv1d` | F16 | 1 |
| router `ffn_gate_inp` + `ffn_gate_inp_shexp` (41 each), all norms, `ssm_a`, `ssm_dt.bias`, `ssm_conv1d` | F32 | 335 |
| shard 2: `per_layer_token_embd.weight [128, 160003584]` | IQ4_NL | 1 |

Engine consequences: decode needs GEMV kernels for exactly **IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0** plus BF16/F16/F32 dense, and an IQ4_NL (or Q8_0) row decoder on the CPU side for the table. The routed-expert in-projections are the only IQ-codebook tensors. Other UD quants were not dumped (**not verified** per-tensor).

### A4.3 Unsloth guide https://unsloth.ai/docs/models/qwen4 **[PAGE]**
- "Start with UD-IQ4_XS on a 24 GB Mac … or 24 GB GPU (e.g., RTX 4090, RX 7900 XTX)."
- llama.cpp flags: `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`; MTP `--spec-type draft-mtp --spec-draft-n-max 2`; `--moe-cache-mib` for partial-VRAM setups (24 GB: 131–138 tok/s with the cache vs 69–72 without, for a quant that does not fit).
- MTP head precision per quant: IQ1_S…Q3_K_XL Q4_K (0.49 GB); IQ4/Q4 Q5_K (0.59 GB); Q5 Q6_K (0.71 GB); Q6 Q8_0 (0.92 GB); Q8_K_XL BF16 (1.72 GB).
- Quality (mean KLD over 11 sets / top-1 agreement): UD-IQ4_XS 0.0532 / 91.83 %; UD-Q4_K_XL 0.0375 / 93.20 %; UD-Q3_K_XL 0.0569; UD-Q8_K_XL 0.0171. Accuracy suite: UD-IQ4_XS 95.2 %, BF16 95.3 %.
- llama-bench on one B200 (`-fa on`, engram on CPU): UD-IQ4_XS pp4096 6,148 / tg128 172.3 tok/s; UD-Q4_K_XL 7,533 / 167.3.
- MTP speed, UD-Q4_K_XL greedy, llama.cpp: RTX 5090 174.9 no-draft → 224.0 (n-max 1, code); M5 Max 91.2 → 118.5; A100 216–219 tok/s at depth 2.

---

# Part B — How the fastest engines get their speed

## B5. vLLM: monokernels, AITER/FlyDSL, NVFP4 KV, MTP-3

### What a "monokernel" is
- Source: https://vllm.ai/blog/2026-11-18-flydsl-monokernels (2026-11-18) **[PAGE]**; RFC https://github.com/vllm-project/vllm/issues/60904; shared abstractions https://github.com/vllm-project/vllm/pull/61311; example kernel source https://github.com/vllm-project/vllm/blob/7691ff6e5b70930b80d09ec14fed84d1a2ea612f/vllm/models/deepseek_v41/amd/mono/attention/front.py; docs https://docs.vllm.ai/en/latest/api/vllm/models/deepseek_v4/amd/mono_decode/ **[SEARCH]**.
- Definition: several dependent operator stages combined into **one persistent GPU kernel launch** — a fixed grid of thread blocks that works through stage after stage, handing results over with "tagged mailboxes"/readiness flags the consumers poll. "Mono" = one launch boundary, not the whole model; a layer may be 2 launches (K1 = hyper-connection mix + attention front; K2 = attention back + MoE router + top-k + shared expert + routed experts). Inspired by TileRT (https://github.com/tile-ai/TileRT).
- Why: at low concurrency each short kernel pays GPU-side dispatch/startup/completion cost and dependent kernels cannot overlap. "HIP graphs reduce CPU launch overhead but don't eliminate these GPU-side costs."
- Numbers: a standard decoder layer on MI300X/MI325X went from **32 kernels in 320 µs to 2 kernels in 115 µs** (#60731); GLM-5.2 decode step ~2,459 kernels → ~210; a 3-layer draft model 640 → 227 µs per step. Concurrency-1 speedups 1.20×–2.26× across six merged PRs; gains shrink toward parity at concurrency 8–16.
- Techniques inside: block reuse across stages, weight prefetch for the next stage during the current one, in-kernel reductions in FP32 rank order, step-width-specialized variants (rows = tokens incl. speculative), replayed under HIP graphs. Limit: 16–48 rows per step depending on LDS.
- **FlyDSL** (https://github.com/ROCm/FlyDSL): AMD's Python DSL + MLIR compiler for ROCm kernels (`@flyc.kernel`, `@flyc.jit`); it compiles stages as written, no automatic fusion. **AITER** (https://github.com/ROCm/aiter): AMD's operator library (attention, fused-MoE, MXFP4 expert layout) enabled with `VLLM_ROCM_USE_AITER=1`.
- For Qwen4 **[PAGE: vLLM blog + recipe]**: AMD support is **MI350X / MI355X only** (CDNA4 with FP4/FP8 matrix instructions); "QSA and prefill run on AITER and FlyDSL kernels"; `--monokernel` "runs decode steps of up to 16 rows (4 requests with MTP) as persistent kernel launches", "−22 % per decode step at concurrency 1"; BF16 checkpoint served with `--quantization mxfp4` (routed experts → MXFP4 at load).
- Relevance for a 7900 XTX: none of this code runs on RDNA3 (no FlyDSL target, no FP4 MFMA, consumer LDS/ACE limits differ). The transferable parts are the *layer split* (2 launches per layer with mix/attention-front and attention-back/MoE), the mailbox hand-off pattern, and the evidence that launch count, not bandwidth, limits batch-1 decode. See B8/B10 for RDNA3-specific counter-evidence on how far persistent kernels go.

### NVFP4 KV cache
- vLLM blog **[PAGE]**: only the 10 QSA layers have a KV cache; NVFP4 KV "3.6x smaller than BF16"; ~8 GiB for 1M tokens; supported on SM89/SM90/SM10x/SM12x; kernels from FlashInfer (https://github.com/flashinfer-ai/flashinfer). Indexer cache stored FP8 (`--attention-config.indexer_kv_dtype fp8`).
- NVFP4 format itself (4-bit E2M1 values with per-16-element FP8 scales) was not re-verified here. There is no NVFP4 hardware path on RDNA3; an equivalent software block-scaled 4-bit KV is possible (Strata's `q4_0` KV with a Hadamard rotation: half the memory of int8, "perplexity +8 to 12 %"; `k8v4`: keys 8-bit, values rotated 4-bit, 23 % less than int8).

### MTP-3 with 2.25 accepted tokens/step
- vLLM blog **[PAGE]**: one B300, FP8 checkpoint, SPEED-Bench, temp 1.0 / top-p 0.95 / top-k 20, MTP-3: **514 tok/s per request at concurrency 1 (P50 TPOT 1.91 ms, TTFT 46 ms)**; 336 tok/s per request at concurrency 4. Step ≈ 4 ms.
- How they cut the step:
  - indexer metadata updated in place on the GPU between draft steps (https://github.com/vllm-project/vllm/pull/58449) so "draft steps 2 and 3 replay as one CUDA graph";
  - sampling masks: top-k/top-p kernel used to launch one program per token and used at most 4 of 148 SMs for a 4-position verify; now each token's vocabulary is split across programs (https://github.com/vllm-project/vllm/pull/66792);
  - programmatic dependent launch on the gated-residual chain and the GDN chain so dependent kernels overlap.
- Relevance: (1) sampling over 248,320 logits for 3–4 positions is a real cost at this speed — parallelize top-k across the vocabulary; (2) keep all per-step metadata on the GPU so the whole verify+draft cycle is replayable without host round-trips.

## B6. Strata (github.com/Niko1221/Strata)

- Repo: https://github.com/Niko1221/Strata — MIT, 50.7k stars, 10,125 commits, version 0.2.25 **[PAGE]**. One engine compiled for CUDA and HIP (plus SYCL and Metal ports). Docs: `docs/HOW_IT_WORKS.md`, `docs/DETAILS.md`, `docs/AMD_HIP.md`, `docs/paper/Strata-Paper.pdf`.
- Paper: "Running a 125-Billion-Parameter Model on a Normal PC", September 2026, 8 pages — https://github.com/Niko1221/Strata/blob/main/docs/paper/Strata-Paper.pdf **[RAW text]**. Written for Qwen3.8-Flash-Next on an RTX 5070 12 GB + Ryzen 5 7600 + 64 GB DDR5. Core ideas:
  1. **Three memory tiers** — VRAM: dense weights, routers, shared experts, head, MTP layer, KV + state, and an expert cache in whatever is left; RAM: all experts in one pinned arena; SSD: n-gram table, 16 row reads per token "issued a step ahead".
  2. **One captured CUDA graph per verify-window size** for the whole layer stack, "so the host never waits on a synchronizing driver call"; GPU→CPU hand-off via a pinned-memory "doorbell" the CPU spins on.
  3. **MTP verify windows**: last accepted token + up to 3 drafts through all layers at once; a draft enters only while the MTP layer is ≥ 50 % confident; output identical to greedy ("test with forced wrong drafts and rollbacks"). Worth 1.6–1.8× when experts are partly on CPU, "less than the 2.5–3× engines report when the whole model is in VRAM".
  4. Dense-weight reads dominate the GPU side: "about 14 ms per window, mostly reading 3.5 GB of dense weights … set by memory bandwidth"; that cost "barely grows when four tokens are processed together" — the whole reason speculation pays.
  5. Finding 8: size cache slots in bytes per layer, not by the largest expert (+13 %). Finding 11: prefill "is bound by per-expert kernel launches and half-precision dequantization", not FLOPs.
  6. Reduced draft head over 40,525 likely tokens; MTP attention limited to the last 32,768 positions; 8-bit KV past 8K.
  - Related single-model engines it credits: Splash (github.com/incoai/splash), ninfer (github.com/Neroued/ninfer; docs `engine-architecture.md`, `replayssm-gdn.md`), HyperQwen (github.com/syv-ai/HyperQwen; `docs/optimizations.md`). Those three were **not opened** in this session.
- HOW_IT_WORKS **[PAGE]**: plain-language version of the above; points to DETAILS.md for flags. DETAILS.md **[PAGE, first 100k chars]**: KV formats (`int8` default; `q4_0`; `k8v4`), KV streaming (context in RAM at ~13.7 KB/token for Flash-Next, only `--kv-resident 32768` positions in VRAM), determinism switches, `STRATA_DECODE_TIMING=1`, `STRATA_VERIFY_PROFILE=1`.

### Draft PR #7790 — Qwen4-35B-A3B
- URL: https://github.com/Niko1221/Strata/pull/7790 — "[Engine] support Qwen4-35B-A3B: new shape, fused tensors, in-file MTP, qwen4 tokenizer", author cdhcrs, created 2026-12-04T06:52Z, **open**, marked ready for review the same day though the body still says DRAFT **[RAW JSON]**.
- Finding: "the trunk geometry is Qwen3.6-35B-A3B's (40 layers, n_embd 2048, 256 experts top-8, FF 512) but the mechanisms are Flash-Next's (hc, QSA indexer, PLE)". Three new things: fused tensors, in-file MTP (`blk.40`, new `hc_head_*` draft-head mixer), pre-tokenizer `qwen4`. "The merged weights are [A|B] along a block-aligned axis, so splitting is exact row/col ranges — no CUDA kernel changes."
- Numbers (RTX 4090 24 GB, i9-14900K, UD-Q4_K_XL, greedy, 400-token):
  - no MTP **~103 tok/s**; MTP `--spec 4` ~168; **`--spec 2` 224 tok/s** (acceptance 0.775, 1.78 tokens/round, TTFT 126 ms).
  - By content at spec 2 (256 tokens, two runs): counting 251/257, code 236/242, factual 218/237, creative 201/206, Chinese prose 193/220 tok/s.
  - By real context length (`--kv int8 --kv-resident 4096`, KV streaming): 3,963 → 199 tok/s; 31,263 → 196; 126,163 → 172; 252,263 → 173; 504,463 → 150; 1,008,863 → 129 tok/s. "~5.9k tok/s end-to-end prefill at 1M".
  - Temperature 0.7: spec-2 acceptance 0.566 on counting (201 tok/s): "sampling defeats draft matching".
  - Community: Arc Pro B70 32 GB (SYCL) 77.7 tok/s decode without drafting; M1 Max 7.3–9.8 tok/s.
- **HIP status (quoted):** "HIP build (ROCm 7.1.0 userspace, gfx1100, clang++ 20): both `-DSTRATA_GEOMETRY_FILE=q4_35b_geo.hpp` and the default flash_next geometry build clean … Default-geometry `ctest`: 266/361 pass; all 95 failures are 'no ROCm-capable device' (no AMD GPU on this machine)". Under "Not run": "**AMD (HIP) GPU runtime** — no AMD GPU on this machine; HIP build + CPU suite only". `strata-inkling` not built on ROCm 7.1 (needs 7.10+).
- Limits listed: drafter routed experts are Q2_0; fused `attn_qkv_gate` packed-Q8_0 decode copy skipped; `STRATA_HC_Q8` not enabled for fused hc names (BF16 pack path); 1M context needs KV-streaming planning.

### Issues and related PRs
- #7808 (https://github.com/Niko1221/Strata/issues/7808, 2026-12-04, open, scope issue by cdhcrs) **[PAGE]**. Community report, RTX 5070 Ti 16 GB, Q4_K_M: prefill 5,866 tok/s on 16K, decode 157–168 tok/s with in-file MTP; `--spec 2` vs `--spec 4` neutral. Author's own: ~257 tok/s counting, ~206 creative, ~177 at 128k.
- #7773 (https://github.com/Niko1221/Strata/issues/7773, 2026-12-04, open) **[PAGE]**. RTX 5090 32 GB, 131K FP16 KV (self-reported by zacharyblasczyk): UD-Q4_K_XL **226.0 tok/s raw, 298.9 with Q8_0 MTP**; raw prefill 6,805 / 8,091 / 8,361 tok/s at 4K/16K/32K; **UD-IQ4_XS 248.8 raw → 281.8 with MTP**, top-1 agreement with llama.cpp 97.06 %; with the batched router: UD-Q4_K_XL + MTP 350.9 / 346.8 tok/s. Mentions a fork branch named `qwen4-rdna-gr-geom` (no status given — **not verified**). Related PR #7774 (`q4_lite` end-to-end) not opened.
- #7812 (https://github.com/Niko1221/Strata/pull/7812, 2026-12-04, open, Noir-Lime) "[Engine] -88% Qwen4 router latency via batched CUDA 256/8 routing" **[PAGE]**. The fast batched router only fired for 512 experts/top-10; Qwen4 (256/8) fell back to per-token routing with a serial FP64 kernel costing "3.40–3.95 ms (35% of the entire verify step)". After: router 3.40 → 0.44 ms (T=6), verify step 9.71 → 6.80 ms, **MTP-2 decode 302.7 → 385.1 tok/s (+27 %)** on an RTX 5090, 128/128 greedy tokens identical. "HIP, SYCL and Metal are guarded out." Lesson: a tiny op (256-way GEMV + top-8 per token per layer, 40× per pass) can be a third of the step if it is launched per token.
- Other PRs named: #7807 (q4_lite), #7795 (CUDA qsa_pattn G=8) — not opened.

### Strata on AMD (`docs/AMD_HIP.md`) **[PAGE]**
- RX 7900 XT/XTX (gfx1100) is "maintainer-tested" for Flash-Next. Build: `-DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100`; "The engine requires wave32". Ships hipBLASLt tuning tables per exact library version (e.g. 6.5K-token prompt 857 → 1,524 tok/s on a 7900 XTX with the table).
- HIP switches: `STRATA_HIP_WMMA` (QSA attention on matrix cores, not bit-identical), `STRATA_PF_FUSED` (int8 prompt experts), `STRATA_SCORES_THREAD` (exact QSA scorer, +10–13 % at ~131K), `STRATA_HC_Q8` (8-bit hyper-connection weights), `STRATA_HC_PERSIST` (persistent HC kernel, gfx103x), `STRATA_GDN_CHUNKED`.
- No Qwen4-35B-A3B numbers on any Radeon card exist yet.
- Relevance: Strata is the closest thing to a ready competitor on this exact card, but its Qwen4 path has **never been executed on an AMD GPU**, its batched 256/8 router is CUDA-only, and its design centre is "model larger than VRAM" (expert tiering), which is not the 7900 XTX + UD-IQ4_XS case (20.5 GB shard fits).

## B7. Basalt (Strata fork)

- https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt and https://github.com/jesdga95/basalt **[PAGE]**; announcement mirrored at https://prismix.dev/news/bb0f0693cafc (Reddit r/LocalLLaMA, 2026-10-10, u/jesdga95) **[PAGE]**.
- What it is: "Local inference engine optimized for NVIDIA Blackwell" (sm_120, CUDA 13, Linux), MIT, fork of Strata; credits Infernix (kernels "adapted") and ideas from NInfer. **CUDA only — no HIP, no Vulkan.**
- The 2.6× claim: "665 tok/s structured, 354 prose on a 5090 + 5060 Ti (2.6x Strata)", IQ3_XXS, self-reported, "up to", no per-technique breakdown, no independent confirmation. Single 5090: 585 structured / 316 prose.
- What changed, per the author:
  1. "rewrites most of the decode and part of the prefill kernels" for one architecture;
  2. removes every non-Blackwell path;
  3. weights **re-packed, not re-quantized**, into one self-contained `.basalt` file (weights, tokenizer, MTP drafter, vision projector); v2 also stores a precomputed **int8 hyper-connection table** "so the engine no longer rebuilds it at each start";
  4. "fine-tuned MTP for lower quantizations" (a drafter matched to the quantized target);
  5. second GPU as a peer expert tier; `resident-experts`; `kv: "int8"`; later FP8/FP4 attention caches (0.3.1);
  6. NVFP4 expert packs with dense projections in Q6_K or Q8_0 ("DQ8 is 0.0059 lower in KLD and decodes about 7 % slower on prose").
- Useful data point from its quality table (Flash-Next, vs llama.cpp BF16): UD-IQ4_XS KLD 0.0818 / 90.52 % top-1; UD-Q4_K_XL 0.0496 / 92.63 %; and speed: Q8_0 pack is ~3× slower than 4-bit packs (112 vs 300–345 tok/s prose) — bytes per token dominate.
- Changelog (https://github.com/jesdga95/basalt/blob/main/docs/changelog/index.md) gives no kernel-level detail. **Which specific kernel changes produce the 2.6× is not verified**; the source would have to be read.
- Relevance: confirms the recipe — one model, one GPU family, hand-written decode kernels, load-time repacking into kernel-friendly layouts, 8-bit hyper-connection weights, a drafter tuned to the quant.

## B8. hipEngine — the RDNA3 reference (most relevant external work)

- Thread: https://community.frame.work/t/hipengine-fast-native-qwen-3-6-inference-for-rdna3-including-strix-halo/82803 (posts 2026-05-29 … 2026-10-23), author lhl (shisa-ai) **[PAGE]**.
- Repo: https://github.com/shisa-ai/hipEngine — AGPL-3.0-or-later, 16,891 commits, latest v0.8.3 (2026-10-23), `pip install hipengine` **[PAGE]**. "a ROCm-native local inference engine built primarily for AMD Radeon GPUs"; "a small Python host with custom HIP kernels"; no PyTorch; "HIP-first kernels are written from scratch and tuned specifically for RDNA 3 (gfx1100) and Strix Halo RDNA 3.5 (gfx1151) instead of being CUDA ports." ~500K SLOC by the author's count.
- Licence note: AGPL — read for ideas and measurements; do not copy code into a differently licensed engine.
- Models: Qwen3.5/3.6/3.8 dense + MoE, **Qwen3.8 Flash-Next (qwen4exp) from GGUF UD-Q4_K_XL** with QSA and opt-in MTP (32K served context), Gemma 4, others. **Qwen4-35B-A3B is not listed** (last release predates it), but the Flash-Next kernels (`attention/qwen4_exp_qsa.hip`, `fused/qwen4_exp_ple.hip`, `linear_attn/gdn.hip`, `speculative/mtp_nextn.hip`, `quant/qwen4_exp_q5_1.hip`) cover the same mechanisms.
- Benchmarks on gfx1100:
  - README, W7900 48 GB: Qwen3.6-35B-A3B GGUF UD-Q4_K_M **2924.5 prefill / 95.0 decode / 122.7 with MTP** tok/s; ParoQuant W4 2852.3 / 115.6. Flash-Next has no gfx1100 row (Strix Halo: 1036.2 / 23.7 / 28.9).
  - Thread, 2026-05-29 (gfx1100, Qwen3.6-35B-A3B, PARO) decode tok/s, hipEngine / llama.cpp HIP / llama.cpp Vulkan: 62.1 / 50.5 / 57.6 at 512 ctx; 50.6 / 43.4 / 44.6 at 32K; 30.2 / 31.3 / 26.9 at 128K.
  - Roofline doc: llama.cpp Vulkan Q4 122.2 tok/s vs llama.cpp HIP Q8 77.4 on the same model (different quants).
  - RX 7900 XTX specifically: Qwen3.6-35B-A3B UD-Q3_K_M 99–100 tok/s decode, 10.1 ms/token, "summed kernels 8.886 ms/token across 708 launches".
- Design points: kernel registry keyed by `(backend, layer, quant, variant)`; every kernel checked against a CPU reference and "a faster kernel becomes the default only after its output passes those checks"; execution profiles `strict` / `batch_invariant` / `production`; KV as BF16, packed INT8, or DMS ("5.7x KV cache compression with 100% Top-1 and 0.001 KLD", lets Qwen3.8-27B run 262,144 ctx on a 24 GB 7900 XTX).
- Author's warning about llama.cpp MTP: it "is not exactly numerically correct", which explains part of its speed; hipEngine's exact mode was slower (51.81 tok/s) than its `llama-compat` mode (69.50) on Strix Halo.

### `docs/RDNA3-TUNING-GUIDE.md` — gfx1100 facts **[PAGE; W7900 unless noted]**
URL: https://github.com/shisa-ai/hipEngine/blob/main/docs/RDNA3-TUNING-GUIDE.md
- **Dispatch cost:** direct launch 5.61 µs for grids of 1–64 blocks, 7.25 µs at 1024, 9.36 µs at 4096, 12.34 µs at 8192. HIP graph replay ≈ same (1.00–1.15×), versus "about 1–2 µs per node on CUDA graphs". Extra kernel arguments cost nothing. `rocprofv3` kernel traces exclude inter-kernel gaps.
- **Wave size:** use wave32; `-mcumode` does not imply wave64; wave64 is a "rejected shortcut".
- **Occupancy:** ≤ 96 VGPRs → 16 waves/SIMD; 192 → 8; > 256 → 4–5; 1–2 waves is "critically undersubscribed" and can cut effective bandwidth to 30–40 %. Max workgroup 1024 items; LDS 64 KiB per CU. A W7900 reports 48 WGPs via HIP but has 96 CUs.
- **Memory:** 6 MiB L2, 96 MiB Infinity Cache; do not benchmark bandwidth with a reused buffer smaller than the Infinity Cache.
- **Dot-product instructions:** `__builtin_amdgcn_sdot4/udot4` do **not** compile for gfx1100 (need `dot1-insts`); the mixed-sign `__builtin_amdgcn_sudot4` (`dot8-insts`) works and is what llama.cpp HIP uses for Q4/Q8; `v_dot8_i32_iu4` exists for packed int4. "A compiling builtin is not evidence of speed" — inspect the ISA.
- **WMMA:** good for prefill and multi-row verify, "usually wrong at M=1" (15 of 16 rows of the minimum tile wasted). Measured 4096³: BF16 84.8 TFLOP/s, INT8 75.3 TOP/s — INT8 is not a 2× compute path on gfx11; no FP8 hardware.
- **BLAS:** default rocBLAS beat hipBLASLt on BF16 GEMM (84.8 vs 71.2 TFLOP/s at 4096³).
- **Quantized GEMV design:** size workgroups from the smallest K; llama.cpp HIP's Q4_K kernel at ncols 512 uses only 32 of 256 threads. A good Q4 path: 32-thread workgroups, `__launch_bounds__(32, 16)`, packed `uint32_t` nibble loads, four independent FP32 accumulators. Vec8 unrolling of the dot loop was the biggest decode win in the lineage (+42 % at vec4, +8 % more at vec8). DP4A Q4 decode was 1.11–1.44× **slower** than the float "T16" kernels and was rejected. Planar Q6 with DPP/permlane won; the same for Q4/Q5 was mixed.
- **Attention:** making the 256-wide QK dot wave-cooperative gave 1.12× at 4K and 1.62× at 128K.
- **Persistent kernels:** a cooperative `grid.sync()` costs ~1–1.45 µs; HIP has no dynamic parallelism.
- **Queues:** 8 ACEs; one HIP stream = one queue; overlap needs independent branches on separate streams.
- **Misc:** `HSA_SCRATCH_SINGLE_LIMIT` = 8 MiB (default 140 MiB) recovered 132 MiB VRAM on gfx1100 (must be set before `libamdhip64` loads). Compile flags for decode: `-mllvm -amdgpu-unroll-threshold-local=600 -mcumode`. Reordering `blockIdx` for L2 locality was 59 % slower.

### `docs/reference/MEGAKERNEL.md` — persistent kernels on gfx1100 **[PAGE]**
- Persistent-vs-N-launch microbench: stage working set 0.5–2 MB → 6–13× faster; 16 MB → 1.48×; 64 MB → 1.08×; 128–256 MB → 0.93–0.96×. With a fresh weight slice per stage: 1.27× at 3 MB, 1.15× at 6 MB, 1.08× at 12 MB. "Only the launch gap is recoverable." Verdict: "no-go for a 3–5x persistent whole-pass megakernel"; realistic ceiling ~1.3–1.5× from glue fusion and dispatch reduction.
- A fused selected-expert FFN megakernel (one block per token×expert, 32 blocks) ran **2.66× slower** on the GPU than the staged wide kernels (216.9 vs 81.6 µs/call): too few blocks for 96 CUs and lost coalescing.
- Verify pass at B=3 on Qwen3.6-35B-A3B: **931 launches, ~15.97 ms kernel time**; dispatch floor ~19.4 ms at ~20 µs per launch issued from Python. Graph replay with stable keys: verify 33.3 → 22.1 ms (the gain is removed host/ctypes overhead).
- GDN: giving each block 4 consecutive value columns shrank the grid 4096 → 1024 blocks and cut the recurrence kernel 72.0 → 53.4 µs (−25.8 %), not bit-exact.
- Stated recommendations: keep wide GPU-filling coalesced GEMV kernels; cut launch count and host issue cost first; use persistent kernels only for dispatch-bound cache-resident stages; keep per-cycle host state on the device.

### `docs/ROOFLINE.md` **[PAGE]**
- Cache bandwidths measured on a 7900 XTX: L1 6.14 TB/s, L2 (6 MB) 2.88 TB/s, Infinity Cache (96 MB) 2.30 TB/s. VRAM: W7900 864 GB/s theoretical; the doc cites ~960 GB/s for a 7900 XTX (summary wording was ambiguous about measured vs theoretical — **re-check**). Expect 75–85 % of peak from good streaming kernels.
- Qwen3.5-35B-A3B W4: ~1.2–1.5 GB of weights touched per token → ceiling ~576 tok/s at 864 GB/s; **measured 100 tok/s = 17 % of ceiling**. Time shares: W4 GEMV 33.8 %, paged full attention 18.6 %, W8 GEMV (lm_head + shared) 14.9 %, rotations 8.4 %, router 6.2 %, GDN 4.8 %. The 4-bit GEMV is "limited by dequant instruction overhead" (~5+ VALU instructions per weight), not by bandwidth.
- 893.8 dispatches per token in the replay path; median inter-kernel gap 3.76 µs, mean 32.93 µs.

### `docs/reference/HIP-vs-VULKAN.md` **[PAGE; W7900, ROCm 7.15 alpha, Mesa 26.1.4]**
- Vulkan (RADV/ACO) has the lower tiny-dispatch floor: command-buffer replay beats HIP graph replay by **2.44×–10.12×** for serialized tiny dispatches.
- HIP wins production-shaped quantized kernels: Q4 selected-dual Vulkan/HIP time ratio 0.50–0.56× (HIP ~2× faster), Q6 selected-down 0.675×, dense Q8_0 0.39–0.97×. Packed-dot slightly favours Vulkan (1.05–1.13×) on gfx1100.
- Its conclusion: keep HIP as the production backend; put effort into fewer launches, graph replay and fusion "since the dispatch floor is the main Vulkan advantage".
- Upstream issues named in the thread: ROCm/ROCm #6409, llvm/llvm-project #219248, ROCm/rocm-systems #10834 (HIP graph replay "10x higher dispatch overhead" vs Vulkan command buffers), #10836 — issue pages **not opened**.
- Relevance to this project: the local baseline is llama.cpp **Vulkan**, and on this card llama.cpp Vulkan generally beats llama.cpp HIP at decode. So the choice of backend is genuinely open: HIP gives better per-kernel codegen for quantized GEMV, Vulkan gives ~5× cheaper dispatch. With ~900 launches per token at ≥ 5.6 µs each, HIP dispatch alone is ≥ 5 ms per pass — more than the whole 4 ms step vLLM reports. Whatever the backend, the design target is **tens of launches per verify pass, not hundreds**.

## B9. antirez `ds4` (DwarfStar)

- https://github.com/antirez/ds4 and https://github.com/antirez/ds4/blob/main/docs/QWEN38_FLASH_NEXT.md **[PAGE]**. C (`ds4.c`, `ds4_server.c`), Objective-C Metal (`ds4_metal.m`), CUDA and ROCm sources. Backends: Metal primary, CUDA (DGX Spark), ROCm for Strix Halo; the Flash-Next doc says ROCm is **not** supported for that model.
- Design statements: "The code is self-contained and deliberately narrow, not a general GGUF runner"; own GGUF packs only; does not link GGML; model support "intentionally opportunistic"; "developed with strong assistance from AI coding agents".
- Flash-Next specifics worth copying:
  - a dedicated graph for the one architecture (`qwen4exp`): GDN, gated GQA, block-sparse attention, hyper-connections, n-gram embeddings, MoE, MTP;
  - the n-gram table stays on disk and rows are read directly from the GGUF ("without mapping or preloading");
  - kernels "preserve the original ordered reduction and FP32 accumulation"; a separate plain kernel for a safe-math mode; F16 hyper-connection mixers keep accumulation order;
  - disk KV checkpoints **include the recurrent state**; rewinds replay the retained prefix;
  - MTP: greedy acceptance by default, `--mtp-exact-sampling` falls back to ordinary decoding for sampled requests; `DS4_QWEN4_MTP_PREFILL=off` leaves predictor history at zero and lowers acceptance (the MTP block needs its own KV history from the prompt);
  - testing: GPU kernels vs CPU reference; routed intermediates compared bit for bit; one-shot vs session path compared at identical chunk boundaries including full logits; official continuations for 100 short and 12 long prompts; a 31K-token story with 16 facts.
- Pitfalls it documents: different prefill chunk sizes change reduction order and can flip routed expert choices; batched decode can differ from solo decode; expanding a quantized n-gram table to BF16 does not restore precision.
- Speed (DGX Spark, resident, no MTP): ~745–755 tok/s prefill, 21–22.6 tok/s decode for Flash-Next — not a speed reference, a correctness/design reference.

## B10. Launch overhead, persistent/mega-kernels, speculation on sparse MoE

| Source | Date | Claim / numbers | Use for this engine |
|---|---|---|---|
| Cohere, "megakernels" — https://cohere.com/blog/megakernels **[PAGE]** | 2026-09-08 | At small batch "the GPU spends a surprising fraction of every decode step waiting rather than computing"; a typical engine leaves "61% of bandwidth" unused. One persistent threadblock per SM, host-built task list (32-int descriptors, 16 opcodes), barrier counters in global memory, 4 warp roles. Single H100, 30B/3.3B-active MoE, BF16: **292 tok/s vs vLLM 185 (1.58×)** at batch 1 = 62 % of a ~470 tok/s bandwidth bound. | Closest published analogue of "3B-active MoE at batch 1". Shows the bound to aim at is bytes-per-token ÷ bandwidth and that stock engines reach ~40 % of it. |
| MonoMoE, arXiv:2609.04244 — https://arxiv.org/abs/2609.04244 **[PAGE]** | 2026-08-19 | "Weight-major" persistent kernel for quantized MoE decode: the step's token tile sits on the N dimension and blocks are partitioned over expert-weight tiles; routing, top-k, dequant, both projections, activation, reduction in one launch. Up to 1.54× vs vLLM grouped GEMM on the MoE operator; up to 18.7 % lower TPOT. Code in FlashInfer. | Iterate over expert weights, not tokens: for a 3–4-token verify window, read each selected expert once and apply it to all tokens that routed to it. |
| "Understanding GPU Megakernels: Why Residency Can Mislead", arXiv:2611.00495 — https://arxiv.org/abs/2611.00495 **[PAGE]** | 2026-10-31 | Rebuilding two megakernels as separate kernels with programmatic dependent launch got within noise (−5.7 % latency in one case). Persistent kernels keep an edge only in prefetching; sync costs can cancel it; "filling idle SMs helps little once memory bandwidth is saturated". | Counterweight: do not assume a megakernel is required. Matches hipEngine's gfx1100 finding. |
| LMSYS / SGLang, Muse Spark Open — https://lmsys.org/blog/2026-11-05-muse-spark-open-ultrafast/ **[PAGE]** | 2026-11-05 | 256-expert/top-8 MoE, 8× GB300: step **12.9 ms with 1,450 kernels → 5.9 ms with 97 kernels**; draft model 175 kernels → 8 launches (2.6×). Prefetching the 14 most-used experts into L2 saves ~0.2 of 5.3 ms. Instruction cache matters: kernels of 215–314 KB vs ~128 KB cached per SM. | One launch per layer is achievable on a 256/8 MoE; draft and verify captured in one graph. |
| vLLM FlyDSL MonoKernels (B5) | 2026-11-18 | 32 kernels / 320 µs per layer → 2 kernels / 115 µs on MI300X. | Same on AMD datacenter hardware. |
| SGLang Flash-Next blog (A2.4) | 2026-08-26 | Per-op kernel times at M=4: Mix 6.03 µs, Combine 2.13 µs; indexer overlapped with QKV projection on a second stream; one indexer run per MTP iteration. | Target magnitudes for the glue ops. |
| hipEngine MEGAKERNEL.md / RDNA3 guide (B8) | 2026 | gfx1100: 5.6–12 µs per launch; persistent kernels pay only for cache-resident stages; ~1.3–1.5× realistic ceiling. | The RDNA3-specific reality check. |
| "Why Speculative Decoding Works Better Than Predicted on Sparse MoE Models", arXiv:2610.38981 — https://arxiv.org/abs/2610.38981 **[PAGE, abstract]** | 2026-10-28, NeurIPS 2026 (Ranjan, Teru, Venkitesh, Locatelli) | Earlier theory predicted MoE speculation peaks at medium batch because verified tokens activate more experts. On 10 MoE models (30B–1T, 8–512 experts), fine-grained MoEs get **higher speedup at low batch**: draft tokens overlap in routing (fewer unique experts than tokens × k), MoE kernels use bandwidth better than attention, and L2 absorbs repeated reads of co-routed experts. An IPF model predicts unique-expert counts within 4 %. | Justifies MTP as the main lever on this model: a 3-token verify does not cost 3× expert bytes. Measure unique experts per window on the 7900 XTX (L2 6 MiB + 96 MiB Infinity Cache can hold several 2 MB experts). Full paper not read. |
| Strata paper (B6) | 2026-09 | Dense weights are read once per window regardless of window size; prefill is bound by per-expert launches and dequantization. | Same conclusion from a consumer-GPU engine. |

Also surfaced, not opened: arXiv:2512.22219 "Mirage Persistent Kernel", arXiv:2606.09682 "AutoMegaKernel", arXiv:2603.12465 "TaxBreak" (host-overhead decomposition), OSDI'26 "cheng".

## B11. Measured Qwen4-35B-A3B speeds (baselines)

No published Qwen4-35B-A3B measurement on an RX 7900 XTX, W7900, or any RDNA3/RDNA4 card was found (search 2026-12-04; the model is hours old). Strata's HIP path is build-only; hipEngine does not list the model. The only Radeon data point is the local one.

| Hardware | Engine / settings | Decode tok/s | Prefill tok/s | Source |
|---|---|---|---|---|
| **RX 7900 XTX** | llama.cpp master, Vulkan, UD-IQ4_XS, ctx 131072, q8_0 KV, MTP depth 2 | **136–147** | ~2200 | local measurement (project owner) |
| RTX 4090 24 GB | Strata PR #7790, UD-Q4_K_XL, greedy | 103 no MTP; 224 MTP spec 2 | ~5.9k at 1M | [RAW] |
| RTX 5090 32 GB | Strata fork, UD-IQ4_XS, 131K FP16 KV | 248.8 raw; 281.8 MTP | — | [PAGE] #7773 |
| RTX 5090 32 GB | Strata fork, UD-Q4_K_XL | 226.0 raw; 298.9 MTP; 346.8–385.1 with batched router | 6.8k–8.4k | [PAGE] #7773, #7812 |
| RTX 5090 32 GB | llama.cpp, UD-Q4_K_XL, greedy | 174.9 no draft; 224.0 MTP n-max 1 | — | [PAGE] Unsloth guide |
| RTX 5090 32 GB | SGLang, NVFP4, PLE in host RAM, MTP | 248.74 end-to-end (2.25 ms TPOT) | — | [PAGE] SGLang cookbook |
| RTX 5070 Ti 16 GB | Strata q4_lite, Q4_K_M, MTP | 157–168 | 5,866 | [PAGE] #7808 |
| B200 | llama-bench, UD-IQ4_XS, engram on CPU | 172.3 (tg128) | 6,148 (pp4096) | [PAGE] Unsloth guide |
| B300 | vLLM, FP8, MTP-3, NVFP4 KV, sampling | 514 | — | [PAGE] vLLM blog |
| M5 Max 128 GB | llama.cpp, UD-Q4_K_XL | 91.2; 118.5 MTP | — | [PAGE] Unsloth guide |
| Arc Pro B70 32 GB | Strata SYCL, UD-Q4_K_XL, no drafting | 77.7 | ~695 | [RAW] PR #7790 |

Related RDNA3 reference points for the predecessor shape (Qwen3.6-35B-A3B, same trunk geometry, no hyper-connections/QSA/PLE): hipEngine W7900 UD-Q4_K_M 95.0 decode / 122.7 with MTP / 2924.5 prefill; llama.cpp Vulkan Q4 122.2 on W7900.

Reading the table: the local Vulkan result with MTP (136–147) is already about what a 4090 gets from llama.cpp-class engines without MTP, and ~60–65 % of Strata-on-4090 with MTP (224). A 4090 has ~1008 GB/s vs the 7900 XTX's 960 GB/s (nominal GDDR6 figures from general knowledge, not re-verified here), so bandwidth does not explain that gap; launch count, router batching, and dense-path kernels do.


## B12. The gfx1100 sources of the "Basalt-inspired" proposal (TODO N1) **[PAGE; read 2026-12-10, nothing run]**

Four repositories the proposal of 2026-12-09 names. All four exist and all four are **MIT** (code may be reused
with attribution; inside them: `radiance`'s chunked GDN kernels and NInfer's head top-k are Apache-2.0). Read
through a fetch tool, partly as summaries, and only in part — what was not opened is listed per source. Every
number is the author's own on the author's machine.

### nicejunjie/Strata-rdna3 — Strata for one or two RX 7900 XTX (HIP)

Read: README, `docs/RDNA3_SETTINGS.md`, `docs/AMD_HIP_PERFORMANCE.md`, `src/prefill/wmma_gemm.{h,cu}`,
`src/kernels/pf_wmma_parity.cpp`. Not read: the decode kernels (persistent routed-expert kernel, fused GDN / QSA
nodes, split-load GEMV), `src/prefill/gdn_chunk.cu`, `moe_fused_iq.cu`, `docs/DETAILS.md`, `rdna3/README.md`.

- Qwen4-35B-A3B UD-Q4_K_M, "work in progress", 2026-12-08, one / two cards: prefill at 16K 6,994 / 12,426 tok/s;
  decode English 239.5 / 293.7, Python 342.3 / 404.9 tok/s at 4K (DFlash 2 drafter, 8 tokens deep);
  `--prefill 8192` on one card, INT8 K/V.
- Prompt GEMM on WMMA (f16 / bf16 operands, f32 sums; dense weights, not decoded in the kernel):
  `gemm_wmma_64x64_4w` (4 waves, 64 × 64 block, K step 16, W double-buffered in 4 KB of LDS, the next W tile
  issued before the four products of the present one); `pfg::kernel` (128 × 256 or 128 × 128 block, BK 32, 8
  waves, both operands double-buffered in LDS ≈ 61 / 40 KB, "grouped tile order (8 row tiles sweep all column
  tiles: the weights stream from DRAM once per group)", the next stage "prefetched into named registers (arrays
  there went to scratch)"); `kernel_bk64` (BK 64, one buffer, 2 barriers per tile). Measured on **gfx1151**, not
  gfx1100: 30–33 TFLOPS against hipBLASLt's 25–27; BK 64 38.0 → 41.3.
- `kernel_hcdown`: hyper-connection down (N 320) and inject (N 4) as one bf16 GEMM with an epilogue that splits
  the columns, the activation read once: 3.60 / 3.77 ms against 6.78 + 1.81 (hipBLASLt, 16K tokens, card not
  named). A "skinny" bf16 kernel does the GDN alpha + beta pair and the shared-expert gate in one read of X.
- README, without sources or per-change numbers: "a persistent routed-expert kernel (gate/up, SwiGLU and down
  in one launch)", "split-load Q8_0 GEMVs" (every weight load issued before the first dot product), "a register
  top-k for QSA at 262K capacity, split across many CTAs past 96K", "top-k + expert plan in one launch", chunked
  GDN "on FP16 matrix cores", verify window and drafter replayed as AQL packets instead of graph launches.
- Negative: static 16K chunks, wider FP16 expert tuning and a 192-slot ring "gave no consistent end-to-end win"
  (older branch); fewer hardware queues cost the two-card prompt path 27–31 %.

### stew675/llama-cpp-rdna-boosts — patches on llama.cpp for RDNA (HIP)

Read: README, `WORKLOG.md` (six entries of 2026-12-09), part of one archived day and of `patches/README.md`.
Not read: the archive since 2026-09-11 and the 1.26 MB patch-notes history, where most of the GDN / QSA / MMQ
numbers are. No GDN speed number and no description of the QSA top-k was found.

- Exactness: clang contracting the indexer's rotation into FMAs moved 15 % of the rotated channels by 1 ULP and
  flipped borderline top-k blocks (mean KLD +0.004 … +0.006 until fixed). And: "the shape is not
  bit-reproducible run to run" — two identical processes differ in the last bit, eight runs of 512 tokens gave
  four texts; unexplained there.
- Mat-vec for the verify window ("MMQ"): WMMA iu8 for 2–8 columns; Q5_K with 4 values per lane −29 … −36 % µs
  per call on gfx1100; a two-row band for IQ3 / IQ2 (IQ3_S, 4 columns: 42.1 → 31.8 µs); +2.5 % (depth 2) and
  +6.5 % (depth 4) MTP decode.
- qwen4exp hyper-connection: low-rank up + collapse fused, +13.0 % decode at depth 0 on a 7900 XTX (their
  baseline is llama.cpp's graph); the hc tensors requantised to BF16, +25 % — a file change, not a kernel.
- Dropped there: a 16-bit hc path that was fast only while it was wrong (+6.1 % → +4.4 % once correct, left off).

### jesdga95/basalt 0.7.2 (tag `v0.7.2`, c696074) — NVIDIA Blackwell, not AMD

Read: release notes 0.7.0–0.7.2, `src/kernels/cuda/head_topk.cu`, `expert_plan.cu`, `expert_tier.hpp`. Not found:
the attention top-k the notes call the "cluster kernel". Measured on RTX 5090 / 5060 Ti.

- Decode top-k on the cluster kernel at every context (it had fallen to a one-block kernel past ≈ 770K cells):
  +16 % at 200K, +31 % at 500K, +30 % at 800K tok/s; prompt reads past 262K cells on a partitioned top-k,
  +9 … 15 %, "Same outputs."
- `moe_plan`: one block of 256 threads, a thread per expert, counts the (row, slot) pairs per expert, writes the
  group list and each pair's place on the device, records the first groups of the next window for read-ahead.
  `moe_sort`: a stable counting sort of a prompt chunk's pairs by expert in three launches. Experts not on the
  card are computed by a CPU pool and promoted after repeated misses. 800K context: 237 → 329 tok/s.
- Number formats: int8 tensor-core products (W8A8, an activation scale per 32) for the Q8_0 projections in the
  prompt path; "exact masked" tensor-core tiles for Q8_0 / Q6_K / Q5_K / Q4_K products above 8 columns; prompt
  chunks of 8,192 rows; verify windows of 5–8 rows.
- Head top-k (output head, from NInfer): producers of 64 / 128 rows, a warp merge sort of 64-bit keys (score
  bits, then inverted id: ties to the lower id), merged with fan-in 32.

### KurrynDev13/Basalt-Ada — Basalt for NVIDIA Ada (RTX 4070 SUPER)

Read: README, `docs/architecture/batching.md`, `docs/changelog/0.5.7.md`. A fork of Basalt, not of Strata. **No
kernel-level MMQ benchmark was found**: its tables are end-to-end tok/s. (The "75.3 TOP/s
against 84.8 TFLOP/s" that TODO N quotes for s8 products is hipEngine's, §B8 — a W7900, 4096³.) One formula: R rows that pick k of E experts each
touch `E (1 − (1 − k / E)^R)` distinct experts a layer.

### Against this engine's records

| Their form | Here |
| --- | --- |
| Pair-major expert GEMM, weights decoded in the kernel | built (old 7.2–7.4); the pair tiles loaded ahead: F25 |
| Top-k in slices + merge past ≈ 96K–262K | built (Q7), exact in 392 cases |
| Routing, expert plan and sort on the device | built (old 5.3, `pf_moe_sort`); every expert is resident, no miss path |
| One kernel for gate / up + SwiGLU + down | dropped (old 6.6: 647–673 µs against 577); megakernel not pursued (P) |
| All weight loads before the first dot product (GEMV) | mixers built (K5); routed mat-vecs: no gain (K11) |
| hc down + inject as one GEMM | the file's tensor is already fused (`hc_*_down_inject`); the WMMA form is F14 |
| 128 × 256 blocks, BK 32, double-buffered LDS, grouped tile order | F15 (open) — the same shape Carnelian has |
| Prompt chunks of 8,192 / 16,384 | F8, F16 (open); 2,048 served |
| Chunked GDN on matrix instructions | F21 (open); `pf_gdn_delta` is 60 of 448 ms per chunk and 88 % arithmetic (F28) |
| int8 matrix products for Q8_0 operands (W8A8, scale per 32) | N3 (open); decode: K9 dropped int8 activations |
| "Skinny" one-wave GEMM for products of < 32 columns (GDN alpha + beta, shared gate), X read once | **in neither list** |
| No FMA contraction where a selection depends on the last bit | the kernels use `precise` on such sums (L-section fixes); not audited as a rule |

**What N1 changes:** nothing in these sources is a form this engine has neither built, dropped nor already
planned, except the skinny GEMM — and that one's products are small here (`gemm_f16:router` 6.1 ms, `sh_down`
2.4 ms of 448). The useful part is the weight they add to boxes that exist: Strata-rdna3 reaches 6,994 prompt
tok/s on the same card with 8,192-token chunks and the 128 × 256 GEMM (F8 / F16, F15), and both Strata-rdna3
and the radiance port run the GDN recurrence in chunks on matrix instructions (F21) — the one prefill kernel
here that the captures show to be arithmetic and nothing else.

## B13. Sources of the research note of 2026-12-10 (TODO J) **[PAGE; read 2026-12-10, nothing run]**

Read through a fetch tool, partly as summaries. Every number is the author's own.

- **RDNA Boosts PR #444 → r465** (work log entry 261209.007, archived under `archive/worklog/`): five GDN
  patches, each bit-identical with a switch. (1) the conv's inputs are kept alive until the q / k norms are
  computed (an allocator fix); (2) conv and the BF16 gate / beta rows in one launch (Q8_0 keeps the old path);
  (3) the output's gated norm inside the GDN launch, one launch less per layer; (4) the norm + gate kernel
  takes z at the verify width, three launches less per layer and verify step; (5) `concat_non_cont` splits a
  row over several blocks, 7.4 → 1.9 µs per GDN layer. Contributor: 125.2 → 128.5 t/s (+2.6 %) on a 7900 XTX,
  Q4_K_M, `llama-bench`. **The maintainer did not reproduce that**: +1.3 % with MTP-3 on two R9700, plain
  decode +0.5–0.7 %, inside the spread. Their baseline is llama.cpp's graph. Here: TODO K2 (conv + gated norm
  are ≈ 2 % of a round; norm + `ssm_out` in one kernel was slower at 2–4 columns).
- **RDNA Boosts PR #458** (merged 2026-12-09): `indexer-score.cu` lacked the `#pragma clang fp contract(off)`
  that `rope.cu` had, so the indexer's rotation became FMAs: 1 ULP on ≈ 15 % of the rotated channels, top-k
  flips in the 10 sparse layers. After the fix the pooled prefill path (`LLAMA_QSA_PREFILL_POOL=1`) equals
  the chain (mean KLD 0.000310 → 0). The page does not say what the pool caches; a commit message says its
  speed is nil (5,931.5 against 5,967.3 t/s at 63K) and it stays opt-in. Here: `attn_prep.comp` is contracted
  too (TODO J3) and it does not matter, because one kernel serves every path.
- **Sieve, arXiv:2612.11674** (2026-12-07, abstract only; no affiliation, GPU or model named): an append of
  ≤ 2K tokens to a cached context of 64K–208K reads 5–31 % of it, an entry read is selected by ≈ 11 of the
  append's queries; the FP8 cache is converted to BF16 either for the union of the selections or for the whole
  context, chosen per request, inside a persistent attention kernel; bitwise equal to whole-context
  conversion; 1.43× on append-only steps and 1.32× on average **against whole-context conversion + FlashMLA**.
  Here the cells are decoded in place and only when selected (`attn_sparse`), so that baseline never existed;
  the statistics agree with F9's (union 12–15 % of the reads, a block serves 7–9 of 64 queries). What is
  left of the idea: one decode per round instead of one per query → TODO J1.
- Not opened: the routing-prediction paper, the Intel offload paper, vLLM #58449 / #66792 (as before).

---

## B14. Strata-7900XTX: the pair attention and the GDN prep / scan kernels (TODO D1) **[CODE; read 2026-12-10, nothing run]**

`AlligatorDan/Strata-7900XTX`, branch `q4-turbo-gfx1100` at `af94433` (MIT), read from a shallow clone:
`engine/src/kernels/cuda/qsa_prompt_attn.cu` lines 2750–3420 and `engine/src/prefill/kernels.cu` lines
2496–2912. No per-stage timing of either piece is in the repository; `docs/DETAILS.md` gives for the GDN
form "recurrence 1.6× faster, 4K–128K prompt 1.4–2.1 %" on a Radeon 8060S (gfx1151), nothing for gfx1100,
and nothing for the pair kernel. An outside reading (MAD-Engine, its own §B13) says the same as (a) and (b)
below; it was checked line by line against the source here.

**(a) `pa_pair_union_kernel` and `prompt_attn_wmma_pair_v2_kernel` (`STRATA_PA_PAIR`).**

- *Union.* One workgroup of 256 lanes per pair (queries 2i, 2i + 1). Both sorted id lists go into shared
  memory (2 × 2,052 words, 16.4 KB); every lane takes an equal slice of the merged sequence, finds its
  start by a binary search over the diagonal (merge path) and writes its records at an offset from a prefix
  sum over the lanes. A record is `cell << 2 | mask`, mask bit 0 = query 0 has the cell, bit 1 = query 1.
  When both queries are dense prefixes the kernel reads no id and writes one negative length; the
  attention kernel then counts the cells itself and masks by position. Scratch: 2 · cap words per pair.
- *Attention.* A workgroup per (pair, kv head), 128 lanes: wave w owns the dimensions 64w … 64w + 63 —
  their int8 cell has one f16 scale per 64 values, so a wave has one K scale and one V scale per cell
  (ours: one per 32 values, two per wave). The 16 rows of the query operand are the 8 q heads of query 0
  and the 8 of query 1, each query scaled by its own power of two (2¹⁴ / its largest value) and rounded
  to f16 once. The workgroup walks the whole union in chunks of 32 cells:
  1. K: per 16-cell tile, the lane's cell row is loaded from global memory as four 16-byte words, turned
     into an f16 operand in registers and multiplied (4 products per tile); the partial score of the wave
     times the cell's K scale goes to shared memory. K never touches shared memory.
  2. One barrier. The scores of the four waves are summed per (row, cell); a cell the row's query lacks
     gets −∞. Softmax is online: running maximum `m` and sum `l` per row, the accumulators rescaled by
     `exp2(m_old − m_new)` each chunk. No second pass, no array of weights beyond the chunk, no combine
     kernel.
  3. V: the 32 cells' int8 rows, loaded a chunk ahead, are transposed inside the wave into shared memory
     (4 consecutive cells packed into one word per dimension), and the next chunk's ids, page table
     entries, V scales and V rows are issued *before* the products. Then two products per 16 dimensions
     with the operand p · (V scale / largest V scale of the chunk) · 2¹⁴.
  4. Epilogue: acc / l, and with the gate fused the sigmoid of the gate input and an f16 store.
- *Shared memory.* v1 20,032 B; v2 10,496 B: the scores (8,448 B, live from K to the softmax) and
  {p, transposed V} (10,304 B, live from the softmax to the V products) share one union. The comment
  claims six workgroups per compute-unit pair.
- *What a missing cell costs.* Nothing beyond the union being longer: its K load, its K products and its
  V products are done for the tile anyway and the row's weight is 0. The saving is therefore
  1 − union / (cells of query 0 + cells of query 1) of all loads and products, and the driver prints
  exactly that ratio (`STRATA_PA_PAIR_STAT`: "union/ind … K/V saving"). No value of it is recorded.
- A 4-query form exists (`pa_quad_union_kernel`, 36.4 KB of shared memory, written for a 128 KiB budget).

**(b) `gdn_wmma_prep_kernel` and `gdn_wmma_scan_kernel` (`STRATA_GDN_CHUNKED=3`).** Chunks of 16 tokens.
With γ_t the gate's running sum inside the chunk and S₀ the state before it:
A[t][i] = β_t e^(γ_t − γ_i) k_t·k_i (i < t), T = (I + A)⁻¹, P[t][i] = e^(γ_t − γ_i) q_t·k_i (i ≤ t),
Y = β (V − e^γ K S₀), D = T Y, o = e^γ Q S₀ + P D, S = e^(γ_last) S₀ + Kᵀ (e^(γ_last − γ) D).

- *Prep.* A workgroup per (key head, chunk), a wave per value head of that key head (2 here). K Kᵀ and
  Q Kᵀ are 8 products each (f16 operands, f32 sums). A is written to shared memory in f32. **T is not
  computed on matrix instructions:** lane c holds column c and runs the forward substitution over the 16
  rows with `fmaf`, in f32 (a triangular 16 × 16 system: 120 fused multiply-adds per lane). T and P are
  stored f16, row-major, 1 KB per (chunk, value head): 4 MiB for 2,048 tokens. The grid runs the key
  heads along x so that the workgroups in flight read the same token rows (14 ms against 2.2 ms for 16K
  tokens on gfx1151 for the other order).
- *Scan.* A workgroup per value head (32 in all), 8 waves, wave w owns value columns 16w … 16w + 15 and
  holds its 128 × 16 slice of the state in 8 f32 accumulators **for the whole prompt**; the state is read
  once before the first chunk and stored once after the last. Per chunk and wave 26 products: K S₀ and
  Q S₀ (8 each), D = T Y (1), P D (1), the state update (8). Two barriers per chunk, both waiting on
  shared memory only (`s_waitcnt lgkmcnt(0)` + `s_barrier` in inline assembly, so that the next chunk's
  global loads stay in flight). The chunk's k, q, v rows and its T / P word are loaded one chunk ahead; a
  dummy load touches the lines of the chunk three ahead. The output norm and the z gate are fused; the
  output rows are stored f16 one chunk late.
- *The step that has no counterpart in GLSL.* The state, Y and D are accumulators that are needed as B
  operands of the next product. The fork converts in registers (`gw_acc_to_b`: round pairs of rows to
  f16, fetch the other half-wave's pairs with `permlanex16`, interleave with a byte permute). The exactness
  of the whole form (T and P in f16) is measured on our CPU reference: as exact as F21's (TODO D3).
- A 32-token variant exists (`STRATA_GDN_CHUNKED=5`, from line 2909): half the chunk iterations and
  barriers, each state operand reused for four products.

**Against our kernels.**

| | the fork | here |
| --- | --- | --- |
| Attention, work split | a workgroup walks one pair's whole union, online softmax | `pf_attn_q8`: a workgroup per 64-cell chunk, partials merged by `attn_combine`; two passes over the weights |
| Rows of the tile | 2 queries × 8 heads, one f16 | 8 heads hi + 8 heads lo of one query (the split) — with single f16 served, the lo rows are free |
| K into the product | global → registers → product | global → conversion → shared memory (`ab`) → `coopMatLoad` |
| Shared memory | 10.25 KB | 54 KB (`tl` alone 32 KB: one partial per 32-value scale block) |
| GDN chunk | 16 tokens, T ahead, 26 products | 64 tokens, substitution for U inside the scan (F21) |
| GDN state | in accumulators for the prompt | f16 tiles in scratch, reloaded and stored every chunk |

**What does not carry over to Vulkan on this driver (checked 2026-12-10 against `vulkaninfo` and the
installed registry, nothing run):**

1. *Accumulator → operand without memory.* A `coopmat` is opaque; `VK_KHR_cooperative_matrix` converts
   the component type of a matrix only within the same use. RADV here offers `VK_KHR_cooperative_matrix`
   and `VK_EXT_cooperative_matrix_maintenance1` (a second properties query and saturating accumulation),
   and no conversion extension (the SPIR-V headers know `CooperativeMatrixConversionsEXT` / `NV` / `QCOM`;
   none is offered). So S₀, Y and D each go through `coopMatStore` → f16 → `coopMatLoad`: per chunk and
   wave 8 + 1 + 1 round trips through shared memory where the fork has none. D3's "no state round trip
   through memory" can mean no round trip through *global* memory; the state can stay in shared memory
   (128 × 128 f16 = 32 KB for a whole value head — at D2's limit — or f32 accumulators plus a 4 KB f16
   copy per wave).
2. *int8 → f16 in registers.* The fork builds the K operand with two byte permutes and a packed add. In
   GLSL the cell's bytes must be converted and stored before `coopMatLoad`; `pf_attn_q8`'s comment names
   these stores as most of its instructions. The alternative here is the s8 product (N3: it runs at the
   f16 rate and loads the int8 cells as they are stored) with an int8 query.
3. *A barrier that waits on shared memory only.* `barrier()` in GLSL is the full one. Loads issued before
   it are waited for — what F24 measured for the expert kernels. The "loads a chunk ahead" order is
   still worth having (F25 gained 8–9 % with it in the expert GEMMs), but each barrier ends the overlap.

**What carries over, and what it changes in D2 and D3.**

- D2: the online softmax and the walk of the whole union by one workgroup remove `tl` (32 KB), `el`
  and the partials for `attn_combine`; with our 32-value scale blocks the score partials are
  8 × 16 × 33 floats = 16.9 KB, V staged for 32 cells 8.2 KB — about 27 KB without the fork's union
  trick, under the limit. The pair's gain is bounded by 1 − union / (n₀ + n₁) of adjacent queries, which
  D2's host step measures first; the union kernel is cheap and can be taken as it is (merge path, 2-bit
  masks, the dense-prefix shortcut). The ring and host-tier address of a cell (`cell_at`) is per record,
  as in `pf_attn_q8`.
- D3: the prep stage is as the box describes, except that the inverse is a per-lane substitution in f32,
  not a product — cheap, parallel over chunks, and it removes the substitution from the scan, which is
  what F21's form spends its scan on. The scan's cost here is set by item 1: 10 store / load round trips
  through shared memory per chunk and wave. A 32-token chunk halves them per token. The bar (below
  1,300 µs per layer at 2,048 tokens) stands; the host has nothing more to decide before the kernel.

# Synthesis — what the references imply for the engine

1. **Bytes per token (derived, UD-IQ4_XS):** routed experts 8 × 3.15 M × 40 ≈ 1.01 B weights at ~4.3 bpw ≈ 0.55 GB; shared experts 126 M at Q8_0 ≈ 0.13 GB; hyper-connection mixers ≈ 338 M weights at Q8_0/Q6_K ≈ 0.32 GB; GDN projections (30 × ~34 M at Q5_K/Q8_0) ≈ 0.79 GB; QSA projections (10 × ~27 M at Q8_0) ≈ 0.29 GB; LM head 508 M at Q6_K ≈ 0.42 GB (once per sampled position). Roughly 2.5 GB per single-token pass → a bandwidth bound of ~380 tok/s at the card's nominal 960 GB/s before speculation. This is my arithmetic from tensor shapes and nominal bits-per-weight, **not a measurement**; the dense share (≈ 75–80 %) is what makes multi-token verify windows pay, as Strata and arXiv:2610.38981 describe.
2. **The dense paths, not the experts, dominate** on this model — unlike Flash-Next packs where experts are the story. Hyper-connection mixers and GDN projections deserve the best kernels and the most careful format choice (Strata/Basalt both moved HC weights to int8).
3. **Launch budget:** at ≥ 5.6 µs per HIP launch and 40 layers, anything above ~4–6 launches per layer costs more than 1 ms per pass. All fast engines converge on ~2 launches per layer (mix + mixer-front; mixer-back + router + MoE + combine). On gfx1100 keep the big GEMVs as wide grids and fuse only the cache-resident glue (norms, gates, router, top-k, combine).
4. **Router:** batch it across the verify window and keep softmax/top-k/normalization order fixed (Strata #7812: 35 % of the verify step when done per token).
5. **MTP:** depth 2 is the consensus optimum for llama.cpp/Strata at greedy; vLLM/SGLang use 3–4 with cheaper drafts. Draft cheaply: one indexer run per iteration, bounded MTP attention window, reduced draft vocabulary, drafter block possibly at lower precision. Exactness under sampling needs rejection sampling or acceptance collapses.
6. **QSA:** gather the ≤ 2051 selected rows instead of masking the full cache (llama.cpp masks). Keep block keys as mean → norm → RoPE-at-block-start in FP32.
7. **n-gram table:** keep it in host RAM / page cache; 16 rows of 128 values per token, addresses known one token ahead; the Q8_0 table is a free quality gain (no VRAM cost).
8. **Correctness harness:** transformers `modeling_qwen4_moe.py` for the trunk, llama.cpp `graph_mtp` for the drafter; compare routed expert ids and full logits; test with forced-wrong drafts and rollbacks (Strata), fixed chunk boundaries (ds4).

---

# Gaps and items not verified

- `https://qwen.ai/blog?id=qwen4-35b-a3b` and `…qwen4-max`: could not be read (JS-only).
- No official Qwen4 GitHub repo/README found; no Qwen4-specific paper. Tech report arXiv:2608.30320 read at abstract level only.
- "Trained for an NVFP4 KV cache": single source (vLLM blog); not on the model card.
- Per-tensor quant types for UD quants other than UD-IQ4_XS: not dumped. The UD-IQ4_XS block-40 (MTP) assignment is inferred from counts.
- Which shards of the official safetensors hold the n-gram table: not checked (`model.safetensors.index.json` not opened).
- Basalt's concrete kernel changes behind "2.6×": not documented in any page opened; would require reading its source.
- Strata fork branch `qwen4-rdna-gr-geom`, PRs #7774 / #7795 / #7807: not opened.
- hipEngine docs read only partly (`KERNELS.md` first 100k of 169k chars; `ROOFLINE.md` first 100k of 111k); `LESSONS-LEARNED.md`, `GGUF_DECODE_REPACK.md`, `MTP.md`, `PM4.md` not opened. The 7900 XTX "960 GB/s" figure needs a second look.
- vLLM AMD mono-decode source for Qwen4 (`vllm/models/<model>/amd/`) and AITER/FlyDSL repos: not opened; described from the blog and recipe only. vLLM PRs #53896, #58449, #66792 not opened individually.
- Splash, ninfer, HyperQwen (the single-model engines Strata credits): not opened.
- M-RoPE source papers (Qwen2-VL / Qwen3-VL) and DeepSeek-V3.2 DSA paper: cited from memory/second-hand, not re-fetched.
- All **[PAGE]** numbers passed through a summarizing fetch tool; re-read the page before relying on any single figure.

# Source index (URLs)

Official: https://huggingface.co/Qwen/Qwen4-35B-A3B · https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8 · https://huggingface.co/blog/qwen4 · https://arxiv.org/abs/2608.30320
Reference code: https://github.com/huggingface/transformers/pull/51678 · https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py · https://github.com/ggml-org/llama.cpp/pull/33626 · /pull/27742 · /pull/27941 · /pull/29761 · /pull/31185 · https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen4exp.cpp · https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF
Serving engines: https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b · https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B · https://vllm.ai/blog/2026-11-18-flydsl-monokernels · https://www.lmsys.org/blog/2026-08-26-qwen-flash-next · https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B · https://lmsys.org/blog/2026-11-05-muse-spark-open-ultrafast/ · https://github.com/ROCm/aiter · https://github.com/ROCm/FlyDSL
GGUF: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF · https://unsloth.ai/docs/models/qwen4 · https://github.com/unslothai/unsloth/pull/21281 · https://github.com/ml-explore/mlx-lm/pull/2128
Single-model engines: https://github.com/Niko1221/Strata (PR /pull/7790, /pull/7812, issues /issues/7808, /issues/7773, docs/AMD_HIP.md, docs/DETAILS.md, docs/paper/Strata-Paper.pdf) · https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt · https://github.com/jesdga95/basalt · https://prismix.dev/news/bb0f0693cafc · https://github.com/shisa-ai/hipEngine (docs/RDNA3-TUNING-GUIDE.md, docs/reference/MEGAKERNEL.md, docs/ROOFLINE.md, docs/reference/HIP-vs-VULKAN.md, docs/KERNELS.md) · https://community.frame.work/t/hipengine-fast-native-qwen-3-6-inference-for-rdna3-including-strix-halo/82803 · https://github.com/antirez/ds4 (docs/QWEN38_FLASH_NEXT.md)
Papers: https://arxiv.org/abs/2412.06464 (Gated DeltaNet) · https://arxiv.org/abs/2409.19606 (Hyper-Connections) · https://arxiv.org/abs/2601.07372 (Engram) · https://arxiv.org/abs/2610.38981 (speculation on sparse MoE) · https://arxiv.org/abs/2609.04244 (MonoMoE) · https://arxiv.org/abs/2611.00495 (megakernel residency) · https://cohere.com/blog/megakernels
