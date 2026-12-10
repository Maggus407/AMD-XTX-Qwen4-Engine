# Changelog

Measurements and the history of every subsystem are in `TODO.md` and `TODO-history.md`; this file lists
what changes for someone who uses the engine.

## Unreleased

- Prefill attention reads the K/V cells of two adjacent prompt positions in one product
  (`pf_pair_union`, `pf_attn_pair`): cold prefill about 7 % faster (4,874 → 5,199–5,244 prompt tok/s on a
  19.5K prompt, 4,676 → 5,024–5,031 on a 128K prompt). Queries, cells and weights enter these products as
  single f16. `PF_ATTN_PAIR=0` restores the previous kernel.
- At `--ctx 262144`, decode past about 104K tokens of context reads the attention index once for all
  columns of a verify window: about 2 % faster at 250K (272 → 277 tok/s), the same output. Shorter
  sequences and smaller contexts are unchanged. `ATTN_SCORE_WIN=0` restores the previous kernel.

- Sessions (an outside audit, five findings):
  - a request that shares only the beginning of a parked conversation (a sub-agent on the same system
    prompt, an edited history) no longer discards the rest of that conversation: going back to it
    decodes nothing again (11.6K tokens: 17 ms instead of about 2.5 s);
  - a request cancelled while an image is being decoded keeps what was decoded, and a new image in the
    next request no longer drops the conversation the decoder holds;
  - an image prompt that ends within a few dozen tokens of the context size no longer stops the engine
    after a prefix hit;
  - when host memory is too short to park a conversation, the conversations already parked stay;
  - a request that is refused (too long, a bad parameter) no longer empties the tokenizer's cache of
    the conversation before it.
- `timings` reports `parked`, `unparked` and `swap_ms`.
- DFlash2 (the external block drafter, Unsloth's GGUF files of 2026-12-09) was measured again and is not
  used: on this engine's output it confirms 1.1–2.0 of its 7 proposals per round at temperature 1, and no
  way of mixing it with the built-in MTP drafts comes out ahead (`bench/DFLASH2-FINDINGS.md`). The engine
  and the server do not read a drafter file; serving is unchanged. New for whoever wants to repeat the
  measurement: a CPU reference of the drafter with a parity test against llama.cpp
  (`cargo test -p reference --release --test dflash`), `examples/dflash_taps`, `examples/dflash_replay`
  and `tools/dflash-project.py`.

## 0.1.0 (2026-12-10)

The first version meant to be installed by others (section U of `TODO.md`, after issue #1).

- The benchmark runs from a clone: the prompt files of the protocol are in `bench/workloads/`.
  `bench-endpoint --no-warmup` no longer reads the warm-up prompt, the runner defaults to the server's
  port 8090 and has `--help`.
- The model is found in `./models/`, `~/.local/share/amd-engine/` or `~/Downloads/`, or named with
  `--model FILE` / `AMD_ENGINE_MODEL`. No path of the development machine is left in the server, the
  tools or the tests.
- `amd-engine-server --help` and `--version`; an unknown option is refused instead of ignored.
- `--device INDEX|NAME` and `--list-devices`; missing Vulkan extensions are named in the error.
- A model file of another quantisation is refused when it is opened; `amd-engine info` and `/v1/models`
  say which revision of the MTP block a file carries.
- `--ctx 16384` and `--ctx 32768` (not measured yet).
- `cargo test --workspace` passes without the model files.
- `LICENSE` and `THIRD-PARTY-NOTICES.md`.
