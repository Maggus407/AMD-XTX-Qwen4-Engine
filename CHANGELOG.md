# Changelog

Measurements and the history of every subsystem are in `TODO.md` and `TODO-history.md`; this file lists
what changes for someone who uses the engine.

## Unreleased

- Prefill attention reads the K/V cells of two adjacent prompt positions in one product
  (`pf_pair_union`, `pf_attn_pair`): cold prefill about 7 % faster (4,874 → 5,199–5,244 prompt tok/s on a
  19.5K prompt, 4,676 → 5,024–5,031 on a 128K prompt). Queries, cells and weights enter these products as
  single f16. `PF_ATTN_PAIR=0` restores the previous kernel.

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
