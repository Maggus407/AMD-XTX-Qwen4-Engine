# Contributing

This engine runs one model on one card and is developed on a single machine, so the most useful
reports are the ones from other machines.

## Reporting a problem

Please include:

- the output of `amd-engine-server --list-devices` and `amd-engine info`,
- kernel and Mesa version, and the distribution,
- the command and the complete message; for a failed load, the VRAM in use before it
  (`cat /sys/class/drm/card*/device/mem_info_vram_used`),
- after a GPU reset or hang: the amdgpu lines of `journalctl -k`. Do not repeat the run to see whether
  it happens again; a reset closes the desktop session.

For a benchmark result, attach the `bench/results/endpoint-*.jsonl` the runner wrote: its first line
records the commit, the model files' hashes, the driver and the card's state.

## Changes

- `./check.sh` must pass: file length (`tools/lint-lines.sh`), `cargo fmt`, clippy without warnings,
  and the tests that need no GPU.
- A kernel change is not an improvement until its output matches the CPU reference
  (`crates/reference`) and, if it changes a number format, passes the logit gate
  (`cargo run -p engine --release --example q91b`). Both need the model and a free card; say in the
  pull request which tests you ran and on which card.
- Every risky change gets a switch and keeps the plain path.
- Out of scope: other models, other quantisations, other GPU generations or vendors.
- Reuse of code: llama.cpp (MIT) with attribution in `THIRD-PARTY-NOTICES.md`; nothing from projects
  under a copyleft licence.
