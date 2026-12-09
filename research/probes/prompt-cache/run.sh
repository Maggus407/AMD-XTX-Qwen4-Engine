#!/usr/bin/env bash
# Compare the server's cached and uncached preparation paths in an isolated source tree.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
mkdir -p "$root/target"
out=$(mktemp -d "$root/target/prompt-replay.XXXXXX")
echo "Writing CPU replay to $out" >&2
git -C "$root" ls-files -z --cached --others --exclude-standard -- \
    Cargo.toml Cargo.lock rust-toolchain.toml crates kernels data/draft_vocab.u32 |
    tar -C "$root" --null -T - -cf - | tar xf - -C "$out"
mkdir -p "$out/crates/server/examples"
cp "$here/replay.rs" "$out/crates/server/examples/prompt_replay.rs"
cargo run --manifest-path "$out/Cargo.toml" --target-dir "$root/target/prompt-replay-build" \
    --release --offline -p server --example prompt_replay -- "$root/bench/workloads" | tee "$out/results.tsv"
