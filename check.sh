#!/bin/sh
# File length, fmt, clippy, tests for the workspace (spike/ is excluded and throw-away).
set -e
cd "$(dirname "$0")"
tools/lint-lines.sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release "$@"
