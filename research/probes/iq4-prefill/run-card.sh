#!/usr/bin/env bash
# Run only in a reserved card window. Each test opens the physical GPU with a process-local ICD.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
drivers=$(realpath "${1:?usage: run-card.sh MATCHED_DRIVER_DIRECTORY [ABBA|BAAB]}")
case "${2:-ABBA}" in
    ABBA) runs=(1-baseline 2-candidate 3-candidate 4-baseline) ;;
    BAAB) runs=(1-candidate 2-baseline 3-baseline 4-candidate) ;;
    *) echo "Use ABBA or BAAB for the timing order." >&2; exit 2 ;;
esac
cd "$root"

ready() {
    local dev=/sys/class/drm/card1/device
    [[ -c /dev/dri/renderD128 && $(<"$dev/device") == 0x744c ]] || {
        echo "Physical Navi31 render node is unavailable." >&2; return 1;
    }
    # Driver teardown can release the previous test's allocations after its process exits.
    # Start only after two consecutive low readings, and give up if the card stays occupied.
    local idle=0 poll
    for ((poll=0; poll<30; poll++)); do
        if (( $(<"$dev/mem_info_vram_used") <= 3 * 1024**3 )); then
            idle=$((idle + 1))
            if (( idle >= 2 )); then return 0; fi
        else
            idle=0
        fi
        sleep 1
    done
    echo "VRAM is occupied. Ending this run." >&2; return 1
}
ready
for arm in baseline candidate; do
    test -s "$drivers/$arm.json"
done
out=$(mktemp -d "$root/target/iq4-card-XXXXXX")
echo "Recording card run in $out"
git rev-parse HEAD > "$out/engine-commit"
cargo test --release --offline -p engine --test prefill --no-run --message-format=json > "$out/test-build.jsonl"
# Snapshot the binary so a concurrent Cargo rebuild cannot switch the test between arms.
python3 - "$out" "$drivers/main.spv" <<'PY'
import json, mmap, shutil, sys
from pathlib import Path
out = Path(sys.argv[1])
events = map(json.loads, (out / 'test-build.jsonl').read_text().splitlines())
exe, = [e['executable'] for e in events if e.get('target', {}).get('name') == 'prefill' and e.get('executable')]
snapshot = shutil.copy2(exe, out / 'prefill-test')
with open(snapshot, 'rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as program:
    if program.find(Path(sys.argv[2]).read_bytes()) < 0:
        sys.exit('This engine test does not contain the measured SPIR-V.')
PY
sha256sum "$out/prefill-test" "$drivers/base.so" "$drivers/build/src/amd/vulkan/libvulkan_radeon.so" > "$out/sha256"
run_test() {
    local arm=$1 test_name=$2
    shift 2
    ready
    env -i HOME="$HOME" USER="$USER" PATH="$PATH" XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}" \
        VK_DRIVER_FILES="$drivers/$arm.json" NODEVICE_SELECT=1 MESA_SHADER_CACHE_DISABLE=true RADV_DEBUG=nocache \
        KV_Q8=1 "$@" timeout 8m "$out/prefill-test" "$test_name" --ignored --exact --nocapture
}

for arm in baseline candidate; do
    label="$(basename "$out")-$arm"
    dump="refs/q91b/text/$label.text-deep"
    test ! -e "$dump"
    echo "Checking $arm logits"
    run_test "$arm" vs_llama_dump RADV_IQ4_REPORT=1 Q91B_SETS=text-deep Q91B_ENGINE_LABEL="$label" > "$out/$arm-parity.log" 2>&1
    mv "$dump" "$out/$arm-logits"
    test "$(<"$out/$arm-logits/from")" = 2560
    # TDMP header plus 512 rows of 248320 single-precision logits.
    test "$(stat -c %s "$out/$arm-logits/logits.bin")" = 508559408
done
grep -Fxq 'iq4-prefill: rewrote the prefill lookup' "$out/candidate-parity.log" || {
    echo "The physical GPU compiler did not report applying the rewrite." >&2; exit 1;
}
cmp "$out/baseline-logits/logits.bin" "$out/candidate-logits/logits.bin"
echo "512 full logit vectors matched byte for byte."

for run in "${runs[@]}"; do
    echo "Profiling $run"
    run_test "${run#*-}" prefill_profile PF_CTX=131072 PF_N=1024 PF_MTP=1 PF_PROMPT=bench/workloads/long128k.txt \
        PF_SAMPLE_AT=0,1024,2048,3072,4096,5120 PF_OUT="$out/$run.jsonl" > "$out/$run.log" 2>&1
done
python3 "$here/summarize.py" "$out" | tee "$out/timings.txt"
