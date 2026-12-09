#!/usr/bin/env bash
# Build matched control and experimental ICDs, then compile the production shader with the DRM shim.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
source_tree=${1:?usage: build.sh MESA_GIT_CHECKOUT [NEW_OUTPUT_DIRECTORY]}
commit=5734e2284c924eb0f15fbf29d38d753f5f87905a
mkdir -p "$root/target"
if [[ $# -ge 2 ]]; then
    mkdir "$2"
    out=$(cd "$2" && pwd)
else
    out=$(mktemp -d "$root/target/iq4-build.XXXXXX")
fi
mkdir "$out/mesa"
echo "Building the experiment in $out"
git -C "$source_tree" archive "$commit" | tar -xf - -C "$out/mesa"
meson setup "$out/build" "$out/mesa" --buildtype=release -Dvulkan-drivers=amd -Dgallium-drivers= \
    -Dplatforms= -Dllvm=disabled -Dglx=disabled -Degl=disabled -Dgbm=disabled -Dgles1=disabled \
    -Dgles2=disabled -Dopengl=false -Dvideo-codecs= -Dvalgrind=disabled -Dlibunwind=disabled \
    -Dvulkan-layers= -Dtools=drm-shim > "$out/setup.log" 2>&1
radv=src/amd/vulkan/libvulkan_radeon.so
manifest=src/amd/vulkan/radeon_devenv_icd.x86_64.json
shim=src/amd/drm-shim/libamdgpu_noop_drm_shim.so
ninja -C "$out/build" -j"${BUILD_JOBS:-8}" "$radv" "$manifest" "$shim" > "$out/build.log" 2>&1
cp "$out/build/$radv" "$out/base.so"
(cd "$out/mesa" && patch -p1 < "$here/mesa.patch")
ninja -C "$out/build" -j"${BUILD_JOBS:-8}" "$radv" > "$out/byte-relink.log" 2>&1
cp "$out/build/$radv" "$out/byte.so"
(cd "$out/mesa" && patch -p1 < "$here/fp16.patch")
ninja -C "$out/build" -j"${BUILD_JOBS:-8}" "$radv" > "$out/fp16-relink.log" 2>&1
python3 - "$out" "$manifest" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
original = json.loads((out / 'build' / sys.argv[2]).read_text())
for which, lib in [('baseline', out / 'base.so'), ('byte', out / 'byte.so'), ('candidate', original['ICD']['library_path'])]:
    manifest = {**original, 'ICD': {**original['ICD'], 'library_path': str(lib)}}
    (out / f'{which}.json').write_text(json.dumps(manifest, indent=2) + '\n')
PY
cd "$root"
cargo build --release --offline -p gpu --example shaderstats
glslangValidator --target-env vulkan1.3 -V -Ikernels/inc kernels/gemm_exps_iq4_xs.comp -o "$out/main.spv"
glslangValidator --target-env vulkan1.3 -V -Ikernels/inc kernels/gemm_exp_iq4_xs.comp -o "$out/sibling.spv"
for arm in baseline byte candidate; do
    compile=(env LD_PRELOAD="$out/build/$shim" AMDGPU_GPU_ID=navi31 RADV_FORCE_FAMILY=navi31 NODEVICE_SELECT=1
        VK_DRIVER_FILES="$out/$arm.json" MESA_SHADER_CACHE_DISABLE=true RADV_IQ4_REPORT=1 RADV_DEBUG=shaders,shaderstats,nocache
        "${CARGO_TARGET_DIR:-target}/release/examples/shaderstats")
    "${compile[@]}" "$out/main.spv" 32 > "$out/$arm.log" 2>&1
    "${compile[@]}" "$out/sibling.spv" 32 > "$out/$arm-sibling.log" 2>&1
done
grep -Fxq 'iq4-prefill: rewrote the prefill lookup' "$out/candidate.log"
cmp "$out/baseline-sibling.log" "$out/byte-sibling.log"
cmp "$out/baseline-sibling.log" "$out/candidate-sibling.log"
python3 "$here/verify_tiles.py" "$out"
