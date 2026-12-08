#!/bin/sh
# Builds tensor-dump against the CPU reference build of llama.cpp in ~/llama.cpp-qwen4/build-ref (read-only use).
set -e
L="$HOME/llama.cpp-qwen4"
cd "$(dirname "$0")"
clang++ -O2 -std=c++17 -Wno-deprecated-declarations \
  -I"$L/include" -I"$L/ggml/include" tensor-dump.cpp \
  -L"$L/build-ref/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$L/build-ref/bin" \
  -o tensor-dump
clang++ -O2 -std=c++17 -Wno-deprecated-declarations \
  -I"$L/include" -I"$L/ggml/include" mtp-dump.cpp \
  -L"$L/build-ref/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$L/build-ref/bin" \
  -o mtp-dump
# the same tool against the Vulkan build (the server's libraries, read-only use): logits of the GPU backend
clang++ -O2 -std=c++17 -Wno-deprecated-declarations \
  -I"$L/include" -I"$L/ggml/include" tensor-dump.cpp \
  -L"$L/build/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$L/build/bin" \
  -o tensor-dump-vk
echo built "$(pwd)/tensor-dump" "$(pwd)/mtp-dump"
