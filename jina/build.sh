#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cmake -S . -B build-jina -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
    -DLLAMA_CURL=OFF -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF -DBUILD_SHARED_LIBS=ON
cmake --build build-jina --parallel "${JOBS:-4}" --target llama
g++ -std=c++17 -O3 -shared -fPIC jina/jina.cpp -Iinclude -Iggml/include \
    -Lbuild-jina/src -lllama -o jina/libjina.so
