#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -e jina.gguf ]]; then echo "jina.gguf already exists" >&2; exit 1; fi
cmake --build build --parallel "${JOBS:-4}" --target jina-convert
(cd weights && sha256sum -c ../jina/sums)
build/bin/jina-convert jina.gguf.tmp
sed 's/  jina.gguf$/  jina.gguf.tmp/' jina/SHA256SUMS | sha256sum -c -
mv jina.gguf.tmp jina.gguf
