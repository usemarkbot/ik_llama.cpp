#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec build/bin/llama-server -m "${JINA_MODEL:-jina.gguf}" -ngl 0 -fa off \
    -c 4096 -b 256 -ub 256 -t "${JINA_THREADS:-12}" -np 1 \
    --host 127.0.0.1 --port "${JINA_PORT:-8098}" --alias jina-decision-v1-nvfp4-ik
