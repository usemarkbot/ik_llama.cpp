#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
fetch() {
    local url="$1" path="$2"
    if [[ ! -f "$path" ]]; then
        curl -fL --retry 5 -C - "$url" -o "$path.part"
        mv "$path.part" "$path"
    fi
}
case "${1:-model}" in
model)
    hub=https://huggingface.co/usemarkbot/jina-decision-v1-NVFP4-GGUF/resolve/main
    while read -r hash file; do fetch "$hub/$file" "$file"; done < jina/SHA256SUMS
    sha256sum -c jina/SHA256SUMS
    ;;
source)
    mkdir -p weights
    hub=https://huggingface.co/jinaai/jina-decision-v1-nvfp4/resolve/61504911ac405c3767a2c797e71de1363280682c
    for file in $(awk '{print $2}' jina/sums); do
        fetch "$hub/$file" "weights/$file"
    done
    (cd weights && sha256sum -c ../jina/sums)
    ;;
*) echo "Usage: $0 [model|source]" >&2; exit 2 ;;
esac
