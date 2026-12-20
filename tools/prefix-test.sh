#!/usr/bin/env bash
# CPU simulation using the actual Tekken tokenizer from the public checkpoint.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
engine=${ENGINE:-p24}
[[ "$engine" == p24 || "$engine" == p25 ]] || exit 2
cd "${1:?Pass the directory containing tekken.json}"
test -s tekken.json
export CUDA_VISIBLE_DEVICES="" TF_M5_ROCE=0
nice -n 19 "${ZIG:-zig}" test -j1 -lc --dep tekken -Mroot="$root/$engine/prefix_probe.zig" \
  -Mtekken="$root/$engine/src/src/core/tokenizer/tekken.zig"
