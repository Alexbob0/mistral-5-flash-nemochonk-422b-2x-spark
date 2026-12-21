#!/bin/bash
set -euo pipefail
out=$(realpath -m "${1:?Pass an output executable path}")
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -f "$tmp/scales.o" && rmdir "$tmp"' EXIT
cc -O3 -c scales.c -o "$tmp/scales.o"
nvcc -std=c++17 -gencode arch=compute_121a,code=sm_121a -O3 gpu.cu "$tmp/scales.o" -lcuda -o "$out"
