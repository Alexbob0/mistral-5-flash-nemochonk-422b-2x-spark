#!/bin/bash
# Compile in a fresh directory, without modifying the running service or its manifests.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=$(mktemp -d "$PWD/replay-q26.XXXXXXXX")
echo "Build directory $dest"
export CUDA_VISIBLE_DEVICES="" TF_M5_ROCE=0
export ZIG_GLOBAL_CACHE_DIR="$dest/global" ZIG_LOCAL_CACHE_DIR="$dest/cache"
zigbin=${ZIG:-zig}
if [[ ! -x "$zigbin" ]];then zigbin=$(command -v zig);fi
"$zigbin" version
Z="$PWD/q26/src/src/families/mistral5"
T="$PWD/q26/src/src/core/tokenizer/tekken.zig"
K="src/kernels/cuda"
for f in sibling chat workspace retire server verified_copy scheduler cuda_prefix astra config mistral5 tp_plan cuda_mtp proof; do
 nice -n 19 "$zigbin" test -j1 -lc --dep tekken -Mroot="$Z/$f.zig" -Mtekken="$T"
done
if [[ ${1:-all} == test ]];then exit 0;fi
nice -n 19 "$zigbin" build-exe -j1 -O ReleaseFast -lc --dep tekken -Mroot="$Z/server.zig" -Mtekken="$T" -femit-bin="$dest/mistral5-server-tp2.dual"
nice -n 19 "$zigbin" build-exe -j1 -O ReleaseFast -lc --dep tekken -Mroot="$Z/check_manifest.zig" -Mtekken="$T" -femit-bin="$dest/check-manifest"
install -m 755 q26/launcher "$dest/mistral5-server-tp2"
cd q26
nice -n 19 nvcc -arch=sm_121a -O3 --use_fast_math -Xptxas=-v -DTF_M5_MQA_PAD -DTF_M5_DSA_SINGLE_PASS -DTF_M5_L2=4 -DTF_M5_GDP_SKIP_LAST -DTF_M5_TOPP_EARLY -cubin "$K/mistral5_ops.cu" -o "$dest/AllOpt.cubin" >"$dest/ptxas.log" 2>&1 || { tail -30 "$dest/ptxas.log"; exit 1; }
sha256sum "$dest"/{AllOpt.cubin,mistral5-server-tp2,mistral5-server-tp2.dual}
