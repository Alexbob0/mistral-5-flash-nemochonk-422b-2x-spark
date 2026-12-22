#!/usr/bin/env bash
# Run from a dedicated service account or container on each host.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./local.env
[[ $RANK =~ ^[01]$ && $HEAD_IP != 192.0.2.1 ]] || { echo "Set RANK and HEAD_IP" >&2; exit 1; }
python3 -c 'import ipaddress,sys; ipaddress.IPv4Address(sys.argv[1])' "$HEAD_IP"
: "${MTP_DIR:?Set the local MTP directory}" "${FLASH_DIR:?Set the local hybrid config directory}"
: "${FLASH_BUILD:?Set the 1.1 build directory}"
case "${1:-run}" in
  prepare) exec python3 -B recipe/prepare.py "$MODEL_DIR" "$RANK" "$MTP_DIR" "${TTGAI_DIR:?Set the TTGAI directory}" "$FLASH_DIR" ;;
  check|run) ;;
  *) echo 'Usage: bash recipe/run.sh [prepare|check|run]' >&2; exit 2 ;;
esac
test -r "$MTP_DIR/mtp-masks.safetensors"
test -x "$FLASH_BUILD/mistral5-server-tp2.dual"
test -r "$FLASH_BUILD/AllOpt.cubin"
report=$("$FLASH_BUILD/check-manifest" "$FLASH_DIR" "$FLASH_DIR/manifest.json" "$RANK" 2>&1) || { echo "$report" >&2; exit 1; }
echo "$report"
[[ "$report" == *'MTP compatible=true'* ]] || exit 1
[[ ${1:-run} != check ]] || exit 0
awk '/MemAvailable/ {ok=($2 >= 115*1048576)} END {exit !ok}' /proc/meminfo || { echo 'Need 115 GiB available per host for this profile' >&2; exit 1; }
export NCCL_SOCKET_IFNAME NCCL_IB_HCA NCCL_IB_GID_INDEX
export NCCL_IB_DISABLE=0 NCCL_DEBUG=WARN TF_ROCE_HCA="$NCCL_IB_HCA" TF_ROCE_GID_INDEX="$NCCL_IB_GID_INDEX"
export TF_M5_ROCE=1 TF_M5_PREFILL_CHUNK=12256
export TF_M5_EXACT_PROMPT=1 TF_M5_FUSED_ROLLBACK=1 TF_M5_DRAFT_CONFIRM=0
export TF_M5_SHORT_DECODE=1 TF_M5_EXL3_PREFILL=1 TF_M5_EXL3_PREFILL_MIN_B=256
export TF_M5_MOE_PREFILL=64 TF_M5_REBALANCE=1 TF_M5_B1_CACHE=1
export TF_M5_DSA_NQ=4 TF_M5_DSA_TILE=64 TF_M5_DSA_SPLIT=1
export TF_M5_SHORTCUT_OVERLAP=3 TF_M5_MQA_PRODUCERS=0 TF_M5_ROUTE_TRACE=0
export TF_M5_MOE_MXFP8=1 TF_M5_WIDE_BF16=1 TF_M5_DSA_TC_FP8=1
export TF_M5_B1_UNROT=2 TF_M5_B1_FUSED_ACT=1 TF_M5_B1_FUSED_AMAX=1 TF_M5_B1_AUTOTUNE=1
export TF_M5_MQA_F16=1 TF_M5_GDP_FUSED=1 TF_M5_GDP_WY=1 TF_M5_AR_FP8=1
export TF_M5_AR2_OVERLAP=0 TF_M5_STREAM_PRIO=1 TF_M5_PROFILE_PREFILL=0
export TF_M5_SPEED_POLICY=0 TF_M5_LAB=0 TF_M5_MOE_ORDERED_ALL=1 TF_M5_PREFILL_LATENCY=1
export TF_M5_PREFILL_SLICE_ACTIVE=2048 TF_M5_SHARED_KV=0 TF_M5_KV_SHARD=1 TF_M5_PREFILL_STAGE=1
export TF_M5_GROUP_KV=1 TF_M5_EXPERT_PIPELINE=2 TF_M5_ADAPTIVE_SHARED=0 TF_M5_PROJECTION_CACHE_MIB=5120
export TF_M5_SHARED_MTP_DEPTH=4 TF_M5_DYNAMIC_DEPTH=1 TF_M5_IDLE_CACHE=1 TF_M5_TAIL_GUARD=4 TF_M5_SSE_PING_SECONDS=15 TF_M5_MTP_CONF=0.36
export TF_M5_SESSION_MAX_GIB=8 TF_M5_TAIL_POINTS=3 TF_M5_NVME_ASYNC=1
unset TF_M5_SESSION_DIR
if [[ -n ${FLASH_SESSIONS:-} ]]; then
    umask 077
    export TF_M5_SESSION_DIR="$FLASH_SESSIONS/rank$RANK"
    mkdir -p "$TF_M5_SESSION_DIR"
    [[ -O "$TF_M5_SESSION_DIR" && $(stat -c %a "$TF_M5_SESSION_DIR") == 700 && ${#TF_M5_SESSION_DIR} -lt 440 ]] || exit 1
fi
exec "$FLASH_BUILD/mistral5-server-tp2.dual" "$FLASH_DIR" "$FLASH_BUILD/AllOpt.cubin" 8080 524288 4 \
  --tp 2 --rank "$RANK" --peer "$HEAD_IP:29500" --tp-backend nccl \
  --manifest "$FLASH_DIR/manifest.json" --k3-masks "$MTP_DIR/mtp-masks.safetensors"
