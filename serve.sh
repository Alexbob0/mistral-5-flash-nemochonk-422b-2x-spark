#!/usr/bin/env bash
# Run in the foreground on both hosts. No Docker or privileged FUSE mount is required.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
[[ -f local.env ]] || { echo "Copy local.env.example to local.env first." >&2; exit 1; }
source ./local.env
[[ $RANK =~ ^[01]$ && $HEAD_IP != 192.0.2.1 ]] || { echo "Set RANK and HEAD_IP" >&2; exit 1; }
python3 -c 'import ipaddress,sys; ipaddress.IPv4Address(sys.argv[1])' "$HEAD_IP"
export NCCL_SOCKET_IFNAME NCCL_IB_HCA NCCL_IB_GID_INDEX
export NCCL_IB_DISABLE=0 NCCL_DEBUG=WARN TF_ROCE_HCA="$NCCL_IB_HCA" TF_ROCE_GID_INDEX="$NCCL_IB_GID_INDEX"
export TF_M5_ROCE=1 TF_M5_INTERLEAVE=1 TF_M5_PREFILL_CHUNK=12288
export TF_M5_EXACT_PROMPT=1 TF_M5_FUSED_ROLLBACK=1 TF_M5_DRAFT_CONFIRM=0
export TF_M5_SHORT_DECODE=1 TF_M5_EXL3_PREFILL=1 TF_M5_EXL3_PREFILL_MIN_B=256
export TF_M5_MOE_PREFILL=64 TF_M5_REBALANCE=1 TF_M5_B1_CACHE=1
export TF_M5_DSA_NQ=4 TF_M5_DSA_TILE=64 TF_M5_DSA_SPLIT=1
export TF_M5_SHORTCUT_OVERLAP=0 TF_M5_MQA_PRODUCERS=0 TF_M5_ROUTE_TRACE=0
args=(--no-mtp)
extra=()
manifest="manifests/rank$RANK.json"
if [[ -n ${MTP_DIR:-} ]]; then
  args=(--k3-masks "$MTP_DIR/mtp-masks.safetensors")
  extra=(--mtp-dir "$MTP_DIR")
  manifest="manifests/rank$RANK-mtp.json"
fi
case "${1:-run}" in
  download) exec python3 tools/prepare.py "$MODEL_DIR" "$RANK" --download --full "${extra[@]}" ;;
  check|run) ;;
  *) echo 'Usage: ./serve.sh [download|check|run]' >&2; exit 2 ;;
esac
python3 tools/prepare.py "$MODEL_DIR" "$RANK" "${extra[@]}"
"$BUILD_DIR/check-manifest" "$MODEL_DIR" "$manifest" "$RANK"
[[ ${1:-run} != check ]] || exit 0
exec "$BUILD_DIR/mistral5-server-tp2" "$MODEL_DIR" "$BUILD_DIR/AllOpt.cubin" 8888 262144 2 \
  --tp 2 --rank "$RANK" --peer "$HEAD_IP:29500" --tp-backend nccl --manifest "$manifest" "${args[@]}"
