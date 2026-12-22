#!/usr/bin/env bash
# Run only in the same private namespace as the head engine.
set -euo pipefail
umask 077
action=${1:-checkpoint}
case "$action" in
  checkpoint|resume) ;;
  *) exit 64 ;;
esac
gate="/tmp/q60-$action.once"
(set -C; : >"$gate")
trap 'rm -f -- "$gate"' EXIT
curl -fsS --max-time 120 -X POST -d '' "http://127.0.0.1:8080/internal/$action"
echo
