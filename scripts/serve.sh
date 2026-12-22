#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
case "${1:-9b}" in
  9b) name=VideoSeeker-9B; default_tp=1 ;;
  35b) name=VideoSeeker-35B-A3B; default_tp=2 ;;
  *) echo 'Usage: bash scripts/serve.sh 9b|35b' >&2; exit 2 ;;
esac
shift || true
vllm serve "models/$name" \
    --served-model-name "$name" \
    --host 127.0.0.1 --port "${PORT:-8600}" \
    --tensor-parallel-size "${TP:-$default_tp}" \
    --dtype bfloat16 \
    "$@"
