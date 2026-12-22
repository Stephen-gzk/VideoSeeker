#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
case "${1:-9b}" in
  9b) name=VideoSeeker-9B ;;
  35b) name=VideoSeeker-35B-A3B ;;
  *) echo 'Usage: bash scripts/download_models.sh 9b|35b' >&2; exit 2 ;;
esac
hf download "Stephengzk/$name" --local-dir "models/$name"
