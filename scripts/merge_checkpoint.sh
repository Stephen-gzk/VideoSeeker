#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
size="${1:?9b or 35b}"; step="${2:?training step}"
export PYTHONPATH="rl/$size/verl_igpo:rl/third_party:${PYTHONPATH:-}"
python -m verl.model_merger merge --backend fsdp \
    --local_dir "outputs/rl/videoseeker_${size}/global_step_${step}/actor" \
    --target_dir "models/videoseeker-${size}-step${step}"
