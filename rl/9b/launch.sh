#!/usr/bin/env bash
set -euo pipefail
export RAY_enable_open_telemetry=0
export ROLLOUT_N="${ROLLOUT_N:-8}"
export XV_IGPO_ENABLE=1
export XV_IGPO_TURN_FILTER=note_only
export XV_IGPO_NOTE_GATE=seen
export XV_IGPO_IG_CREDIT=return
export ACTOR_MODEL_DTYPE="${ACTOR_MODEL_DTYPE:-fp32}"
export XV_IGPO_TF_PREFIX=$'</think>\n\n<answer>\n'
export SAVE_FREQ="${SAVE_FREQ:-3}"
export MAX_CKPT_KEEP="${MAX_CKPT_KEEP:-3}"
export TEST_FREQ="${TEST_FREQ:-10}"
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
mkdir -p outputs/logs
export VERL_FILE_LOGGER_PATH="${VERL_FILE_LOGGER_PATH:-outputs/logs/videoseeker_9b_$(date +%Y%m%d_%H%M%S).jsonl}"
exec bash rl/9b/train.sh "$@"
