#!/usr/bin/env bash
set -euo pipefail
export RAY_enable_open_telemetry=0
export ROLLOUT_N="${ROLLOUT_N:-8}"
export XV_IGPO_ENABLE=1
export XV_IGPO_TURN_FILTER=note_only
export XV_IGPO_NOTE_GATE=seen
export XV_IGPO_IG_CREDIT=return
export ACTOR_MODEL_DTYPE="${ACTOR_MODEL_DTYPE:-bfloat16}"
export XV_IGPO_TF_PREFIX=$'</think>\n\n<answer>\n'
export SAVE_FREQ="${SAVE_FREQ:-3}"
export MAX_CKPT_KEEP="${MAX_CKPT_KEEP:-2}"
export TEST_FREQ="${TEST_FREQ:-10}"
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
mkdir -p outputs/logs
export VERL_FILE_LOGGER_PATH="${VERL_FILE_LOGGER_PATH:-outputs/logs/videoseeker_35b_$(date +%Y%m%d_%H%M%S).jsonl}"
export GEN_TP="${GEN_TP:-1}"
export ROLLOUT_GPU_MEM="${ROLLOUT_GPU_MEM:-0.55}"
exec bash rl/35b/train.sh \
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
    actor_rollout_ref.actor.entropy_checkpointing=True \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.moe_runner_backend="${SGL_MOE_BACKEND:-triton}" \
    actor_rollout_ref.actor.optim.optimizer_impl=torchao.optim \
    actor_rollout_ref.actor.optim.optimizer=_AdamW \
    'actor_rollout_ref.actor.optim.override_optimizer_config={bf16_stochastic_round:true}' \
    "$@"
