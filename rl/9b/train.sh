#!/usr/bin/env bash
set -euo pipefail

XV_RL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$XV_RL_DIR/../.." && pwd)"
cd "$REPO_ROOT"
LAB_DIR="rl/9b"
XV_RL_DIR="$LAB_DIR"
XV_RL_ORIG="data/rl"
VERL_DIR="${VERL_DIR:-$LAB_DIR/verl_igpo}"
export PYTHONPATH="$REPO_ROOT/rl/third_party:$VERL_DIR:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
# JIT caches on local disk (KFS D-state waits otherwise; see v4 script notes)
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-.cache/triton}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-.cache/inductor}
export FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-.cache/flashinfer}
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE"
export SGL_ENABLE_JIT_DEEPGEMM=${SGL_ENABLE_JIT_DEEPGEMM:-0}
export SGLANG_MM_SKIP_COMPUTE_HASH=${SGLANG_MM_SKIP_COMPUTE_HASH:-1}
export NCCL_IB_TIMEOUT=${NCCL_IB_TIMEOUT:-200}
export NCCL_IB_RETRY_CNT=${NCCL_IB_RETRY_CNT:-20}

# ==================== user-adjustable ====================
MODEL_PATH="${MODEL_PATH:-models/sft-9b}"
TRAIN_FILE="${TRAIN_FILE:-$XV_RL_ORIG/train.parquet}"
VAL_FILE="${VAL_FILE:-$XV_RL_ORIG/val.parquet}"
PROJECT_NAME="${PROJECT_NAME:-cross_video_rl}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-videoseeker_9b}"

NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_PORT=${MASTER_PORT:-6379}
# IGPO computes IG inside the trainer (no external scorer) -> all 8 GPUs train
N_GPUS=${N_GPUS:-8}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}

TRAIN_BS=${TRAIN_BS:-32}          # IGPO paper: batch 32 prompts
ROLLOUT_N=${ROLLOUT_N:-16}        # IGPO paper: group size 16
LR=${LR:-1e-6}
ACTOR_MODEL_DTYPE=${ACTOR_MODEL_DTYPE:-fp32}   # FSDP master weights; bf16 rounds away lr=1e-6 AdamW updates
GEN_TP=${GEN_TP:-1}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
SAVE_FREQ=${SAVE_FREQ:-5}
TEST_FREQ=${TEST_FREQ:-10}
LOGGER="${LOGGER:-['console','file']}"   # file backend: metrics survive stdout pipe loss

MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-12288}
MAX_RESP_LEN=${MAX_RESP_LEN:-16384}
MAX_MODEL_LEN=$((MAX_PROMPT_LEN + MAX_RESP_LEN))
EXTRA_SMOKE_ARGS=()

# LLM judge for open_ended/llm_judge samples
export XV_JUDGE_URLS="${XV_JUDGE_URLS:-http://127.0.0.1:8000/v1/chat/completions}"
export XV_JUDGE_MODEL="${XV_JUDGE_MODEL:-Qwen3.8-27B}"

# ==================== IGPO ====================
export XV_IGPO_ENABLE="${XV_IGPO_ENABLE:-1}"
export XV_IGPO_IG_TYPE="${XV_IGPO_IG_TYPE:-log_prob_diff}"     # paper train.sh choice
export XV_IGPO_NORM_MODE="${XV_IGPO_NORM_MODE:-separate}"      # paper: separate z-norm
export XV_IGPO_GAMMA="${XV_IGPO_GAMMA:-1.0}"
export XV_IGPO_TURN_FILTER="${XV_IGPO_TURN_FILTER:-all}"       # all | note_only
export XV_IGPO_NOTE_SCALE="${XV_IGPO_NOTE_SCALE:-1.0}"
export XV_IGPO_NOTE_GATE="${XV_IGPO_NOTE_GATE:-seen}"          # anti "bet-the-answer" hack
export XV_IGPO_GATE_SEEN_THR="${XV_IGPO_GATE_SEEN_THR:-0.8}"
export XV_IGPO_GATE_RANGE="${XV_IGPO_GATE_RANGE:-all}"         # all | endpoints (how a cited range Fa-Fb is checked)
export XV_IGPO_IG_WEIGHT="${XV_IGPO_IG_WEIGHT:-1.0}"
export XV_IGPO_F1_WEIGHT="${XV_IGPO_F1_WEIGHT:-1.0}"
export XV_IGPO_CHUNK="${XV_IGPO_CHUNK:-64}"
export XV_IGPO_MAX_TF_LEN="${XV_IGPO_MAX_TF_LEN:-29696}"       # max_model_len + 1k slack
# ==============================================

AGENT_WORKERS=${AGENT_WORKERS:-$((8 * NNODES))}
export XV_MAX_CONCURRENT=${XV_MAX_CONCURRENT:-7}
REWARD_WORKERS=${REWARD_WORKERS:-8}
DATALOADER_WORKERS=${DATALOADER_WORKERS:-4}
TQ_STORAGE_UNITS=${TQ_STORAGE_UNITS:-8}

if [ "${XV_SMOKE:-0}" = "1" ]; then
    echo ">>> SMOKE MODE: 2 GPUs, smoke.parquet, tiny batches"
    N_GPUS=${SMOKE_N_GPUS:-2}
    export CUDA_VISIBLE_DEVICES=${SMOKE_CVD:-0,1}
    TRAIN_FILE="$XV_RL_ORIG/smoke.parquet"
    VAL_FILE="$XV_RL_ORIG/smoke_val.parquet"
    TRAIN_BS=${SMOKE_BS:-2}   # >=2 prompts: 1-row-per-worker shards trip a latent TQ nested ragged-dim bug
    ROLLOUT_N=${SMOKE_N:-2}
    GEN_TP=2
    TOTAL_EPOCHS=1
    ROLLOUT_GPU_MEM=0.30
    TQ_STORAGE_UNITS=1
    EXTRA_SMOKE_ARGS=(
        actor_rollout_ref.rollout.enforce_eager=True
        actor_rollout_ref.rollout.max_num_seqs=4
        actor_rollout_ref.rollout.max_num_batched_tokens=16384
    )
    SAVE_FREQ=-1
    TEST_FREQ=-1
    EXPERIMENT_NAME="${EXPERIMENT_NAME}_smoke"
    AGENT_WORKERS=1
    REWARD_WORKERS=1
    DATALOADER_WORKERS=0
fi

CKPT_DIR="${CKPT_DIR:-outputs/rl/$EXPERIMENT_NAME}"
LOG_DIR="outputs/logs"
ROLLOUT_DUMP_DIR="outputs/rollouts/$EXPERIMENT_NAME"
mkdir -p "$LOG_DIR" "$ROLLOUT_DUMP_DIR/train" "$ROLLOUT_DUMP_DIR/validation"
mkdir -p outputs/logs
TS=$(date +%Y%m%d_%H%M%S)

# ==================== train ====================
RAY_NUM_CPUS=${RAY_NUM_CPUS:-64}
OBJ_STORE_BYTES=${OBJ_STORE_BYTES:-2000000000}
export RAY_memory_monitor_refresh_ms=${RAY_memory_monitor_refresh_ms:-0}
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2}
export MALLOC_MMAP_THRESHOLD_=${MALLOC_MMAP_THRESHOLD_:-131072}
export MALLOC_TRIM_THRESHOLD_=${MALLOC_TRIM_THRESHOLD_:-131072}

python3 -m verl.trainer.main_ppo \
    ray_kwargs.ray_init.num_cpus=$RAY_NUM_CPUS \
    +ray_kwargs.ray_init.object_store_memory=$OBJ_STORE_BYTES \
    algorithm.adv_estimator=igpo \
    algorithm.use_kl_in_reward=False \
    data.train_files="$TRAIN_FILE" \
    data.val_files="$VAL_FILE" \
    data.train_batch_size=$TRAIN_BS \
    data.max_prompt_length=$MAX_PROMPT_LEN \
    data.max_response_length=$MAX_RESP_LEN \
    data.filter_overlong_prompts=False \
    data.truncation='error' \
    data.return_raw_chat=True \
    data.image_key=images \
    data.image_patch_size=16 \
    data.dataloader_num_workers=$DATALOADER_WORKERS \
    reward.custom_reward_function.path="$XV_RL_DIR/xv_reward.py" \
    reward.custom_reward_function.name=compute_score \
    reward.num_workers=$REWARD_WORKERS \
    transfer_queue.backend.SimpleStorage.num_data_storage_units=$TQ_STORAGE_UNITS \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.trust_remote_code=True \
    +actor_rollout_ref.model.override_config.attn_implementation=${ATTN_IMPL:-sdpa} \
    actor_rollout_ref.model.use_remove_padding=${USE_RMPAD:-False} \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=$LR \
    actor_rollout_ref.actor.ppo_mini_batch_size=$TRAIN_BS \
    actor_rollout_ref.actor.use_dynamic_bsz=False \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${PPO_MBS:-1} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$MAX_MODEL_LEN \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.2 \
    actor_rollout_ref.actor.freeze_vision_tower=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.fsdp_config.model_dtype=$ACTOR_MODEL_DTYPE \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${LOGPROB_MBS:-1} \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=False \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.mode=async \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.mm_attention_backend=${MM_ATTN_BACKEND:-triton_attn} \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.watchdog_timeout=${SGL_WATCHDOG:-3600} \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.disable_radix_cache=${DISABLE_RADIX:-True} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$GEN_TP \
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM:-0.45} \
    actor_rollout_ref.rollout.prompt_length=$MAX_PROMPT_LEN \
    actor_rollout_ref.rollout.response_length=$MAX_RESP_LEN \
    actor_rollout_ref.rollout.max_model_len=$MAX_MODEL_LEN \
    actor_rollout_ref.rollout.max_num_batched_tokens=$MAX_MODEL_LEN \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${LOGPROB_MBS:-1} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$MAX_MODEL_LEN \
    actor_rollout_ref.rollout.n=$ROLLOUT_N \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.7 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=${MAX_ASSIST_TURNS:-18} \
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
    actor_rollout_ref.rollout.multi_turn.max_tool_response_length=16384 \
    actor_rollout_ref.rollout.multi_turn.tool_response_truncate_side=right \
    actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode=disable \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$XV_RL_DIR/config/xv_tools.yaml" \
    actor_rollout_ref.rollout.agent.agent_loop_config_path="$XV_RL_DIR/config/xv_agent_loop.yaml" \
    actor_rollout_ref.rollout.agent.default_agent_loop=xv_tool_agent \
    actor_rollout_ref.rollout.agent.num_workers=$AGENT_WORKERS \
    trainer.critic_warmup=0 \
    trainer.logger="$LOGGER" \
    trainer.project_name="$PROJECT_NAME" \
    trainer.experiment_name="$EXPERIMENT_NAME" \
    trainer.n_gpus_per_node=$N_GPUS \
    trainer.nnodes=$NNODES \
    trainer.val_before_train=False \
    trainer.save_freq=$SAVE_FREQ \
    trainer.test_freq=$TEST_FREQ \
    trainer.resume_mode=auto \
    trainer.max_actor_ckpt_to_keep=${MAX_CKPT_KEEP:-2} \
    trainer.default_local_dir="$CKPT_DIR" \
    trainer.rollout_data_dir="$ROLLOUT_DUMP_DIR/train" \
    trainer.validation_data_dir="$ROLLOUT_DUMP_DIR/validation" \
    trainer.total_epochs=$TOTAL_EPOCHS \
    "${EXTRA_SMOKE_ARGS[@]}" \
    "$@" 2>&1 | tee -p "outputs/logs/${EXPERIMENT_NAME}_${TS}.log" "$LOG_DIR/${EXPERIMENT_NAME}_${TS}.log"
