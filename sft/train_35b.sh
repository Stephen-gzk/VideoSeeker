#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

LOCAL_CACHE_ROOT="${LOCAL_CACHE_ROOT:-.cache/sft-35b}"
export HF_HOME="$LOCAL_CACHE_ROOT/huggingface"
export HF_DATASETS_CACHE="$LOCAL_CACHE_ROOT/huggingface/datasets"
export MODELSCOPE_CACHE="$LOCAL_CACHE_ROOT/modelscope"
export XDG_CACHE_HOME="$LOCAL_CACHE_ROOT/xdg"
export TORCH_HOME="$LOCAL_CACHE_ROOT/torch"
export TORCH_EXTENSIONS_DIR="$LOCAL_CACHE_ROOT/torch_extensions"
export TRITON_CACHE_DIR="$LOCAL_CACHE_ROOT/triton"
mkdir -p \
    "$HF_HOME" "$HF_DATASETS_CACHE" "$MODELSCOPE_CACHE" \
    "$XDG_CACHE_HOME" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR"

MODEL_PATH="${MODEL_PATH:-models/Qwen3.5-35B-A3B}"
DATASET_PATH="${DATASET_PATH:-data/sft/train.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/sft/35b}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MAX_LENGTH="${MAX_LENGTH:-16384}"
DATASET_NUM_PROC="${DATASET_NUM_PROC:-16}"
SAVE_STEPS="${SAVE_STEPS:-100}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-4}"
SAVE_ONLY_MODEL="${SAVE_ONLY_MODEL:-true}"
DEEPSPEED="${DEEPSPEED:-zero2}"
MAX_STEPS="${MAX_STEPS:--1}"

if [[ ! -d "$MODEL_PATH" ]]; then
    echo "Model not found: $MODEL_PATH" >&2
    exit 2
fi
if [[ ! -f "$DATASET_PATH" ]]; then
    echo "Dataset not found: $DATASET_PATH" >&2
    exit 2
fi

echo "Backend: Transformers + DeepSpeed $DEEPSPEED + PyTorch SDPA"
echo "Protocol: native thinking OFF; SFT <think>, interleaved <tool_call>, and note labels preserved"
echo "Epochs: 1; micro batch: 1; gradient accumulation: 1; global batch on 8 GPUs: 8"
echo "Model: $MODEL_PATH"
echo "Dataset: $DATASET_PATH"
echo "Output: $OUTPUT_DIR"
echo "save_only_model=$SAVE_ONLY_MODEL max_steps=$MAX_STEPS"
echo "Node-local cache: $LOCAL_CACHE_ROOT"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}" \
NPROC_PER_NODE="$NPROC_PER_NODE" \
OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}" \
IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-64}" \
VIDEO_MAX_TOKEN_NUM="${VIDEO_MAX_TOKEN_NUM:-128}" \
FPS_MAX_FRAMES="${FPS_MAX_FRAMES:-20}" \
swift sft \
    --model "$MODEL_PATH" \
    --dataset "$DATASET_PATH" \
    --load_from_cache_file true \
    --enable_thinking false \
    --preserve_thinking true \
    --add_non_thinking_prefix false \
    --disable_ignore_empty_think true \
    --loss_scale default \
    --split_dataset_ratio 0.0 \
    --tuner_type full \
    --freeze_llm false \
    --freeze_vit false \
    --freeze_aligner false \
    --torch_dtype bfloat16 \
    --num_train_epochs 1 \
    --max_steps "$MAX_STEPS" \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --gradient_checkpointing true \
    --use_logits_to_keep false \
    --learning_rate 1e-5 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.03 \
    --max_grad_norm 1.0 \
    --max_length "$MAX_LENGTH" \
    --truncation_strategy delete \
    --packing false \
    --attn_impl sdpa \
    --deepspeed "$DEEPSPEED" \
    --output_dir "$OUTPUT_DIR" \
    --add_version false \
    --save_strategy "${SAVE_STRATEGY:-steps}" \
    --save_steps "$SAVE_STEPS" \
    --save_total_limit "$SAVE_TOTAL_LIMIT" \
    --save_only_model "$SAVE_ONLY_MODEL" \
    --logging_steps 1 \
    --dataloader_num_workers 4 \
    --dataset_num_proc "$DATASET_NUM_PROC" \
    --dataloader_drop_last true \
    --ddp_timeout 180000000 \
    --seed 42 \
    --report_to none "$@"
