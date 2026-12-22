# Training

All commands run from the repository root. Keep SFT and RL in separate Python 3.12 environments. The full recipes use eight GPUs; changing the global batch size or rollout count changes the experiment.

## SFT

Download the [VideoSeeker SFT dataset](https://huggingface.co/datasets/Stephengzk/VideoSeeker-SFT) and extract its images using the [data setup commands](../README.md#data).

```bash
uv venv --python 3.12 .venv-sft
source .venv-sft/bin/activate
uv pip install -r requirements/sft.txt
uv pip install --no-deps -e sft/ms-swift
hf download Qwen/Qwen3.5-9B --local-dir models/Qwen3.5-9B
DATASET_PATH=data/sft/pool_4000.jsonl bash sft/train_9b.sh
```

For the MoE model:

```bash
hf download Qwen/Qwen3.5-35B-A3B --local-dir models/Qwen3.5-35B-A3B
DATASET_PATH=data/sft/pool_4000.jsonl bash sft/train_35b.sh
```

The SFT data pool contains 4,000 examples in `data/sft/pool_4000.jsonl`. Set `DATASET_PATH=data/sft/pool_4000.jsonl` when launching SFT to use the complete pool. Both recipes use full-parameter SFT, BF16, DeepSpeed ZeRO-2, SDPA, one epoch, learning rate `1e-5`, global batch 8 and maximum sequence length 16,384. The original thinking and tool-call labels are retained. Outputs are saved under `outputs/sft/9b/` and `outputs/sft/35b/`. Choose your SFT output with `MODEL_PATH` when starting RL. Versioned output directory naming is disabled to make these paths deterministic; this does not change training.

## RL

Download the [VideoSeeker RL dataset](https://huggingface.co/datasets/Stephengzk/VideoSeeker-RL) and extract its frame sequences using the [data setup commands](../README.md#data). The launchers read `data/rl/train.parquet` and `data/rl/val.parquet`.

Install `requirements/rl.txt`, then the chosen `rl/<size>/verl_igpo` package with `--no-deps`. The launcher selects both its vendored verl and TransferQueue source.

Open-ended rewards require an OpenAI-compatible chat-completions judge. Supply `XV_JUDGE_URLS` (comma-separated full chat-completions URLs) and `XV_JUDGE_MODEL`. The launcher uses `Qwen3.8-27B`; older historical launches used a different serving name. Exact reward reproduction requires the actual judge weights and service behavior, not just matching that name. No judge weights or credentials are included.

```bash
export XV_JUDGE_URLS=http://127.0.0.1:8000/v1/chat/completions
export XV_JUDGE_MODEL=Qwen3.8-27B
MODEL_PATH=models/sft-9b bash rl/9b/launch.sh
# Or:
MODEL_PATH=models/sft-35b bash rl/35b/launch.sh
```

| Parameter | 9B | 35B-A3B |
|---|---|---|
| Prompt batch / rollouts | 32 / 8 | 32 / 8 |
| Learning rate | 1e-6 | 1e-6 |
| Parameter update | FP32 master weights | BF16 + stochastic rounding |
| Information-gain filter | note only | note only |
| Grounding gate | seen frames, threshold 0.8 | seen frames, threshold 0.8 |
| Credit assignment | reward-to-go (`return`) | reward-to-go (`return`) |

The teacher-forcing prefix is `</think>\n\n<answer>\n`. Launchers preserve the original training overrides. They do not kill other jobs or manage a private worker fleet. Start each training job on its own allocated GPUs.

`MODEL_PATH`, `TRAIN_FILE`, `VAL_FILE`, `CKPT_DIR`, and standard trainer overrides are configurable. The default model directories are `models/sft-9b` and `models/sft-35b`; point `MODEL_PATH` at your own SFT output directory when using another location. The supplied data paths remain the defaults. Existing output checkpoints are resumed by verl's original `resume_mode=auto`.

## Merge an RL checkpoint

Set `STEP` to the training step you want to export.

```bash
bash scripts/merge_checkpoint.sh 9b "$STEP"
bash scripts/merge_checkpoint.sh 35b "$STEP"
```

The merged artifacts land under `models/`. Public model downloads are already merged and do not need this step.
