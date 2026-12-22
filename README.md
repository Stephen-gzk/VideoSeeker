<div align="center">

# 🔎 VideoSeeker

**Empowering Cross-Video Understanding via Multi-Turn Evidence-Seeking Agentic Reasoning**

<p>
  <a href="https://openreview.net/pdf?id=sgGxNSI0Qj"><img src="https://img.shields.io/badge/Paper-OpenReview-8c1b13" alt="Paper"></a>
  <a href="https://huggingface.co/Stephengzk/VideoSeeker-9B"><img src="https://img.shields.io/badge/Model-VideoSeeker--9B-ffce3a?logo=huggingface&logoColor=white" alt="VideoSeeker-9B"></a>
  <a href="https://huggingface.co/Stephengzk/VideoSeeker-35B-A3B"><img src="https://img.shields.io/badge/Model-VideoSeeker--35B--A3B-ffce3a?logo=huggingface&logoColor=white" alt="VideoSeeker-35B-A3B"></a>
  <a href="https://huggingface.co/datasets/Stephengzk/VideoSeeker-SFT"><img src="https://img.shields.io/badge/Dataset-VideoSeeker--SFT-ffce3a?logo=huggingface&logoColor=white" alt="VideoSeeker SFT dataset"></a>
  <a href="https://huggingface.co/datasets/Stephengzk/VideoSeeker-RL"><img src="https://img.shields.io/badge/Dataset-VideoSeeker--RL-ffce3a?logo=huggingface&logoColor=white" alt="VideoSeeker RL dataset"></a>
  <a href="https://github.com/Stephen-gzk/VideoSeeker"><img src="https://img.shields.io/badge/Code-VideoSeeker-181717?logo=github&logoColor=white" alt="Code"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green" alt="License"></a>
</p>

[Overview](#overview) · [Tools](#the-agents-tool-suite) · [Models](#models) · [Installation](#installation) · [Training](#training) · [Citation](#citation)

</div>

---

## Release

- **Models:** [VideoSeeker-9B](https://huggingface.co/Stephengzk/VideoSeeker-9B) and [VideoSeeker-35B-A3B](https://huggingface.co/Stephengzk/VideoSeeker-35B-A3B) are available on Hugging Face.
- **Code:** supervised cold start, reinforcement learning, and the original video-tool implementations are included.
- **Data:** [VideoSeeker SFT](https://huggingface.co/datasets/Stephengzk/VideoSeeker-SFT) provides 4,000 multi-turn conversations; [VideoSeeker RL](https://huggingface.co/datasets/Stephengzk/VideoSeeker-RL) provides 3,000 tasks. Both datasets include their images; see [Data](#data).

## Overview

Cross-video understanding requires a model to find relevant moments, establish correspondences between videos, and combine evidence across multiple observations. A fixed overview can miss details that only become important as reasoning progresses.

**VideoSeeker** treats this process as active evidence seeking. The agent revisits selected intervals, compares segments from different videos, and records findings with video/frame references. These observations guide subsequent tool calls and the final answer.

Training combines supervised tool-use trajectories with reinforcement learning. Note-level information-gain rewards connect intermediate evidence to answer likelihood, while a visual grounding gate checks whether rewarded notes cite frames the agent has observed.

<p align="center">
  <img src="assets/overview.png" width="100%" alt="VideoSeeker: adaptive evidence seeking across multiple videos">
</p>

## The agent's tool suite

| Tool | Capability | What it does |
|---|---|---|
| `choose_frames` | Targeted replay | Inspect up to eight frames from a selected interval in one video. |
| `compare` | Cross-video comparison | Interleave frames from two selected intervals, with up to eight frames per side. |
| `note` | Persistent evidence memory | Record an intermediate finding with video/frame references. |

The model emits a tool call or a final answer, and tool observations are returned to the same reasoning trajectory. The implementation is shared with training:

- [Tool schemas](rl/9b/config/xv_tools.yaml)
- [Video tools](rl/9b/verl_igpo/verl/tools/cross_video_tools.py)
- [Multi-turn agent loop](rl/9b/verl_igpo/verl/experimental/agent_loop/xv_tool_agent_loop.py)

## Method

**Supervised cold start** teaches coordinated tool use, evidence recording, and answer formatting from verified trajectories. **Reinforcement learning** then combines outcome rewards with information-gain credit for evidence notes and a seen-frame grounding gate.

<p align="center">
  <img src="assets/method.png" width="100%" alt="VideoSeeker's multi-turn reasoning and two-stage training framework">
</p>

The [paper](https://openreview.net/pdf?id=sgGxNSI0Qj) presents the full method, cross-video results on CVBench, MVU-Eval and CrossVid, and component ablations.

## Models

| Model | Backbone | Download |
|---|---|---|
| VideoSeeker-9B | Qwen3.5-9B | [Hugging Face](https://huggingface.co/Stephengzk/VideoSeeker-9B) |
| VideoSeeker-35B-A3B | Qwen3.5-35B-A3B | [Hugging Face](https://huggingface.co/Stephengzk/VideoSeeker-35B-A3B) |

```bash
bash scripts/download_models.sh 9b
bash scripts/download_models.sh 35b
```

## Repository layout

```text
VideoSeeker/
├── assets/                 # Paper figures used in this README
├── sft/                    # Stage 1: MS-Swift source and SFT launchers
├── rl/
│   ├── 9b/                 # Stage 2: 9B recipe and patched verl
│   ├── 35b/                # Stage 2: 35B-A3B recipe and patched verl
│   └── third_party/        # Training-time TransferQueue implementation
├── data/
│   ├── sft/                # SFT conversations
│   ├── rl/                 # RL training and validation annotations
│   └── media/              # Training frames, distributed separately
├── scripts/                # Download, serve, merge and data checks
├── requirements/           # Separate SFT, RL and serving dependencies
├── tests/                  # CPU training-core and launcher checks
├── docs/                   # Detailed training and data documentation
└── .env.example            # Configurable local service endpoints
```

### Paper concepts and code

The two model-specific verl trees preserve their original implementations. The principal components are:

| Component | Path within each model directory |
|---|---|
| Multi-turn tool interaction | `verl_igpo/verl/experimental/agent_loop/xv_tool_agent_loop.py` |
| Frame replay, comparison and notes | `verl_igpo/verl/tools/cross_video_tools.py` |
| Information gain and visual grounding | `verl_igpo/verl/trainer/ppo/igpo_ig.py` |
| Outcome and information-gain advantages | `verl_igpo/verl/trainer/ppo/core_algos.py` |
| Task rewards and open-ended judging | `xv_reward.py` |

## Installation

Use **Python 3.12** and separate environments for SFT, RL and serving. Run the following commands from the repository root. Install `uv` first if it is not already available.

```bash
git clone https://github.com/Stephen-gzk/VideoSeeker.git
cd VideoSeeker

uv venv --python 3.12 .venv-rl
source .venv-rl/bin/activate
uv pip install -r requirements/rl.txt
uv pip install --no-deps -e rl/9b/verl_igpo
```

For the 35B-A3B model, install `rl/35b/verl_igpo` instead. Install the captured dependency requirements before the vendored package. The launchers select their corresponding source trees explicitly.

SFT installation and the complete recipes are documented in [TRAINING.md](docs/TRAINING.md).

## Data

The paper's data pipeline separates task construction, answer verification and trajectory synthesis to produce grounded tool-use supervision.

<p align="center">
  <img src="assets/data-pipeline.png" width="100%" alt="Verifiable cross-video task construction and trajectory synthesis">
</p>

Our [VideoSeeker SFT dataset](https://huggingface.co/datasets/Stephengzk/VideoSeeker-SFT) provides **4,000 multi-turn conversations** for supervised fine-tuning, including visual observations, tool calls, evidence notes, and final answers. It includes all **211,220 referenced images**.

Our [VideoSeeker RL dataset](https://huggingface.co/datasets/Stephengzk/VideoSeeker-RL) provides **3,000 cross-video tasks**, split into **2,936 training tasks** and **64 validation tasks**. It includes the prompts, reward references, tool arguments, and all **678,158 referenced and tool-accessible images**.

The datasets contain:

| Split | File | Examples |
|---|---|---:|
| SFT data pool | `data/sft/pool_4000.jsonl` | 4,000 |
| RL training | `data/rl/train.parquet` | 2,936 |
| RL validation | `data/rl/val.parquet` | 64 |

Download the SFT data and extract its images from the repository root:

```bash
hf download Stephengzk/VideoSeeker-SFT --repo-type dataset --local-dir .cache/videoseeker-sft
mkdir -p data/sft
cp .cache/videoseeker-sft/data/sft/pool_4000.jsonl data/sft/
cp .cache/videoseeker-sft/data/sft/pool_4000.metadata.json data/sft/
for archive in .cache/videoseeker-sft/media/frames-*.tar; do
  tar -xf "$archive" -C .
done
```

For RL, download the task files and complete tool-accessible frame sequences:

```bash
hf download Stephengzk/VideoSeeker-RL --repo-type dataset --local-dir .cache/videoseeker-rl
mkdir -p data/rl
cp .cache/videoseeker-rl/data/rl/train.parquet data/rl/
cp .cache/videoseeker-rl/data/rl/val.parquet data/rl/
for archive in .cache/videoseeker-rl/media/frames-*.tar; do
  tar -xf "$archive" -C .
done
```

All image paths are relative to the repository root. Each dataset's `MANIFEST.json` records annotation and archive checksums. See [DATA.md](docs/DATA.md) for the file layout.

## Training

### Stage 1 — supervised cold start

In the SFT environment, after downloading the backbone and placing the training frames:

```bash
DATASET_PATH=data/sft/pool_4000.jsonl bash sft/train_9b.sh
# Or:
DATASET_PATH=data/sft/pool_4000.jsonl bash sft/train_35b.sh
```

The full setup is in [TRAINING.md](docs/TRAINING.md). Select your resulting SFT model directory as `MODEL_PATH` for RL.

### Stage 2 — reinforcement learning

Open-ended rewards use an OpenAI-compatible judge service. Configure its address and model name, then choose the matching model launcher:

```bash
export XV_JUDGE_URLS=http://127.0.0.1:8000/v1/chat/completions
export XV_JUDGE_MODEL=Qwen3.8-27B

MODEL_PATH=models/sft-9b bash rl/9b/launch.sh
# Or:
MODEL_PATH=models/sft-35b bash rl/35b/launch.sh
```

`models/sft-9b` and `models/sft-35b` are configurable local model directories. Replace them with your own SFT output locations. The original training objective, tool behavior and reward calculations are retained.

### Export trained weights

Set `STEP` to the training step you want to export:

```bash
bash scripts/merge_checkpoint.sh 9b "$STEP"
# Or:
bash scripts/merge_checkpoint.sh 35b "$STEP"
```

Merged artifacts are written under `models/`. The released Hugging Face models are already merged.

## Serving

```bash
uv venv --python 3.12 .venv-serving
source .venv-serving/bin/activate
uv pip install -r requirements/serving.txt
bash scripts/download_models.sh 9b
bash scripts/serve.sh 9b
```

Use `35b` for the other model. `TP` controls tensor parallelism and `PORT` selects the local port; additional arguments are passed to vLLM. Serving uses the model's own chat template. The server generates responses, while tool execution is implemented by the accompanying agent loop and video tools.

## Validation

CPU training-core checks, launcher checks, data integrity checks and source comparisons are documented in [VALIDATION.md](docs/VALIDATION.md).

## Acknowledgments

VideoSeeker builds on [Qwen](https://github.com/QwenLM), [verl](https://github.com/volcengine/verl), [MS-Swift](https://github.com/modelscope/ms-swift) and [TransferQueue](https://github.com/Ascend/TransferQueue). The repository presentation follows our earlier [VideoSearcher](https://github.com/Stephen-gzk/VideoSearcher) release.

## Citation

Please cite the [VideoSeeker paper](https://openreview.net/forum?id=sgGxNSI0Qj) when using this work:

```bibtex
@misc{videoseeker,
  title = {VideoSeeker: Empowering Cross-Video Understanding via Multi-Turn Evidence-Seeking Agentic Reasoning},
  howpublished = {OpenReview},
  url = {https://openreview.net/forum?id=sgGxNSI0Qj}
}
```

## License

Project code is released under [Apache-2.0](LICENSE). Vendored components retain their original notices and licenses; see [THIRD_PARTY.md](THIRD_PARTY.md). Model weights and underlying video content retain their respective licenses.
