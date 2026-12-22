# Training data

[VideoSeeker SFT on Hugging Face](https://huggingface.co/datasets/Stephengzk/VideoSeeker-SFT) contains 4,000 multi-turn conversations for supervised fine-tuning, together with their referenced images.

[VideoSeeker RL on Hugging Face](https://huggingface.co/datasets/Stephengzk/VideoSeeker-RL) contains 3,000 cross-video tasks for reinforcement learning, including prompts, reward references, tool arguments, and their frame sequences.

| Component | File | Examples |
|---|---|---:|
| SFT data pool | `data/sft/pool_4000.jsonl` | 4,000 |
| RL training | `data/rl/train.parquet` | 2,936 |
| RL validation | `data/rl/val.parquet` | 64 |

Set `DATASET_PATH=data/sft/pool_4000.jsonl` to train on the complete SFT data pool.

The RL splits and parquet schemas retain their original contents except for repository-relative storage paths.

The SFT image archives contain all 211,220 images referenced by the conversations. The RL image archives contain all 678,158 initial and tool-accessible images. Extract `media/frames-*.tar` from each dataset into the repository root:

```text
data/media/
├── xv_traj_gen/frames/
└── xv_expand_v2/traj/frames/
```

Download and extraction commands are in the [README](../README.md#data).

Each Hugging Face dataset's `MANIFEST.json` records annotation and image-archive checksums. Underlying video content retains its original usage conditions; the code license does not relicense that content.
