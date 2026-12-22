# Source provenance

| Artifact | Source identity |
|---|---|
| VideoSeeker-9B | Note-only information gain with a grounding gate |
| VideoSeeker-35B-A3B | Note-only information gain with a grounding gate |
| SFT data | Data pool containing 4,000 examples |
| SFT framework | MS-Swift commit `86d4403fab4d2f2f5149f15588c37401d27484ea` |
| RL framework | Separate copies of the model-specific patched verl implementations |

The checked core RL implementations retain their original executable code: `igpo_ig.py`, `core_algos.py`, `cross_video_tools.py`, `xv_tool_agent_loop.py`, and `async_sglang_server.py`. Reward arithmetic is unchanged; its private default judge model path is replaced with the judge model name selected by the original launcher.

Code packaging adjustments are limited to private path/service replacement, dependency inclusion and metadata alignment, output-directory naming, and shell entrypoints. Private worker-fleet recovery, host-wide process cleanup and synchronization scripts are excluded.

The launchers explicitly select reward-to-go credit (`XV_IGPO_IG_CREDIT=return`). Shared framework sources may retain optional branches used by other experiments; these launchers do not activate them. The source copies were taken during release preparation, rather than asserted to be immutable historical Git checkouts.

The release contains training code, original training tool implementations and the documented training-data release. Corrected benchmark datasets, rebuttal scoring scripts and benchmark-specific serving-template overrides are excluded.

Captured dependency versions describe the available environments. Exact stochastic GPU retraining also depends on hardware, kernels and the actual reward-judge weights and behavior. Model repository links are in `models.json`.
