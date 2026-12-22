# Validation

- The executable code in five core RL files per model matches the source copies; a historical version label was removed from a docstring.
- The original CPU IGPO regression checks pass for both model trees (two tests each).
- The actual shell launchers were exercised with a captured executable to verify dtype, rollout count, grounding gate, credit assignment and optimizer settings.
- All 4,000 SFT pool examples pass the embedded tool-schema checks. The 3,000 RL examples remain equal to the originals except path prefixes; parquet schemas are unchanged.
- Training-frame availability is checked by `scripts/check_data.py`; the SFT pool additionally has a complete reference check. A deterministic sample of 128 frames in the base bundle matched the source SHA-256 during initial packaging.
- Python and public shell entrypoint syntax checks pass. Release privacy scanning reports no findings.

CPU verification used the captured Python 3.12 environments with isolated test tooling.

```bash
uv pip install -r requirements/test.txt
PYTHONPATH=rl/9b/verl_igpo:rl/third_party XV_IGPO_IG_CREDIT=return \
  python -m pytest tests/test_training_core.py tests/test_launchers.py -q
PYTHONPATH=rl/35b/verl_igpo:rl/third_party XV_IGPO_IG_CREDIT=return \
  python -m pytest tests/test_training_core.py -q
python scripts/check_data.py
python scripts/audit_release.py
```

Machine-readable results are in `validation.json` and `data/MANIFEST.json`.
