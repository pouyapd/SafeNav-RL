# PPO-Lagrangian, version 2 (corrected)

The current PPO-Lagrangian baseline. It replaces `../ppo_lagrangian/` (version 1, superseded), which divided the cost advantage by its standard deviation. Read `PROTOCOL_AMENDMENT.md` first; the results are in `RESULTS_REPORT.md`.

| File | Purpose |
|---|---|
| `ppo_lagrangian_centered.py` | Trainer; one statement differs from version 1 |
| `test_ppo_lagrangian_v2.py` | Tests, including the check of the corrected line |
| `verify_references.py`, `reference_check.json` | Comparison with the original OmniSafe and safety-starter-agents code |
| `run_all.py` | Training (mains power only, resumable), evaluations, validity checks, analysis |
| `join_reference.py` | Adds the stored U and F episodes to the new L episodes |
| `train.py`, `evaluate.py`, `analyze.py`, `check_validity.py`, `config.yaml` | As in version 1 |
| `compare_versions.py`, `results/comparison_v1_v2/` | Version 2 against version 1, training curves |
| `results/` | Per-episode results and statistics |
| `training_records/` | Training logs and selected checkpoints of both versions, hashes of all checkpoints |
