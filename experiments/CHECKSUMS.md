# Checksum files in `experiments/`

Some checksum files were written on the machine where the runs were made, before publication. This note says what each one covers and how to check it in a clone of this repository.

| File | Covers | How to check it here |
|---|---|---|
| `distribution_shift/full_v2/SHA256SUMS_REPOSITORY.txt` | the round-5 results folder as stored in this repository | `cd experiments/distribution_shift/full_v2 && sha256sum -c SHA256SUMS_REPOSITORY.txt` (all lines pass on a checkout with LF line endings; on Windows, clone with `core.autocrlf=false`) |
| `distribution_shift/full_v2/SHA256SUMS.txt`, `distribution_shift/full/SHA256SUMS.txt` | the results folders as written at the end of each run, on Windows (CRLF line endings), including the per-job files in `parts/` | Not directly. The `parts/` files are not published, and every row they hold is in `episodes.csv`. Text files differ only in line endings: for example, `sed 's/$/\r/' episodes.csv \| sha256sum` gives the listed hash of `full_v2/episodes.csv`. `run_records.jsonl` was later changed as described below |
| `ppo_lagrangian_v2/training_records/CHECKPOINT_SHA256SUMS.txt` | all PPO-Lagrangian checkpoints, at their original location (paths relative to `experiments/`) | Only the selected checkpoints are published, as `training_records/version_*/seed_*/selected.pt`. Each equals the listed `best.pt` of its seed (10 of 10). `final.pt` and `lagrangian_final.pt` are not in the repository |
| `ppo_lagrangian_v2/V1_SHA256SUMS.txt` | the version-1 folder `ppo_lagrangian/` before version 2 was run | 114 of 125 lines pass. The 11 others are the version-1 README and results report (a "superseded" notice was added, commit `5f302a8`), eight per-episode and record files whose local folder name was removed later (below), and the feasibility report, in which one sentence naming a local folder was reworded |
| `tools/PATHS_NORMALISED_SHA256.txt`, `tools/PATHS_NORMALISED_RECORDS.json` | the per-episode files, run records and training summaries whose absolute local paths were made relative before publication | `python experiments/tools/normalise_local_paths.py --verify` restores the removed folder name and checks the hash of each original file (36 of 36) |

Only the local folder name was removed from those files; every other byte is unchanged.
