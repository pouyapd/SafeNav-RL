# SUPERSEDED: PPO-Lagrangian, version 1

**Do not report these results as PPO-Lagrangian.** Since 17 December 2026 the current version is `../ppo_lagrangian_v2/`.

**Reason.** In `ppo_lagrangian.py`, `_ppo_update`, the cost advantage is divided by its standard deviation. The reference implementations only subtract the mean. The statement in this folder that this is an OmniSafe default is wrong. Evidence: `../revision5_audits/PPO_LAGRANGIAN_AUDIT.md`.

**What is kept, unchanged:** code, protocol, pilot, configuration, the five runs with checkpoints and logs, evaluations, statistics, figures and the results report. The episodes are real and reproducible; only the name of the method was wrong.

**What was added on 17 December 2026:** this file, and a notice at the top of `README.md` and `PPO_LAGRANGIAN_RESULTS_REPORT.md`.

**What was removed on 27 December 2026:** `PPO_LAGRANGIAN_FEASIBILITY_REPORT.md`, a planning note from before the full runs. The design is in `PROTOCOL.md`, the pilot outputs are in `pilot/`, and the results are in `PPO_LAGRANGIAN_RESULTS_REPORT.md`. Comments in the code and configuration of both versions still name it, because those files are kept byte-identical.

**Still valid:** the episodes of the agents U and F in `results/eval_S1` and `results/eval_S2`. They do not depend on this code.

Checkpoints and logs are ignored by git. A verified copy is in `D:\SafeNav_Backups\ppo_lagrangian_2026-12-17\` (same physical disk).
