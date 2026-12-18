# Distribution-shift experiment: amendment 1

Written on 17 December 2026, while the full run was in progress and before any of its outcomes were seen.

**Reason.** The PPO-Lagrangian agents used in the cells `L:off`, `L:on`, `L:rec` and `Lfinal:off` had an implementation error (`../ppo_lagrangian_v2/PROTOCOL_AMENDMENT.md`). The author approved a correction.

**What happens**

1. The run in `full/` is completed as planned. All its data stay. Its analysis is produced once, as the superseded version 1.
2. After retraining, the four L cells are run again with the new agents: `run_shift_v2.py`, same runner, same manifest and hashes, same limits. 60 parts, 18,000 episodes, in `full_v2/`.
3. `full_v2/episodes.csv` joins these with the unchanged parts of all other cells from `full/` (27,900 episodes, checked byte for byte).
4. `analyze_shift.py`, unchanged, is applied to `full_v2/`. **This is the analysis to report.**

**Effect on the pre-specified tests**

- The primary family (H1, H2) contains no L agent. It cannot change.
- The key secondary family (50 tests) contains 16 tests with L. All 50 Holm-adjusted p-values are recomputed, so the adjusted values of other contrasts can change slightly. Their estimates and intervals cannot.
