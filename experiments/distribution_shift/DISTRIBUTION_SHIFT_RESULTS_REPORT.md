# Layout shifts outside the training distribution: results (17 December 2026)

Protocol: `PROTOCOL.md`, with `AMENDMENT_1.md`. Data reported here: `full_v2/`. The first run with the superseded PPO-Lagrangian agents stays in `full/`.

A = reference, B = moderate shift (obstacles as close as 0.8 m), C = severe shift (a wall with one doorway). 300 scenarios, the same start and goal in all three. Values in the tables are A / B / C.

## 1. Summary

1. **The gain of recovery over the filter alone held in both shifts:** +40.6 and +39.0 points of success, both resolved.
2. **A change of this gain was not resolved.** That does not show that it is constant.
3. **The success of SafeNav-RL itself fell:** from 86.5 % to 63.0 % (B) and 73.8 % (C). About 98 % of its failures were still moving at step 400.
4. **The planner without a learned policy was better in all three layouts** (97.3 / 87.0 / 94.3 %). It uses the exact map at every step.
5. **Plain PPO reaches the goal more often than SafeNav-RL in A and B**, less often in C. It violates the safety margin in 41 to 68 % of its episodes and collides in up to 6.6 %.
6. **PPO-Lagrangian had the lowest success of the methods without a filter** (31.1 / 20.0 / 24.8 %).

## 2. All rates (%)

| Method | Success | Collision | Margin violation | Deadlock | Moving timeout | Success at 800 steps |
|---|---|---|---|---|---|---|
| PPO | 93.8 / 84.0 / 70.6 | 0.9 / 5.6 / 6.6 | 51.9 / 67.7 / 40.8 | 5.3 / 10.3 / 22.5 | 0.1 / 0.1 / 0.3 | 93.9 / 84.1 / 71.1 |
| PPO-Lagrangian | 31.1 / 20.0 / 24.8 | 11.6 / 17.5 / 16.4 | 30.7 / 36.6 / 33.9 | 51.7 / 59.0 / 48.1 | 5.6 / 3.5 / 10.7 | 34.3 / 21.9 / 27.7 |
| PPO + filter | 43.5 / 22.4 / 34.8 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 56.2 / 77.4 / 64.1 | 0.3 / 0.2 / 1.1 | 43.5 / 22.4 / 34.9 |
| **SafeNav-RL** (PPO + filter + recovery) | 86.5 / 63.0 / 73.8 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 0.2 / 0.7 / 0.5 | 13.3 / 36.3 / 25.7 | 96.9 / 80.2 / 92.5 |
| SafeNav-RL, sensor-built map | 85.9 / 62.6 / 73.7 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 0.3 / 1.1 / 0.3 | 13.8 / 36.3 / 26.0 | 96.0 / 79.7 / 93.0 |
| Planner only (with the filter) | 97.3 / 87.0 / 94.3 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 1.0 / 1.7 / 2.0 | 1.7 / 11.3 / 3.7 | 99.0 / 98.0 / 97.7 |
| F + filter | 38.6 / 20.5 / 36.8 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 59.8 / 76.9 / 59.7 | 1.6 / 2.5 / 3.5 | 39.0 / 21.1 / 37.5 |
| F + filter + recovery | 88.6 / 64.9 / 77.1 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 0.2 / 0.9 / 0.4 | 11.2 / 34.2 / 22.5 | 97.7 / 86.2 / 94.3 |
| PPO-Lagrangian + filter | 15.4 / 5.3 / 10.5 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 78.5 / 90.7 / 79.0 | 6.1 / 4.0 / 10.5 | 16.7 / 5.7 / 12.1 |
| PPO-Lagrangian + filter + recovery | 81.3 / 57.7 / 61.1 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 0.3 / 0.6 / 0.2 | 18.5 / 41.7 / 38.7 | 98.4 / 89.1 / 94.0 |
| PPO-Lagrangian, last checkpoint | 0.5 / 0.2 / 0.1 | 0.0 / 0.1 / 0.0 | 0.1 / 0.1 / 0.1 | 99.3 / 99.6 / 99.6 | 0.3 / 0.1 / 0.3 | 0.5 / 0.2 / 0.1 |

PPO = agents trained without the filter. F = agents trained with it. Five seeds x 300 scenarios per value; planner only: 300 episodes.

## 3. Primary tests (pre-specified, Holm-adjusted over 4 tests)

| Contrast | Difference in points [95 % CI] | Holm p | Reading |
|---|---|---|---|
| H1_B: success, SafeNav-RL − PPO+filter, B | +40.6 [35.2, 46.2] | < 0.001 | resolved |
| H2_B: change of that gain, B vs A | −2.4 [−9.5, 4.8] | 0.513 | not resolved |
| H1_C: success, SafeNav-RL − PPO+filter, C | +39.0 [33.3, 45.0] | < 0.001 | resolved |
| H2_C: change of that gain, C vs A | −4.0 [−10.7, 2.5] | 0.492 | not resolved |

## 4. Tests with the corrected PPO-Lagrangian (part of the secondary family of 50)

| Contrast | Difference in points [95 % CI] | Holm p | Reading |
|---|---|---|---|
| success, PPO-Lagrangian − PPO, B | −64.0 [−74.8, −51.8] | 0.010 | resolved |
| collision, PPO-Lagrangian − PPO, B | +11.9 [0.9, 25.6] | 0.432 | not resolved |
| margin_violation, PPO-Lagrangian − PPO, B | −31.1 [−51.6, −10.7] | 0.018 | resolved by bootstrap only |
| deadlock, PPO-Lagrangian − PPO, B | +48.7 [28.2, 69.3] | 0.010 | resolved |
| success, PPO-Lagrangian, B − A | −11.1 [−17.1, −5.9] | 0.010 | resolved |
| deadlock, PPO-Lagrangian, B − A | +7.3 [1.5, 13.7] | 0.328 | not resolved |
| collision, PPO-Lagrangian, B − A | +5.9 [0.9, 11.6] | 0.334 | not resolved |
| margin_violation, PPO-Lagrangian, B − A | +5.9 [0.3, 12.1] | 0.546 | not resolved |
| success, PPO-Lagrangian − PPO, C | −45.8 [−58.8, −32.4] | 0.010 | resolved |
| collision, PPO-Lagrangian − PPO, C | +9.8 [−0.1, 21.7] | 0.655 | not resolved |
| margin_violation, PPO-Lagrangian − PPO, C | −6.9 [−27.4, 13.1] | 1.000 | not resolved |
| deadlock, PPO-Lagrangian − PPO, C | +25.6 [6.9, 45.2] | 0.042 | resolved by bootstrap only |
| success, PPO-Lagrangian, C − A | −6.3 [−13.0, 0.1] | 0.655 | not resolved |
| deadlock, PPO-Lagrangian, C − A | −3.6 [−10.4, 3.4] | 1.000 | not resolved |
| collision, PPO-Lagrangian, C − A | +4.8 [0.7, 9.4] | 0.428 | not resolved |
| margin_violation, PPO-Lagrangian, C − A | +3.1 [−3.3, 9.6] | 1.000 | not resolved |

Of the 50 secondary tests, 28 are resolved. All of them, with effect sizes: `full_v2/analysis/effect_sizes.csv` and Supplementary Table S14 of the manuscript.

**Reading rule:** "resolved" needs a Holm-adjusted p below 0.05 and a 95 % interval over the five training seeds that excludes zero.

## 5. Validity

- 45,900 episodes: 27,900 unchanged from the first run and 18,000 new ones with the corrected PPO-Lagrangian agents. None excluded.
- Automatic checks (`full_v2/analysis/validity.json`): all pass.
- No collision and no margin violation in any episode with the filter.
- The primary tests contain no PPO-Lagrangian agent and are identical in both analyses.

## 6. Limits

- Two static layout changes only. No moving obstacles, other robots, sensor faults or real hardware.
- All scenarios were solvable. Nothing follows for blocked scenes.
- The independent units are 300 scenarios and five training seeds.
- Information is unequal: planner and recovery use the exact map (except in the row with the sensor-built map).
- The protocol was committed locally before the run and was not public. The decision to repeat the PPO-Lagrangian part was made before any outcome of this experiment was seen.

Failure analysis: `../revision5_audits/FAILURE_AND_ABLATION_ANALYSIS.md`. Figures: `../../paper_draft/revision_5/figures/shift_*.pdf`. Prepared with Claude Code (Claude Opus 5.5) on the author's instructions.
