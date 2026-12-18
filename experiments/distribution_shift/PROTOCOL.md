# Distribution-shift experiment: protocol (fixed before the full run)

Written on 17 December 2026, before any policy was run on the scenarios of `full/manifest.json`. Evaluation only: no training, tuning or checkpoint selection on these scenarios.

## 0. Provenance

- The author approved the two shifts, 300 scenarios, the methods and the metrics on 17 December 2026. The protocol, code and runs were prepared with Claude Code (Claude Opus 5.5) on the author's instructions. By the author's rule for this repository, commits carry no co-author line; this section records the assistance.
- **Pre-specified, not public:** this file is committed locally before the run, and not pushed. Its time stamp comes from the author's computer.
- **What was already known:**
  - The round-4 results on weakly denser scenarios, and the PPO-Lagrangian results on the training distribution.
  - A technical pilot (5 scenarios, seeds 10,900,000+) with an earlier version of condition C whose doorway was random. Its outcomes were seen.
  - A dry run (6 scenarios, seeds 10,950,000+). Only its validity output was inspected.
- **Change after the pilot:** doorway width and position now follow a balanced design, as the author asked. Conditions A and B, the methods and the metrics did not change.

## 1. Questions

1. Does the gain of the recovery layer over the filter alone hold under two static layout shifts outside the training distribution?
2. How do PPO, PPO + filter, SafeNav-RL, PPO-Lagrangian and a planner without a policy change from the reference to each shift?

No direction is assumed; tests are two-sided. The conclusions cover these two shifts only.

## 2. Conditions (`shift_scenarios.py`)

| | A: reference | B: moderate | C: severe |
|---|---|---|---|
| Layout | Training generator, expert stage | Same generator | Wall of overlapping discs (radius 0.3 m) across the workspace, perpendicular to the start-goal line, at 40-60 % of it, with one doorway; plus free discs |
| Requested obstacles | 8-15 | 14-18 | wall + 3-6 |
| Spacing between obstacles | at least 1.0 m | at least 0.8 m | wall discs overlap; free discs 0.8 m |
| Doorway | - | - | Width 1.50 / 1.65 / 1.80 m x distance from the straight line (lower / middle / upper third of the possible range): 9 balanced cells |
| **Placed, mean (range)** | 9.3 (6-13) | 13.3 (10-16) | 23.4 (19-30) |
| **Smallest gap (range)** | 1.00-1.25 m | 0.80-0.95 m | overlapping |

- **Why B and C are outside the training distribution.** The training generator rejects any obstacle closer than 1.0 m to another one. Every B and C scenario contains a smaller gap, so its probability in training is zero. Condition A differs from training only in its goal distances: it uses the paper's corrected generator (5 m or more), and training also contained shorter goals.
- **Same task.** Scenario i has the same start, heading and goal in A, B and C.
- **Solvability.** A seed is accepted only if the grid oracle finds a path that keeps the filter's margins in all three conditions, and the start is in the safe set. 485 seeds were tried (from 11,000,000), 300 accepted; B failed in 125 and C in 73 (some in both), A in none. The results apply to solvable scenarios. No policy took part in this selection.
- **Frozen scenarios:** `full/manifest.json`, with every start, goal, heading, obstacle, oracle path and hash. SHA-256 `10aebb63272f2f8b8e22ced3ec48d733959befae271eb30c99746d36616031f4`. The runner stops if a scenario differs from its hash.
- The paper's test sets (100 and 500 scenarios) keep their published results. They are a second reference, not mixed with A.

## 3. Methods and episode count

U = PPO trained without the filter, F = PPO trained with it, L = PPO-Lagrangian (d = 0); 5 training seeds each; existing checkpoints; policy mean.

| Cell | Method | Runs per scenario | Episodes (3 x 300 scenarios) |
|---|---|---|---|
| `U:off` | **PPO** | 5 | 4,500 |
| `U:on` | **PPO + filter** | 5 | 4,500 |
| `U:rec` | **SafeNav-RL** (filter + recovery C) | 5 | 4,500 |
| `L:off` | **PPO-Lagrangian** | 5 | 4,500 |
| `map:planner_only` | **Planner without a policy** (with the filter) | 1 | 900 |
| `F:on`, `F:rec` | Filter-trained agents | 5 + 5 | 9,000 |
| `L:on`, `L:rec` | PPO-Lagrangian with the layers | 5 + 5 | 9,000 |
| `Lfinal:off` | PPO-Lagrangian, last checkpoint | 5 | 4,500 |
| `U:rec_sensed` | SafeNav-RL with the sensor-built map | 5 | 4,500 |
| **Total** | | **51** | **45,900** |

- **The independent units are 300 scenarios and 5 training seeds, not 45,900 episodes.**
- **Equal budget:** the same scenarios, 400 steps (the paper's limit) and success definition for every method. Each episode continues to 800 steps for a sensitivity analysis; the main outcome is scored at step 400.
- **Information is not equal:** recovery and planner-only use the exact map; PPO and PPO-Lagrangian use the sensors; `U:rec_sensed` uses a map built from the sensors.
- **Compatibility, checked:** all checkpoints share one architecture; the runner reproduces 140 of 140 round-4 episodes (`checks/round4_consistency_final`).
- **Execution:** `run_shift.py --cells full --jobs 4`. The record stores the commit, checkpoint hashes, time, CPU, memory and power state.

## 4. Outcomes

| | Outcome | Definition (at step 400) |
|---|---|---|
| Primary | Success | Goal region reached without a collision |
| Primary | Collision | Contact with an obstacle, or leaving the workspace |
| Primary | Margin violation | Episode with at least one step outside the filter's safe set |
| Primary | Deadlock | Timeout with less than 0.10 m net displacement in the last 100 steps (Definition 1: filter-blocked + self-stop + other stall) |
| Secondary | Path length, time | Successful episodes only; also on the episodes that both methods solve |
| Secondary | Recovery activations | Started before step 400 |
| Secondary | Recovery success | Activations that lower the true remaining path by at least 1 m |

Collision and margin violation are zero by design for methods with the filter. They are checked, not tested.

## 5. Analysis (`analyze_shift.py`, fixed)

**Statistic.** Paired hierarchical bootstrap, 10,000 replicates, seed 12345. Scenarios are resampled jointly over methods and conditions. Training seeds are resampled jointly for the same agents, and independently for different agents. 95 % percentile intervals.

**Primary family (Holm, 4 tests; success; U agents):**
- H1_B, H1_C: SafeNav-RL - (PPO + filter) in B and in C;
- H2_B, H2_C: change of that difference from A to B and from A to C.

**Key secondary family (Holm, all tests together):** for B and C
- SafeNav-RL - (PPO + filter): deadlock;
- (PPO + filter) - PPO: success, collision, margin violation, deadlock;
- PPO-Lagrangian - PPO: the same four;
- SafeNav-RL - planner only: success, deadlock;
- change from A for each of the five methods: success and deadlock, and for PPO and PPO-Lagrangian also collision and margin violation.

**Reading rule.**
- *Resolved*: Holm p < 0.05 **and** the 95 % t-interval over the five per-seed differences excludes 0 (Welch for different agents).
- *Resolved by bootstrap only*: Holm p < 0.05, but the seed-level interval includes 0.
- *Not resolved*: otherwise. This is never read as "equal".

**Exploratory (unadjusted, labelled):** the F, L-with-layers, L-final and sensor-map cells; 800 steps; paths; recovery activity; doorway width and position; failure analysis.

**Expected precision** (`precision_estimate.py`, from earlier results with 5 seeds; half-width of the 95 % interval, points):

| Contrast (success) | n = 100 | n = 300 | no limit |
|---|---|---|---|
| SafeNav-RL - PPO + filter | 8 | 5 | 1 |
| Change of that gain | 12 | 7 | 3 |
| PPO-Lagrangian - PPO | 12 | 11 | 10 |

With Holm over 4 tests and 80 % power, 300 scenarios detect about 8 points (H1) and 13 points (H2). The PPO-Lagrangian contrasts are limited by the training seeds.

## 6. Validity and deviations

- The analysis stops if an episode is missing or duplicated, or if a method with the filter collides or violates the margin.
- No episode, seed or scenario is excluded because of its outcome. Interrupted parts are rerun in full; runs are deterministic.
- Every deviation from this file is reported.
