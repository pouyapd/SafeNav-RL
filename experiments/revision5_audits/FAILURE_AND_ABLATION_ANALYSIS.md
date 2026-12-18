# Failure, ablation and baseline analysis

17 December 2026, completed the same day with the corrected PPO-Lagrangian agents. Everything here uses stored results; no new policy was trained. All of it is exploratory and descriptive unless a test is named.

Names: U = PPO trained without the filter, F = PPO trained with it, L = PPO-Lagrangian. "Recovery" = layer C of the paper. SafeNav-RL = policy + filter + recovery.

**PPO-Lagrangian:** the L rows come from the corrected agents (`../ppo_lagrangian_v2/`). The same analysis of the superseded version 1 is kept in `failures/`; its numbers are not used here.

## 1. Ablation

Training distribution, round-4 scenarios (200 scenarios, 5 training seeds; planner only: 200 episodes). Percent.

| Method | Agent | Success | Collision | Deadlock | Moving timeout |
|---|---|---|---|---|---|
| PPO | U | 94.1 | 1.0 | 4.9 | 0.0 |
| PPO + filter | U | 49.1 | 0 | 50.8 | 0.1 |
| **PPO + filter + recovery** | U | 85.2 | 0 | 0.3 | 14.5 |
| PPO | F | 54.0 | 9.1 | 35.7 | 1.2 |
| PPO + filter | F | 43.0 | 0 | 54.9 | 2.1 |
| **PPO + filter + recovery** | F | 86.3 | 0 | 0.2 | 13.5 |
| Planner only (with the filter) | - | 95.0 | 0 | 3.0 | 2.0 |

All sets: `ablation/ablation_existing_data.csv`. Shift conditions: `../distribution_shift/full_v2/analysis/rates.csv`.

**What each part does**

- **The filter removes collisions and margin violations, and creates deadlock.** Success of U falls by about half.
- **Recovery removes almost all deadlock, but not all failures.** Part of the deadlock becomes "still moving at the time limit".
- **The order is stable.** In the reference and both shift conditions, recovery adds 39 to 43 points of success over the filter alone.
- **PPO without the filter often has the higher success rate.** In the shift reference it succeeds in 93.8 % of episodes, against 86.5 % for SafeNav-RL. It also enters the safety margin in 51.9 % of its episodes.
- **The planner without a policy succeeds more often than SafeNav-RL in all three conditions** (97.3 / 87.0 / 94.3 % against 86.5 / 63.0 / 73.8 %).

### PPO + recovery without the filter: not run

This configuration is not technically meaningful in the present design.

- The recovery planner rolls out the exact *filtered* model. Its candidate manoeuvres are scored on the assumption that the filter limits the speed command.
- Recovery starts when the robot stalls. Without the filter there is no filter-blocked state, which is the main state it was built for.
- Without the filter, planned and executed motion would differ. The safety claim would no longer apply during recovery.

A meaningful version needs a planner that checks collisions itself. That is a new method, not an ablation. **Estimated size if wanted:** 5 agents x 300 scenarios x 3 conditions = 4,500 episodes, plus new planner code and tests. It was not run.

**PPO-Lagrangian under the shifts (corrected agents, `../distribution_shift/full_v2/`).** Success without the filter: 31.1 / 20.0 / 24.8 % in A / B / C, collisions 11.6 / 17.5 / 16.4 %. Success varies strongly between seeds (12–53 % in A). With filter and recovery: 81.3 / 57.7 / 61.1 %.

## 2. Why robots stop

**Test set, 500 episodes per configuration**

| | L off | L on | U off | U on | F off | F on |
|---|---|---|---|---|---|---|
| Self-stops | 184 | 191 | 22 | 34 | 120 | 122 |
| Share of episodes (%) | 36.8 | 38.2 | 4.4 | 6.8 | 24.0 | 24.4 |
| Obstacle on the line to the goal (%) | 91.3 | 92.7 | 100 | 100 | 95.0 | 95.9 |
| Median distance to the nearest margin (m) | 0.82 | 0.81 | 0.38 | 0.43 | 0.36 | 0.42 |
| Stopped within the first 10 steps (%) | 22 | 22 | 9 | 3 | 4 | 5 |

**The self-stops of PPO-Lagrangian (corrected agents)**

- The robot stops by its own command; the filter plays no role (36.8 % without it, 38.2 % with it).
- It stops early and far from obstacles. Median distance to the nearest margin is 0.82 m, about twice that of U and F.
- It roughly faces the goal (median heading error 26 degrees), usually with an obstacle in between.
- Deadlock without the filter is 61.4 % when the straight line to the goal is blocked at the start, and 4.8 % when it is free (difference 56.6 points, interval 39.0 to 73.7). For U the rates are 7.6 % and 0 %.
- Long goals show a similar pattern (63.6 % against 11.6 %). Long goals are also blocked more often, so the two factors cannot be separated here.

So this agent mostly fails to go around obstacles. Version 1 showed the same pattern, so the scaling error did not create it. The data do not show *why* training led there. Two facts limit the reading: the selected checkpoints are early (51k steps in four seeds, 152k in one), and the agents were not tuned.

**Shift conditions, U agents**

- **With the filter, most stops are filter-blocked:** the robot drives up to the margin and is held there (median barrier 0.00 m). Shares of all episodes: 50.4 / 66.5 / 45.4 % in A / B / C.
- **Deadlock needs a blocked line.** With the filter it is 60.7 / 79.2 / 67.2 % when the straight line is blocked and 4.2 / 2.9 / 1.4 % when it is free. Only 24, 7 and 14 of the 300 scenarios have a free line.
- **Detours make it worse.** When the shortest safe path is more than 10 % longer than the straight line, deadlock with the filter is 95.8 / 97.3 / 91.0 %.
- **In C, almost no stopped robot has passed the wall** (about 3 to 4 % with the filter, 9 % without).

PPO's path to the goal is nearly straight. The filter can slow it down but cannot lead it around an obstacle. That is the paper's own explanation of the deadlock. The shift data agree with it.

## 3. What still fails with recovery

| Condition | Success | Episodes with recovery | Activations that make progress | Failures that are still moving | Failures solved by step 800 |
|---|---|---|---|---|---|
| A | 86.5 % | 57.5 % | 92.2 % | 98.5 % | 77.3 % |
| B | 63.0 % | 78.7 % | 92.3 % | 98.0 % | 46.5 % |
| C | 73.8 % | 66.5 % | 95.6 % | 98.0 % | 71.3 % |

- **Recovery is slow, not stuck.** Nearly all remaining failures are still moving at the 400-step limit. With 800 steps, success is 96.9 / 80.2 / 92.5 %.
- **The limit of 400 steps stays the main outcome.** The longer limit is a sensitivity analysis. In B, 19.8 % of the episodes still fail at 800 steps, and 44 of 300 scenarios are solved by none of the five agents.
- **A single activation usually helps, but several are needed.** The average is 1.0 / 1.7 / 1.3 activations per episode. After each one the same policy takes over again and can return to the same place.
- **All failures occur in episodes where recovery was needed.** For U, success without an activation is 100 %. With one, it is 76.5 / 53.0 / 60.6 %.
- **In C, the position of the doorway matters more than its width.** From the nearest to the farthest third, success of SafeNav-RL falls by 49.0 points (39.0 to 58.6). From 1.50 m to 1.80 m it rises by 14.0 points (2.0 to 25.1). The planner without a policy loses 11.1 points with the same displacement.
- **The sensor-built map costs little** in these static scenes: -0.6 / -0.4 / -0.1 points of success, none resolved. Its recovery success is lower (88.1 / 86.1 / 93.7 %).

## 4. Are the two shifts enough?

**Enough for a limited claim.** They test two static layout changes with zero probability under the training generator: closer obstacles, and a wall with one doorway. They support this statement: in these two layouts the gain of recovery over the filter alone stays large, while the absolute success of SafeNav-RL falls.

**Not covered:** moving obstacles, other robots or dynamics, sensor noise, localisation error, other sensors, other workspace sizes, real robots. Moving obstacles were left out because the simulator and the filter's guarantee assume static ones. The word "generalisation" should not be used without this limit.

## 5. Is an extra MPC baseline necessary?

**Useful, but not essential for the present claims.**

- "Planner only" is already a receding-horizon controller. Every 0.5 s it scores 65 control sequences of 4 s with the exact filtered model and applies the best one. It is based on sampling, not on numerical optimisation, and it was not tuned as a competitor.
- It already shows the point an MPC baseline would make: a model-based controller with the exact map succeeds more often than the learned policy with both layers. An optimisation-based MPC could be better still. It could not weaken the paper's main claim, which compares the filter with and without recovery.
- A reviewer may still ask for it. The paper must say that no optimisation-based MPC was tested.
- **If it is wanted:** one controller without training seeds needs 300 x 3 = 900 episodes. The real cost is writing it, checking it and fixing its settings on separate scenarios before the test. No time estimate is given, because nothing comparable was measured.

## 6. Is planner against learned policy a fair comparison?

| Aspect | Planner only | PPO, PPO-Lagrangian | SafeNav-RL |
|---|---|---|---|
| Information | Exact map | Range sensors and goal | Sensors; exact map during recovery |
| Dynamics model | Exact | None at run time | Exact during recovery |
| Training | None | 1 million steps | 1 million steps |
| Scenarios, filter, time limit, scoring | Same | Same (with or without filter) | Same |

- **It is fair as a reference** for what is possible with full information, and it should be reported because it is better than SafeNav-RL.
- **It is not a fair contest between methods.** The information is unequal, and the planner was not tuned.
- The closest comparison with equal information is SafeNav-RL with the sensor-built map against PPO + filter: +42.4 / +40.2 / +38.9 points.
- A planner-only run with the sensor-built map does not exist. Without it, we cannot say how much of the planner's advantage comes from the exact map. That is a limitation to state.

## 7. Sources

`failure_geometry.py`, `failure_test_set.py`, `replay_test_set.py` (3,000 of 3,000 stored episodes reproduced), `ablation_table.py`, `../distribution_shift/failures_shift.py`, `../distribution_shift/analyze_shift.py`.
