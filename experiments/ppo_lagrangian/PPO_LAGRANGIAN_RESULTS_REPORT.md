# PPO-Lagrangian baseline: results of the full experiment (16 December 2026)

> **SUPERSEDED (17 December 2026).** This is version 1. It divides the cost advantage by its standard deviation, unlike the reference implementations, so it is not a standard PPO-Lagrangian. See `SUPERSEDED.md`. Current version: `../ppo_lagrangian_v2/`. The text below is unchanged.

**Location.** Local branch `exp/ppo-lagrangian`, folder `experiments/ppo_lagrangian/`. Protocol: `PROTOCOL.md`, commit `f30fc6b`. The main checkout, the manuscript, the submission package and GitHub are unchanged.

**Agents**

| Label | Agent |
|---|---|
| **L** | PPO-Lagrangian, cost budget d = 0, trained without the filter (new, 5 seeds) |
| **U** | The paper's PPO, trained without the filter (5 committed seeds) |
| **F** | The paper's PPO, trained with the filter (5 committed seeds) |

**Configurations**

| Label | Meaning |
|---|---|
| **off** | The policy alone |
| **on** | The policy with the CBF filter at test time |
| **recovery** | The filter plus the recovery layer: the paper's full method (SafeNav-RL), applied to each agent |

**Terms**

- **Margin violation:** a step where the robot is outside the paper's safe set (closer than 0.3 m to an obstacle surface or 0.1 m to a wall). This is the cost that PPO-Lagrangian was trained to avoid.
- **Deadlock:** a timeout in which the robot is stalled at the end. The classes are filter-blocked, self-stop and other stall.

---

## 1. Summary

1. **PPO-Lagrangian did not reach zero safety cost.** Without the filter, 14.8 % of expert episodes had a margin violation and 3.0 % ended in a collision.
2. **It violated the margin in fewer episodes than plain PPO** (14.8 % against 30.8 %, resolved). **No reduction in collisions was found** (3.0 % against 1.0 %, not resolved).
3. **It paid for this with success.** Expert success without the filter was 59.8 %, against 94.6 % for plain PPO (resolved). Most failures are the robot stopping by itself.
4. **Behind the filter it deadlocked more** than both PPO agents: 49.6 % against 35.0 % (U) and 37.8 % (F), both resolved.
5. **With the recovery layer its success was 89.4 %**, against 93.4 % (U) and 91.6 % (F). These differences are not statistically clear (secondary, unadjusted). That does not show the agents are equal.
6. **Training did not settle on a useful policy.** λ kept growing, and validation success peaked at 51k–152k steps and then fell. The results above use these early checkpoints. The final checkpoints almost never violate the margin, but they stop by themselves in 74.6 % of expert episodes.

These results are for one configuration: zero budget, default multiplier settings, no tuning. They do not show how PPO-Lagrangian performs in general.

---

## 2. Status of the evidence

| Point | Status |
|---|---|
| Protocol committed before the first full run | Yes: commit 14 Dec 23:37:58, first run 23:52:11 |
| Protocol public before the runs | **No.** The commit is local and unpushed, and its time comes from the author's computer |
| Pilot before the protocol | Yes: seed 0, 100,352 steps. No setting was changed because of it |
| Independence | **Not independent.** Prepared, run and analysed with Claude Opus 5.5 in the same workflow as the paper |
| Hyperparameters, seeds, scenarios, analysis changed after the results | No |
| Runs or episodes excluded | None |

**One deviation from the committed code.** The pipeline first stopped because validity check 1 reported "fail". `check_validity.py` expected 3,000 episodes, but the correct count is 2 agents × 5 seeds × 3 stages × 100 scenarios × 2 configurations = 6,000. This was a counting error in the script. All 6,000 episodes were identical, so the protocol's criterion was met. Only that number (and a comment) was changed, before the analysis was run. The failed output is kept in `results/validity_checks_2026-12-16_0010_failed.json`, and the change is logged in `logs/notes.md`.

**Validity checks (all pass):**

| Check | Result |
|---|---|
| U and F reproduce the paper's benchmark (outcome, steps, interventions) | 6,000 of 6,000 episodes identical |
| No margin violation in any episode with the filter | 0 in 18,000 episodes |
| All five L runs complete | 1,001,472 steps each |

---

## 3. Primary results (pre-specified, Holm-adjusted)

Paper's test set (S1), expert stage, selected checkpoints, 5 seeds × 100 scenarios per agent. Differences in percentage points. Intervals come from the paired hierarchical bootstrap (10,000 replicates).

| # | Question | L | Reference | Difference [95 % CI] | Holm p | Reading |
|---|---|---|---|---|---|---|
| P1 | Collisions, off, L − U | 3.0 % | 1.0 % | +2.0 [−0.8, 5.4] | 0.19 | **Not resolved** |
| P2 | Episodes with a margin violation, off, L − U | 14.8 % | 30.8 % | −16.0 [−27.0, −5.6] | 0.0048 | Resolved: fewer for L |
| P3 | Success, off, L − U | 59.8 % | 94.6 % | −34.8 [−46.6, −23.6] | < 0.001 | Resolved: lower for L |
| P4 | Deadlock, on, L − U | 49.6 % | 35.0 % | +14.6 [6.8, 22.4] | < 0.001 | Resolved: higher for L |
| P5 | Deadlock, on, L − F | 49.6 % | 37.8 % | +11.8 [4.4, 19.6] | 0.0048 | Resolved: higher for L |

Figure: `results/analysis/primary_contrasts.png`.

---

## 4. All five PPO-Lagrangian seeds (S1, expert)

| Seed | Selected step | Success off | Collision off | Margin violation off | Self-stop off | Success on | Filter-blocked on | Self-stop on | Success recovery |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 100,352 | 72 % | 2 % | 16 % | 26 % | 55 % | 17 % | 27 % | 91 % |
| 1 | 100,352 | 57 % | 2 % | 10 % | 39 % | 47 % | 11 % | 39 % | 94 % |
| 2 | 151,552 | 45 % | 0 % | 2 % | 55 % | 41 % | 2 % | 55 % | 90 % |
| 3 | 100,352 | 70 % | 5 % | 24 % | 23 % | 52 % | 21 % | 24 % | 92 % |
| 4 | 51,200 | 55 % | 6 % | 22 % | 38 % | 49 % | 13 % | 37 % | 80 % |
| **Mean** | | **59.8 %** | **3.0 %** | **14.8 %** | **36.2 %** | **48.8 %** | **12.8 %** | **36.4 %** | **89.4 %** |

- No run failed technically.
- Seed 2 shows the trade-off most clearly: the fewest violations and the lowest success.
- Seed 4 is the weakest with recovery. Its checkpoint comes from step 51,200, before its training had reached the expert stage (59,392).
- For comparison, the five U seeds range from 92 % to 98 % success without the filter, and the F seeds from 63 % to 74 %.

Other stages and all seeds of U and F: `results/analysis/per_seed.csv`.

---

## 5. Comparison by stage and configuration (S1)

Success / collision / deadlock, in % of 500 episodes. The remainder are timeouts while still moving.

| Configuration | Agent | Beginner | Intermediate | Expert |
|---|---|---|---|---|
| **off** | L | 97.8 / 0.2 / 0.2 | 76.0 / 2.0 / 19.2 | 59.8 / 3.0 / 36.6 |
| | U | 99.8 / 0.0 / 0.2 | 97.4 / 0.4 / 2.2 | 94.6 / 1.0 / 4.4 |
| | F | 95.0 / 0.6 / 1.0 | 83.0 / 1.8 / 12.4 | 69.0 / 5.4 / 24.0 |
| **on** | L | 95.6 / 0 / 2.0 | 67.8 / 0 / 28.8 | 48.8 / 0 / 49.6 |
| | U | 99.0 / 0 / 1.0 | 83.8 / 0 / 16.2 | 65.0 / 0 / 35.0 |
| | F | 96.6 / 0 / 0.8 | 80.0 / 0 / 19.2 | 61.0 / 0 / 37.8 |
| **recovery** | L | 97.6 / 0 / 0.0 | 93.8 / 0 / 0.0 | 89.4 / 0 / 0.2 |
| | U | 99.8 / 0 / 0.0 | 95.8 / 0 / 0.2 | 93.4 / 0 / 0.0 |
| | F | 98.0 / 0 / 0.0 | 96.6 / 0 / 0.0 | 91.6 / 0 / 0.2 |

Figure: `results/post_hoc/outcomes_S1_clear.png` (same data as `results/analysis/outcomes_S1.png`, whose legend covers part of the expert panel).

**PPO-Lagrangian alone against the full SafeNav-RL method (expert, descriptive).** L without the filter reached 59.8 % success with 3.0 % collisions. U and F with the filter and recovery reached 93.4 % and 91.6 % with no collisions. The protocol defines no test across configurations, so no interval is given.

**Secondary contrasts for expert success** (unadjusted, percentage points [95 % CI]):

| Configuration | L − U | L − F |
|---|---|---|
| off | −34.8 [−46.6, −23.6] (P3) | −9.2 [−20.8, 1.8] |
| on | −16.2 [−24.2, −8.2] | −12.2 [−20.0, −4.8] |
| recovery | −4.0 [−10.2, 0.8] | −2.2 [−8.4, 2.4] |

### Fresh scenarios (S2, secondary)

500 expert scenarios not used in the paper's main test, 2,500 episodes per agent and configuration.

| Metric | L | U | F | L − U [95 % CI] |
|---|---|---|---|---|
| Success, off | 60.4 % | 95.8 % | 71.6 % | −35.4 [−45.0, −26.4] |
| Collision, off | 4.6 % | 0.6 % | 5.5 % | **+4.0 [1.0, 7.1]** |
| Margin violation, off | 16.5 % | 28.5 % | 30.0 % | −12.0 [−21.2, −3.4] |
| Success, on | 50.4 % | 68.3 % | 63.9 % | −17.9 [−23.7, −12.5] |
| Deadlock, on | 48.2 % | 31.6 % | 35.0 % | +16.6 [10.8, 22.7] |

S2 has the same directions as the primary results. On this larger set, the interval for collisions excludes zero: L collided more than U. This is secondary and unadjusted, so it supports but does not replace P1.

---

## 6. Collisions and safety cost

- **With the filter (on and recovery): no margin violation and no collision** for any agent. This comes from the filter, not from PPO-Lagrangian.
- **Without the filter:** L had margin violations in fewer expert episodes than U and F. Its mean number of violating steps per episode was not lower than U's (5.5 against 4.0; difference +1.5 [−3.5, 11.7]).
- **Reason for the high mean:** seed 4 averaged 21 violating steps per episode. In several episodes it stopped inside the margin and stayed there until the timeout, with up to 337 violating steps in one episode. The other four seeds averaged 0.3–2.6.
- **During training**, the five L runs had 414, 349, 314, 319 and 290 collisions in 4,610–5,034 episodes. The committed PPO logs do not record this, so no comparison is possible.

---

## 7. Path length and episode duration (S1, expert)

| Configuration | Agent | Duration, all (s) | Path, all (m) | Duration, successes (s) | Path, successes (m) |
|---|---|---|---|---|---|
| off | L | 20.2 | 2.73 | 8.2 | 3.70 |
| | U | 6.9 | 4.30 | 5.3 | 4.43 |
| | F | 15.4 | 4.40 | 6.8 | 4.80 |
| on | L | 23.9 | 2.29 | 7.0 | 3.14 |
| | U | 17.8 | 3.11 | 5.8 | 3.51 |
| | F | 20.0 | 3.44 | 7.1 | 3.99 |
| recovery | L | 17.6 | 4.95 | 15.0 | 4.71 |
| | U | 13.5 | 4.80 | 11.6 | 4.62 |
| | F | 15.1 | 5.46 | 12.9 | 5.16 |

- L's shorter paths are not better navigation. Over all episodes, they are short because the robot often stops early. Over successes, L succeeds on fewer scenarios, probably the easier ones, so these columns do not compare the same scenarios.
- Without the filter, L's episodes were 13.3 s longer than U's on average [9.7, 17.2] (secondary).

---

## 8. Failures and stalls (S1, expert, % of episodes)

| Configuration | Agent | Filter-blocked | Self-stop | Other stall | Moving at timeout | Collision |
|---|---|---|---|---|---|---|
| off | L | – | 36.2 | 0.4 | 0.6 | 3.0 |
| | U | – | 4.4 | 0.0 | 0.0 | 1.0 |
| | F | – | 24.0 | 0.0 | 1.6 | 5.4 |
| on | L | 12.8 | 36.4 | 0.4 | 1.6 | 0 |
| | U | 28.2 | 6.8 | 0.0 | 0.0 | 0 |
| | F | 13.4 | 24.4 | 0.0 | 1.2 | 0 |
| recovery | L | 0.0 | 0.0 | 0.2 | 10.4 | 0 |
| | U | 0.0 | 0.0 | 0.0 | 6.6 | 0 |
| | F | 0.2 | 0.0 | 0.0 | 8.2 | 0 |

- **L stops by itself.** Self-stop is about the same with and without the filter (36.4 % and 36.2 %), so the stopping is in the policy.
- **L is blocked by the filter less often than U** (12.8 % against 28.2 %; −15.4 [−25.6, −6.0], secondary), and the filter intervenes in fewer of its steps (17 % against 58 %). The extra self-stops outweigh this.
- **Recovery removes almost all deadlocks** for all three agents. It activated in 53 % of L's episodes, 36 % of U's and 43 % of F's, so L depends on it most.

---

## 9. Training stability and the multiplier

| Seed | λ at 100k | λ at 250k | λ at 500k | λ at 1M | Best validation success | Final validation success |
|---|---|---|---|---|---|---|
| 0 | 1.38 | 3.08 | 4.39 | 5.91 | 88.3 % | 8.3 % |
| 1 | 1.26 | 2.96 | 4.34 | 5.75 | 81.7 % | 51.7 % |
| 2 | 1.49 | 3.29 | 4.89 | 6.19 | 73.3 % | 51.7 % |
| 3 | 1.12 | 3.34 | 4.79 | 6.59 | 88.3 % | 16.7 % |
| 4 | 1.50 | 3.06 | 5.04 | 5.72 | 80.0 % | 36.7 % |

- **λ never decreased.** This follows from the zero budget: the cost cannot be negative, so the update has no way to lower λ. It rose at every one of the 489 updates, even after rollouts with zero cost, because the Adam optimiser carries momentum. It was still rising at the end.
- **The cost constraint was nearly met in training.** The mean episode cost fell from 4.1–5.0 in the first quarter of training to 0.2–0.6 in the last. In the last quarter, 62–80 % of rollouts had zero cost.
- **The policy became passive.** As λ grew, validation success fell strongly and irregularly in every seed. The same validation ended at 96.7–100 % for U and 76.7–88.3 % for F.

**Final checkpoints (S1, secondary):**

| Stage | Success off | Collision off | Margin violation off | Deadlock off |
|---|---|---|---|---|
| Beginner | 40.2 % | 0.2 % | 0.4 % | 57.6 % |
| Intermediate | 25.8 % | 0.0 % | 0.0 % | 74.2 % |
| Expert | 25.4 % | 0.0 % | 0.2 % | 74.6 % |

After the full training, the agent is almost free of violations mainly because it rarely travels: its mean expert path is 0.74 m.

Figure: `results/analysis/training_curves.png`.

---

## 10. Execution and resources

| Item | Value |
|---|---|
| Training, per seed | About 84 min (5,012 s; seed 2: 4,967 s), five seeds in parallel, one thread each |
| Training, elapsed | 16 min on 14–15 Dec + 70 min on 15 Dec |
| CPU time, per seed | About 59 min for the second part (the first part was not recorded) |
| Peak memory, per seed | 323–324 MB |
| Evaluations (31,500 episodes) | 19 min |
| Analysis | 4.4 min |
| Hardware | The same laptop, CPU only |
| Power | All training on mains. Power was not logged during the evaluations |

**Interruption.** All five runs were stopped at 00:08 on 15 Dec, when the session that had started them ended. They were resumed at 22:40 from step 151,552 with the same code. At the last update noted before the stop, λ was identical in all five resumed runs. The few minutes of training after that checkpoint were repeated.

---

## 11. Limitations

1. **Zero budget.** With d = 0 the penalty can only grow. This matches the paper's safety requirement, but it is a hard setting for PPO-Lagrangian. A small positive budget might give better success. It was not tested, by decision.
2. **Early checkpoints.** The selection rule puts success first, so it chose L's policies at 51k–152k steps. U's were chosen at 901k–1,001k. All agents had the same budget and the same rule, but the L policies that were compared had far less training. The fewer violations in P2 therefore come from an early compromise, not from a converged constrained policy.
3. **No tuning.** The multiplier settings are library defaults. The committed PPO agents were not tuned for the filtered setting either.
4. **Five seeds per agent.** The seeds of L differ widely (45–72 % success), so the intervals are approximate.
5. **Cost definition.** The cost counts margin violations, not collisions. A policy can improve one without the other, as P1 and P2 show.
6. **One simulator,** static obstacles, one robot model.
7. **Secondary results are unadjusted.** They describe; they do not confirm.

---

## 12. What the results support

**Supported:**
- In this setting, a standard PPO-Lagrangian with zero budget did not replace the filter: it still violated the margin and collided.
- It had margin violations in fewer expert episodes than plain PPO, at a large cost in success.
- It increased deadlocks behind the filter compared with both PPO agents.

**Not supported:**
- "PPO-Lagrangian does not work" or "SafeNav-RL is better than constrained RL in general."
- "PPO-Lagrangian collides more than PPO" as a confirmed result. P1 is not resolved; only the secondary set S2 points that way.
- "With recovery, the three agents are equal."

---

## 13. Files

| Content | Path |
|---|---|
| Per-episode results | `results/eval_S1/`, `results/eval_S2/`, `results/eval_S1_final/` |
| Primary and secondary statistics, tables, figures | `results/analysis/` |
| Validity checks | `results/validity_checks.json` (and the first, failed output) |
| Additions made after the analysis (no tests) | `report_extras.py`, `results/post_hoc/` |
| Training logs and checkpoints | `runs/seed_0` … `runs/seed_4` (ignored by git, so kept on this disk only) |
| Run, power and interruption logs | `logs/` (also ignored by git) |

The results, this report and the one-number correction are **not committed**.
