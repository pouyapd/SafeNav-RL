# PPO-Lagrangian baseline, corrected version: results (17 December 2026)

Read `PROTOCOL_AMENDMENT.md` first. Version 1 (`../ppo_lagrangian/`) is superseded and kept unchanged. No version-1 number enters a comparison here, except in section 4 (before and after).

**L** = PPO-Lagrangian, zero cost budget, trained without the filter. **U** / **F** = the paper's PPO agents, trained without / with the filter. Five seeds each. Expert stage, policy mean.

## 1. Summary

1. **The correction did not change any of the five primary conclusions.** The scaling error therefore does not explain the weak results of version 1.
2. **The constraint reduced margin violations, but not to zero** (15.2 % against 30.8 % of episodes).
3. **It cost much success** (55.4 % against 94.6 % without the filter). Most failures are self-stops.
4. **No reduction in collisions was found.** On the fresh scenarios L collided more often than U (7.3 % against 0.6 %; secondary, unadjusted).
5. **Behind the filter, L deadlocked more than both PPO variants.** With the recovery layer it had no deadlock, and 88.8 % success.

These results are for one setting: zero budget, default multiplier, no tuning. They do not show how PPO-Lagrangian performs in general.

## 2. Validity

| Check | Result |
|---|---|
| U and F reproduce the stored benchmark | 6,000 of 6,000 episodes identical |
| Margin violations with the filter | 0 in 18,000 episodes |
| Training runs complete | 5 of 5, 1,001,472 steps each |
| Runs or episodes excluded | none |
| Numbers recomputed from the raw files by a second script | 271 of 271 checks pass (`paper_draft/revision_5/verify_lagrangian_r5.py`) |

**Not blind.** The version-1 results were known when version 2 was planned. The protocol and this version were committed locally, not publicly.

## 3. Primary results (test set, Holm-adjusted)

| # | Outcome | L | Reference | Difference [95 % CI] | Holm p | Resolved | Version 1 |
|---|---|---|---|---|---|---|---|
| P1 | Collision, no filter | 5.6 | U 1.0 | +4.6 [−0.2, 11.2] | 0.083 | no | +2.0 [−0.8, 5.4], no |
| P2 | Margin violation, no filter | 15.2 | U 30.8 | −15.6 [−26.4, −4.8] | 0.008 | yes | −16.0 [−27.0, −5.6], yes |
| P3 | Success, no filter | 55.4 | U 94.6 | −39.2 [−49.2, −29.6] | < 0.001 | yes | −34.8 [−46.6, −23.6], yes |
| P4 | Deadlock, with filter | 52.4 | U 35.0 | +17.4 [10.8, 24.6] | < 0.001 | yes | +14.6 [6.8, 22.4], yes |
| P5 | Deadlock, with filter | 52.4 | F 37.8 | +14.6 [7.6, 22.2] | < 0.001 | yes | +11.8 [4.4, 19.6], yes |

**Fresh scenarios (secondary, unadjusted), L − U without the filter:** success −36.9 [−45.0, −28.7]; collisions +6.6 [2.4, 11.3]; margin violations −8.7 [−19.5, 1.3], so the reduction seen on the test set is not confirmed there.

## 4. Before and after the correction

| Outcome (%) | Version 1 | Version 2 | Difference [95 % CI] |
|---|---|---|---|
| Test set, no filter: success | 59.8 | 55.4 | −4.4 [−15.8, 7.2] |
| Test set, no filter: collision | 3.0 | 5.6 | +2.6 [−3.0, 9.4] |
| Test set, no filter: margin violation | 14.8 | 15.2 | +0.4 [−10.8, 11.8] |
| Test set, filter: success | 48.8 | 46.2 | −2.6 [−8.6, 3.6] |
| Test set, filter: deadlock | 49.6 | 52.4 | +2.8 [−3.4, 9.0] |
| Test set, filter + recovery: success | 89.4 | 88.8 | −0.6 [−8.6, 6.8] |
| Fresh set, no filter: success | 60.4 | 58.9 | −1.5 [−12.9, 10.4] |
| Last checkpoint, no filter: success | 25.4 | 33.4 | +8.0 [−1.8, 18.6] |

Descriptive and unadjusted. The intervals are wide: an effect of several points in either direction remains possible. All values: `results/comparison_v1_v2/`.

## 5. Training

| Seed | Selected step (v1 → v2) | Validation success, selected / last (v2) | λ, selected / last (v2) | Cost per episode, last quarter (v1 → v2) |
|---|---|---|---|---|
| 0 | 100,352 → 51,200 | 85 / 48 % | 0.59 / 8.10 | 0.30 → 1.09 |
| 1 | 100,352 → 51,200 | 75 / 65 % | 0.50 / 6.88 | 0.49 → 0.80 |
| 2 | 151,552 → 51,200 | 90 / 33 % | 0.61 / 6.97 | 0.49 → 0.67 |
| 3 | 100,352 → 151,552 | 75 / 58 % | 2.12 / 8.32 | 0.60 → 0.98 |
| 4 | 51,200 → 51,200 | 75 / 47 % | 0.67 / 7.80 | 0.24 → 0.92 |

- **The zero budget was never met.** λ never fell, and the last quarter of training still had 0.7 to 1.1 violating steps per episode (with sampled actions).
- **Validation success fell after the first checkpoints.** The fixed rule therefore selected early ones. In four seeds the agent had not yet reached the expert stage of the curriculum at that point.
- **Last checkpoints:** no collisions and 0.2 % margin violations without the filter, but 33.4 % success and 66.6 % self-stops.
- **Exploration noise reached its upper limit** late in training in seeds 1, 2 and 3. The entropy bonus is that of the paper's PPO agents and differs from OmniSafe. Whether this matters was not tested.

Curves: `results/comparison_v1_v2/training_curves_v1_v2.pdf`. Logs and selected checkpoints of both versions: `training_records/`. Hashes of all checkpoints: `training_records/CHECKPOINT_SHA256SUMS.txt`. The final checkpoints are not in the repository.

## 6. What may be claimed

- **Supported:** in this setting, a zero-budget PPO-Lagrangian did not replace the filter. It kept violations and lost success, and its failures were mostly self-stops.
- **Not supported:** that PPO-Lagrangian fails in general; that the constraint *causes* self-stops; that the two versions are equal.

The runs used mains power throughout. Training took 84 minutes for the five seeds in parallel. Prepared with Claude Code (Claude Opus 5.5) on the author's instructions.
