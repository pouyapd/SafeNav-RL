# Audit of the PPO-Lagrangian experiment

17 December 2026. Nothing was retrained. Scripts: `cost_advantage_scale.py`, `ppo_lagrangian_selection.py`, `replay_test_set.py`, `failure_test_set.py`.

## 1. Main finding: the agent is not a standard PPO-Lagrangian

**Our trainer scales the cost advantage differently from the method it claims to follow.**

| | Cost advantage used in the policy update |
|---|---|
| Our code (`ppo_lagrangian.py`, `_ppo_update`) | (A_c − mean) **/ standard deviation** |
| OmniSafe, commit 93d4975 (`vector_onpolicy_buffer.py`, line 136) | A_c − mean |
| OpenAI safety-starter-agents (`buffer.py`, lines 71–73) | A_c − mean, with the comment "Center, but do NOT rescale advantages for cost gradient" |

Our protocol and README call our version an "OmniSafe default". That is wrong. The OmniSafe option is called `standardized_cost_adv`, but it only subtracts the mean. I made this error when I wrote the code.

**Why it matters.** When a rollout has almost no cost, the cost advantage is mostly error of the cost critic. Its standard deviation is then small, and dividing by it magnifies that error.

- I rolled out the five final agents (5 rollouts each). In the 20 of 25 rollouts without any violation, the division magnified the cost term 4 to 154 times (median 24).
- In the last quarter of training, 62–80 % of rollouts had zero cost, and λ was 5–6.6. The cost term then had about 6 times the weight of the reward term. With the reference scaling, the same rollouts give a ratio of about 0.04 to 1.6.
- Early in training the critic error is about 1 to 1.6, so the division changes little there. The *selected* checkpoints (51k–152k steps) are therefore probably less affected than the final ones. This was not measured directly, because early cost critics were not stored.

**What is not shown.** I have not shown that the scaling *caused* the loss of success. Only a corrected training run can show that.

**Consequence.** The results are real and reproducible for the agent that was trained. They must not be reported as results of PPO-Lagrangian. This affects the results report of 16 December and the cells `L` and `Lfinal` of the distribution-shift experiment. It does not affect PPO, the filter, SafeNav-RL, the planner or the primary tests of the shift experiment.

## 2. Checkpoint selection

| | PPO (U) | PPO with filter (F) | L |
|---|---|---|---|
| Validation | every 50k steps, 60 episodes, 20 times | same | same |
| Rule | highest success, then fewest collisions, then return | same | same |
| Filter in validation | off | on (as in training) | off |
| Selected steps | 901k–1,001k | 100k–1,001k | 51k–152k |
| Validation success, selected | 100 % | 87–92 % | 73–88 % |
| Validation success, last | 97–100 % | 77–88 % | 8–52 % |

**Why the steps differ so much.** The rule is the same; the learning curves are not. Mean validation success of U rises to 99 % and stays there. For L it peaks at 79 % at 100k steps and falls to 33 %. "Highest success first" therefore picks the last U checkpoints and the early L ones.

**At equal training steps, L and U are alike.** At the steps where L was selected, mean validation success was 82.3 % for L, 82.0 % for U and 74.0 % for F (60 episodes per agent, descriptive). The selected L agents are thus close to early PPO agents, with λ between 0.7 and 2.3. The large gap to the selected U agents comes mostly from what happens after that point: U keeps improving and L gets worse.

**The rule ignores safety cost.** Validation recorded success and collisions, not margin violations. For a constrained method, this rule prefers early checkpoints with a small λ. The final checkpoints are reported as well, for this reason.

## 3. λ, success and deadlock

- **λ never fell in any run.** With a zero budget the cost can never be below the limit, so λ has no way down. It ended at 5.7–6.6.
- **Cost fell, and success fell with it.** Mean episode cost (five seeds) was 7.5 between 50k and 100k steps and 0.4 in the last quarter.
- **The failure is stopping, not colliding.** 36.2 % of the expert test episodes without the filter are self-stops. Details are in `FAILURE_AND_ABLATION_ANALYSIS.md`.

## 4. Is the comparison fair?

| Aspect | Assessment |
|---|---|
| Environment, network, steps, seeds, validation, selection rule | Same for all agents |
| Scenarios, limits, outcome definitions | Same |
| Tuning | None for L; PPO was not tuned for the filtered setting either |
| Safety information in training | L gets a margin cost; U has the risk term of the reward only |
| Cost budget | One value (0), by decision. A hard setting for the method |
| **Implementation** | **Not equal to the reference. The comparison is fair to our variant, not to PPO-Lagrangian** |

## 5. Proposed remedy (not run; needs your approval)

1. Change one line: `adv_c = self.cadv - self.cadv.mean()`. Write a dated amendment first. Keep the old runs.
2. Retrain the five seeds with everything else unchanged. Keep cost critics and checkpoints at every validation, and record margin violations in validation.
3. Repeat the test-set evaluations and the four L cells of the shift experiment. Keep both variants in the results.

**Measured machine time of the first run on this laptop:** 84 min for training (five seeds in parallel), 19 min for the evaluations, 4 min for the analysis. The shift cells are 18,000 of 45,900 episodes.

**Risk of bias.** The old results are known, so the corrected run cannot be called blind. The fix is defined by the two reference implementations, not by our results.

**Until then** the manuscript reports this agent in the supplement as "zero-budget Lagrangian variant with rescaled cost advantages", and it draws no conclusion about PPO-Lagrangian.
