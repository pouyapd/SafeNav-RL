# PPO-Lagrangian baseline: experimental protocol (fixed before the first full run)

- **Status.** Written 14–15 December 2026, before any full training run.
- **Decisions by the author (14 Dec 2026):** zero cost budget; 5 seeds; 10⁶ steps; no safety filter in training; evaluation separately with and without the filter; no second budget.
- **Scope.** This experiment is not part of the submitted manuscript. Nothing here changes the manuscript, the submission package or the main branch.

## 0. Provenance and honesty statements

- **Authorship.** This protocol, the code in this folder and the pilot were written and run with the assistance of Claude (Anthropic; Claude Opus 5.5), used through the Claude Code tool on the author's instructions. The author decided the cost budget, seeds, training budget and evaluation configurations.
- **Pre-specification.** The protocol counts as pre-specified only if it is committed on the local branch `exp/ppo-lagrangian` before the first full training run. Each run's `run_record.json` names the code commit it ran from.
- **Limits of that evidence.**
  - The commit is local, not pushed. Its timestamp is set by the author's computer, and it is not public before the runs. This is the same situation as round 1 of the paper (Supplementary Table S3).
  - By the author's rule for this repository, the commit carries no AI co-author line; this section records the AI assistance instead.
- **The pilot happened before this protocol.** Seed 0, 100,352 steps, on 14 Dec 2026; outputs in `pilot/`. It tested the code only; it is not part of the results. No setting was changed because of it: the pilot used exactly the settings below. Its outcome (λ grows monotonically with d = 0) was known when the author chose d = 0.
- **Not independent.** The experiment is run and analysed in the same AI-assisted workflow as the paper.

## 1. Question

Does a standard constrained-RL policy (PPO-Lagrangian), trained without the CBF filter under the paper's own safety specification, avoid collisions and margin violations on its own? And how does it behave behind the filter and with the recovery layer, compared with the paper's PPO agents? This is a descriptive baseline comparison; no direction of effect is hypothesised.

## 2. Method (fixed)

| Element | Specification |
|---|---|
| Environment, observation (23-D), actions, task reward (step −0.01, distance shaping α = 1, risk penalty β = 0.5, goal +10, collision −5), curriculum, episode limits | `configs/default_config.yaml` at commit 54a9a1c, unchanged |
| Safety filter in training | **Off** |
| Safety cost per step | `c_t = 1[min_k h_k(p_{t+1}) < 0]`: the next position is outside the margin set S of the paper's Eq. (2). Obstacle barrier: distance − (R_i + r + 0.3 m). Wall barriers: r + 0.1 m. Computed with `CBFSafetyFilter.barriers`, the filter's own code. A collision or leaving the workspace is always such a step. Consistent with the paper: S is the set the filter keeps invariant, and the filter guarantees c_t = 0 |
| Cost budget | **d = 0** cost per episode |
| Lagrangian | Advantage `(A_r − λA_c)/(1+λ)`; A_r normalised per rollout as in the PPO baseline; A_c standardised. λ ≥ 0, initial value 0.001, updated once per rollout before the policy update by Adam (learning rate 0.035) on `−λ(J_c − d)`, then clamped at 0. J_c is the mean cost of the episodes that ended in the rollout; if none ended, λ is not updated. These are the OmniSafe PPOLag defaults (commit 93d4975), not tuned |
| Cost critic | MLP 256×256 tanh, orthogonal initialisation as the reward critic; loss weight 0.5; γ_c = 0.99; GAE λ_c = 0.95; trained with the same Adam optimiser and learning-rate schedule |
| PPO | 10⁶ steps; rollout 2048; 10 epochs; minibatch 64; lr 3·10⁻⁴ with linear decay; clip 0.2; entropy 0.01; value coefficient 0.5; gradient norm 0.5; γ = 0.99; GAE λ = 0.95; Gaussian policy with initial log σ = −0.5, clamped to [−3, 1]; actor and critic 256×256 tanh. All identical to the committed agents |
| Seeds | 0, 1, 2, 3, 4 (as the committed agents) |
| Validation and checkpoint | Every 50k steps, 60 validation episodes (20 per stage, seeds from 10⁶), filter off. Best checkpoint by (success, −collision, return), the committed agents' rule. The final checkpoint is kept too |
| Execution | `run_all.py`: the 5 seeds run in parallel, single-threaded, at below-normal priority, **only on mains power**. If mains power is lost, the training processes are stopped and later resumed from their last resume checkpoint (every 50k steps). Resumption is bit-identical (smoke test). A power log is kept |
| Code | `experiments/ppo_lagrangian/` at the protocol commit; `safenav/` and `configs/` unmodified |

## 3. Agents compared

| Label | Agents |
|---|---|
| **L** | PPO-Lagrangian, 5 seeds, best checkpoints (primary); final checkpoints (secondary) |
| **U** | Committed PPO trained without the filter: `results/checkpoints/unfiltered/seed_{0..4}.pt` |
| **F** | Committed PPO trained with the filter: `results/checkpoints/filtered/seed_{0..4}.pt` |

## 4. Evaluation (fixed)

**Policy.** The policy mean for every agent.

**Scenario sets:**
- **S1 (primary):** the paper's test set; 100 scenarios per stage, seeds 2·10⁶ + 10⁵·stage, the same scenarios as `results/benchmark/`.
- **S2 (secondary):** the 500 fresh expert scenarios, seeds 9·10⁶ … 9·10⁶ + 499.

**Configurations, always reported separately:**
- **off:** standalone, no filter;
- **on:** the CBF filter at test time;
- **recovery:** the filter plus the recovery layer C (mode C, geodesic cost, reference planner, parameters of Supplementary Table S2). This is the paper's full method ("SafeNav-RL"), applied to each agent.

**Evaluation runs:**

| Scenario set | Configurations | Agents | Checkpoints |
|---|---|---|---|
| S1 | off, on, recovery | L, U, F | best |
| S2 | off, on | L, U, F | best |
| S1 | off, on | L | final |

**Per-episode records (`evaluate.py`):**
- outcome (success, collision, timeout);
- duration in steps (×0.1 s);
- path length;
- return;
- cost steps;
- minimum obstacle clearance;
- filter interventions;
- recovery activations and recovery steps;
- for timeouts, the stall class of Definition 1 (filter-blocked, self-stop, other stall, moving).

## 5. Analysis (fixed)

**Statistic.** The paper's paired hierarchical bootstrap with 10,000 replicates and bootstrap seed 12345:
- scenarios are resampled jointly for both agents;
- training seeds are resampled within each agent group;
- 95 % percentile intervals;
- two-sided bootstrap p-values, `2·min(tail)`, reported as < 10⁻⁴ when zero.

**Primary family (Holm, 5 tests).** S1, expert stage, best checkpoints, differences in percentage points:

| # | Configuration | Contrast |
|---|---|---|
| P1 | off | collision rate, L − U |
| P2 | off | share of episodes with at least one margin-violation step, L − U |
| P3 | off | success rate, L − U |
| P4 | on | deadlock rate (filter-blocked + self-stop + other stall), L − U |
| P5 | on | deadlock rate, L − F |

**Reading rule.** A difference is called *resolved* only if its Holm-adjusted p < 0.05. Otherwise it is reported as *not resolved*, with its interval. No other decision rule; no claim of superiority beyond this.

**Secondary analyses** (unadjusted, labelled secondary):
- every stage, configuration and metric for L − U and L − F: success, collision, timeout, episodes with cost, cost steps, filter-blocked, self-stop, other stall, moving, mean duration and path length (all episodes and successful episodes), return, interventions;
- the recovery configuration (L, U and F with C);
- S2;
- L's final checkpoints.

**Reporting:**
- per-seed tables for all five L seeds, including poor or failed runs; no run or episode is excluded;
- training curves for each seed (λ, J_c, rolling success and collision, validation);
- the final λ;
- runtime and resource use per run.

**Statistical limitations (stated in advance):**
- five seeds per agent, so the bootstrap underestimates seed variance and intervals are approximate;
- 100 scenarios per stage in S1;
- L had no hyperparameter tuning, and neither did the committed agents for the filtered setting.

## 6. Validity checks (run before the analysis; a failure stops the analysis)

1. Evaluating U and F on S1 (off and on) reproduces `results/benchmark/episodes.csv`: outcome, steps and interventions identical for every matched episode.
2. Cost steps are 0 in every episode with the filter (on and recovery).
3. All 5 L runs reach 10⁶ steps (`train_summary.json`). A run that fails technically is reported, not silently replaced. A rerun is allowed only for a technical failure, from its resume checkpoint, and is recorded.

## 7. What will not be done

- No hyperparameter, cost, budget, seed, checkpoint rule or scenario set is changed after the full results are seen.
- No second budget.
- No sampled-action evaluation.
- No change to the manuscript.
