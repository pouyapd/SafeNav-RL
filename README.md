<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <img alt="SafeNav-RL: safe reinforcement learning for 2D robot navigation" src="docs/assets/banner-light.svg" width="100%">
</picture>

<p align="center">
  <a href="https://github.com/pouyapd/SafeNav-RL/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/pouyapd/SafeNav-RL/actions/workflows/tests.yml/badge.svg"></a>
  <img alt="Python 3.10 and 3.12" src="https://img.shields.io/badge/python-3.10%20%7C%203.12-3776ab">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2ea043"></a>
  <img alt="Scope: simulation only" src="https://img.shields.io/badge/scope-simulation%20only-6e7681">
</p>

<p align="center">
  <a href="https://pouyapd.github.io/SafeNav-RL/">Project page</a> ·
  <a href="#current-status">Status</a> ·
  <a href="#key-results">Key results</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#follow-up-experiments">Follow-up experiments</a> ·
  <a href="#manuscript-and-literature-review">Manuscript</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#limitations-and-open-evidence">Limitations</a>
</p>

**SafeNav-RL studies why learned navigation policies get stuck behind a safety filter.** A control-barrier-function (CBF) safety filter can make a reinforcement-learning (RL) policy collision-free, but it does not make it reach the goal: a robot that may never approach an obstacle can also stall in front of it. This repository contains a reproducible 2D testbed for that problem:
- a simulator with a range sensor;
- PPO agents and two classical controllers;
- a discrete-time CBF speed filter, with a proof of what it guarantees;
- a seeded benchmark;
- an analysis that separates two stall mechanisms;
- an opt-in recovery layer that plans multi-step manoeuvres at stalls, with the filter unchanged;
- tests outside the training distribution and a PPO-Lagrangian baseline.

Everything is simulation. The accompanying manuscript **has not been peer reviewed**. Its current version is revision 5 of December 2026 ([`paper_draft/revision_5/final_manuscript.pdf`](paper_draft/revision_5/final_manuscript.pdf)); the earlier draft [`paper_draft/manuscript.pdf`](paper_draft/manuscript.pdf) is kept unchanged for reference.

## The research problem

Safety filters are a common way to make learned controllers usable in safety-critical settings. For model-based controllers, it is known that CBF filters can create undesired stable equilibria (deadlocks) on the boundary of the safe set. For a *learned* policy the picture is less clear:
- the policy may have been trained with the filter in the loop;
- it sees noisy observations, not the true state;
- its behaviour near obstacles is learned, not designed.

**Question.** By which mechanisms do learned navigation policies deadlock behind a CBF filter, and does the way the policy was trained change the mechanism?

**What this repository contributes.** These claims are restricted to what the saved results support; see [`paper_draft/revision_5/final_manuscript.pdf`](paper_draft/revision_5/final_manuscript.pdf), Section 1.
- **Elementary properties of the one-step speed filter for a unicycle.** One-step safety does not depend on the turn rate, so heading changes keep the guarantee. Near the keep-out boundary, the headings that allow motion collapse to a half-plane. These follow directly from the model and are not new theory; they explain which remedies can work.
- **A diagnostic procedure for this setting.** It checks every failure against a geometric feasibility oracle and classifies every timeout as *blocked by the filter* or *stopped by the policy*. It reports uncertainty over both training seeds and test scenarios.
- **Evidence that two stall mechanisms exist and depend on training.** The evidence comes from ten PPO agents and three classical controllers. It was replicated in pre-registered evaluations on 500 previously unused scenarios and on a corrected scenario generator.
- **Evidence that removing one mechanism produces the other.** In pre-registered training experiments, the published correction penalty, a Beta policy and a reward without the risk term each removed self-stops, wholly or in part. Filter-blocked stalls took their place, and total deadlock hardly changed.
- **Evidence on planning-based recovery and its limits.** With the filter unchanged, a recovery layer that plans multi-step manoeuvres at stalls removed almost all deadlock in three pre-specified rounds, without collisions. Its gain over the filter alone stayed large in two layout types outside the training distribution, although success itself fell. It needs a global shortest-path cost and a correct map, and the planner without the learned policy performed better still.

It does **not** propose a new safety filter or a new training algorithm. The correction penalty tested in E1 is the established method of Pizarro Bejarano et al. (RA-L 2025), used here as a baseline.

## Current status

| Stage | Work | Where |
|---|---|---|
| **Completed** | benchmark: 10 PPO agents (5 seeds, trained with and without the filter) and 2 baselines × 300 seeded test scenarios | [`results/`](results/) |
| **Completed** | stall taxonomy (filter-blocked vs. self-stop), threshold and window sensitivity | [`research/audit_outputs/`](research/audit_outputs/) |
| **Completed, pre-registered** | replication on 500 unused scenarios; test-time heading escape; final vs. selected checkpoints | [`research/experiments/lightweight/`](research/experiments/lightweight/README.md) |
| **Pilot only** | E1 pilot: correction penalty vs. control, 1 seed × 150k steps per arm. **Inconclusive**, supports no claim | [`research/experiments/e1_pilot/`](research/experiments/e1_pilot/README.md) |
| **Completed, pre-registered** (2026-11-08) | **E1a**: correction penalty vs. control, 5 seeds × 300k steps per arm. Primary result **null** | [`research/experiments/e1a/`](research/experiments/e1a/README.md) |
| **Completed, pre-registered** (2026-11-08) | **E3**: corrected scenario generator, 1,000 scenarios per stage. **E4**: cause of self-stops (Beta policy and risk-free reward, 5 seeds × 300k steps each) | [`research/experiments/round2/`](research/experiments/round2/README.md) |
| **Completed** (2026-11-08) | DWA-style local planner (tuned on validation scenarios, then frozen); exploratory filter-aware variant | same |
| **Completed, pre-registered** (2026-11-14) | **Round 3**: deadlock recovery by multi-step planning with the filter unchanged (5 methods × 10 agents × 500 unused scenarios); mechanism analysis (exploratory); independent audit of round 2 | [`research/experiments/round3/`](research/experiments/round3/PROTOCOL.md) |
| **Completed, pre-registered** (2026-11-17) | **Round 4**: audit of round 3; an equivalent, faster planner and a latency test; robustness of the recovery layer (6 conditions × 10 agents × 200 unused scenarios); baselines without the learned policy; timeout analysis (exploratory) | [`research/experiments/round4/`](research/experiments/round4/PROTOCOL.md) |
| **Prepared, not submitted** (2026-11-17) | Manuscript revised for submission (title, 250-word abstract, method section, contributions, discussion); supplementary material; submission package; internal Q1 readiness review. Decision: nearly ready; only author-side items remain | [`paper_draft/q1_readiness_review.md`](paper_draft/q1_readiness_review.md) |
| **Completed, pre-specified** (2026-12-17) | **Round 5**: two static layout shifts outside the training distribution, 300 scenarios each, 45,900 episodes. The protocol was committed locally and was not public before the results | [`experiments/distribution_shift/`](experiments/distribution_shift/PROTOCOL.md) |
| **Completed, not blind** (2026-12-17) | **PPO-Lagrangian baseline**: zero cost budget, 5 seeds × 1M steps. The first version had a scaling error and is superseded; the corrected version was planned after its results were known | [`experiments/ppo_lagrangian_v2/`](experiments/ppo_lagrangian_v2/RESULTS_REPORT.md) |
| **Prepared, not peer reviewed** (2026-12-17) | Manuscript revision 5: adds the layout-shift experiment and the corrected PPO-Lagrangian baseline, and corrects the obstacle counts of the dense sets (placed, not requested). Two scripts recompute every new number from the raw files (315 and 271 checks) | [`paper_draft/revision_5/`](paper_draft/revision_5/REVISION_REPORT.md) |
| **Not done** | MPC with a DT-CBF; E1b (penalty at 1M steps); recovery with a real perception or mapping stack; any physical robot or 3D simulator | [`paper_draft/minimum_experiments.md`](paper_draft/minimum_experiments.md) |

## Key results

*Simulation: 2D workspace, static circular obstacles, exact kinematics. Nothing here was tested on a robot.*

- **The filter removed every collision.** Across all 3,600 benchmark episodes with the filter on (every controller and stage) there was no collision, and the closest approach was exactly the 0.30 m margin. Without it, the go-to-goal controller collided in 43 % of expert episodes and the PPO agent trained without the filter in 1.0 %.
- **The price is deadlock, by two different mechanisms.** On the expert stage, the PPO agent trained without the filter falls from 94.6 % to 65.0 % success when the filter is added at test time.
  - **Agents trained without the filter are blocked by the filter** at the keep-out boundary (141 of 175 expert timeouts).
  - **Agents trained with the filter mostly stop by themselves** before the boundary (122 of 195).
  - On the expert stage, training with the filter lowered the filter-blocked rate by 14.8 points [5.6, 24.4] and raised the self-stop rate by 17.6 points [8.2, 27.0] (paired hierarchical bootstrap).
- **The mechanisms respond differently to remedies.**
  - Sampling actions instead of taking the policy mean removes most self-stops, but no filter-blocked stalls.
  - A test-time heading escape reduces filter-blocked stalls modestly and leaves self-stops unchanged.
- **The findings replicate on unused scenarios.** In a pre-registered evaluation on 500 new expert scenarios, both training effects were confirmed, and self-stops became *more* frequent with longer training ([details](#follow-up-experiments)).
- **Removing self-stops does not remove deadlock** (pre-registered training experiments, 5 seeds × 300k steps per arm, 0 collisions). Changes were measured against an identical control on 500 unused expert scenarios.
  - The **correction penalty** (α = 1) cut self-stops by 19.7 points but raised filter-blocked stalls by 14.0. Total deadlock: −5.1 points [−11.6, +1.7], so the pre-registered primary test is **null**.
  - A **Beta policy** (no clipping of speed samples) removed self-stops completely (−33.8 points [−41.3, −25.2]), but filter-blocked stalls rose by 33.6 points; total deadlock was unchanged.
  - A **reward without the risk term** removed them almost completely (−31.6 points [−39.4, −22.9]); filter-blocked stalls rose by 26.2 points, and success rose by 6.2 points [1.2, 11.2].
- **A planning-level recovery layer removes almost all deadlock, with the filter unchanged** (pre-registered, 500 unused scenarios, 0 collisions). When the robot has made no progress for 3 s, a receding-horizon planner that uses the filter's map proposes multi-step manoeuvres; the filter still checks every action.
  - **Agents trained with the filter:** total deadlock 58.8 % → 0.6 % (−58.2 points [−64.3, −52.4]); success 39.2 % → 85.9 % (+46.7 [+40.6, +52.6]).
  - **Agents trained without the filter:** total deadlock 53.4 % → 0.4 % (−53.0 [−57.5, −48.5]); success 46.4 % → 85.2 % (+38.8 [+34.4, +43.4]).
  - **Limits:** about 14 % of episodes still time out while moving; the same planner with a straight-line cost leaves 25–27 % deadlock ([details](research/experiments/round3/PROTOCOL.md)).
  - **Round 4** (pre-registered, new scenarios): the result holds with more obstacles, at the intermediate stage, with random initial headings, with position noise and with a map built from the robot's own sensor. A wrong map brings deadlock back to 18–21 %. **The planner on its own, with the exact map, is more successful than the policy with recovery** (95 % against 85–86 %) ([details](#round-4-latency-robustness-and-baselines-pre-registered-2026-11-17)).
- **Outside the training distribution, the recovery gain held but SafeNav-RL degraded** (round 5, pre-specified, 45,900 episodes, 0 collisions with the filter). Two layouts that the training generator cannot produce were tested: denser fields with gaps of 0.8 m, and a wall with one doorway. SafeNav-RL means the policy trained without the filter, plus the filter and the recovery layer.
  - Recovery raised success over the filter alone by +40.6 [35.2, 46.2] and +39.0 [33.3, 45.0] points (Holm p < 0.001 for both). Whether this gain changed under the shifts was not resolved.
  - The success of SafeNav-RL itself fell from 86.5 % to 63.0 % and 73.8 %; almost all of its failures were still moving at the step limit.
  - The planner without the learned policy, with the exact map, was better in all three layouts (97.3 / 87.0 / 94.3 %).
  - These results cover the two tested shifts only ([details](#round-5-layouts-outside-the-training-distribution-and-a-ppo-lagrangian-baseline-2026-12-17)).
- **A PPO-Lagrangian baseline did not replace the filter, in the one configuration tested** (zero cost budget, default multiplier settings, not tuned; 5 seeds × 1M steps). Without the filter it had fewer margin violations than PPO (15.2 % against 30.8 % of expert episodes) but much lower success (55.4 % against 94.6 %), mostly because of self-stops. Collisions were not reduced (5.6 % against 1.0 %, not resolved). This does not show how PPO-Lagrangian performs in general.
- **A classical planner shows the same exchange.** A DWA-style planner solves 96 % of the expert test scenarios without the filter. With the filter, its success falls to 48 %, and every one of its timeouts is filter-blocked. Exploratory follow-up: when its own margin exceeds the filter's, it is never blocked again, but it then stalls in its own local minima.
- **Honest goal distances roughly halve expert success.** On a corrected generator that keeps the requested start-goal distance, success falls to 37–43 % for PPO and to 57 % for the potential field ([details](research/experiments/round2/README.md)). The training contrasts replicate. One earlier null result does not: there, sampling also adds filter-blocked stalls.
- **Training with the filter did not clearly help.** With the policy mean, the filter-trained agent reached 61.0 % expert success, against 65.0 % for the agent trained without it and given the filter at test time. With sampled actions the figures were 76.4 % [68.2, 84.6] and 70.0 % [66.3, 73.7]. The intervals overlap.

| Expert stage (100 test scenarios, 8–12 obstacles) | success | collision | timeout |
|---|:---:|:---:|:---:|
| PPO trained without filter · filter off | 94.6 % [91.7, 97.5] | 1.0 % | 4.4 % |
| PPO trained without filter · filter on | 65.0 % [61.5, 68.5] | **0 %** | 35.0 % |
| PPO trained without filter · filter on, sampled actions | 70.0 % [66.3, 73.7] | **0 %** | 30.0 % |
| PPO trained with filter · filter on | 61.0 % [55.4, 66.6] | **0 %** | 39.0 % |
| PPO trained with filter · filter on, sampled actions | 76.4 % [68.2, 84.6] | **0 %** | 23.6 % |
| Potential field · filter on | 72.0 % [62.5, 79.9] | **0 %** | 28.0 % |
| Potential field · filter off | 73.0 % [63.6, 80.7] | 0 % | 27.0 % |
| Go-to-goal · filter on | 46.0 % [36.6, 55.7] | **0 %** | 54.0 % |
| Go-to-goal · filter off | 57.0 % [47.2, 66.3] | 43.0 % | 0 % |

<sub>Each row: controller (for PPO, whether the filter was used during training) · whether the filter is on at test time. PPO rows without "sampled actions" use the policy mean; the two baselines are deterministic. Brackets: 95 % intervals. For PPO, a t-interval over the 5 training seeds (seed variation only); for the baselines, a Wilson interval over the 100 episodes. Sources: <a href="results/benchmark/summary.csv"><code>results/benchmark/summary.csv</code></a>, <a href="results/stochastic_eval/summary.json"><code>results/stochastic_eval/summary.json</code></a>; paired contrasts: <a href="paper_draft/generated/stats.json"><code>paper_draft/generated/stats.json</code></a>.</sub>

<p align="center">
  <img src="docs/figures/hero_same_scenario.png" alt="Grid of 12 panels: the first three expert test scenarios (rows) for four controllers (columns). PPO trained with the filter (filter on) times out in two of the three scenarios, once blocked at a keep-out boundary and once still moving; the potential field with the filter times out in one; PPO trained without the filter (no filter at test time) reaches the goal in two of three; go-to-goal without the filter collides in the first scenario" width="900">
</p>
<p align="center"><sub>The first three expert test scenarios (no selection) for four controllers. Dashed circles: the keep-out boundary the filter enforces; dark dots: steps where the filter reduced the speed.</sub></p>

## How it works

```mermaid
flowchart LR
    C["config YAML<br/>(validated)"] --> E["NavigationEnv<br/>unicycle · range sensor · reward"]
    P["policy<br/>PPO / potential field / go-to-goal"] -- "action (v, ω)" --> F["CBF safety filter<br/>v ≤ γ·h / a for every barrier"]
    F -- "safe action" --> E
    E -- "observation" --> P
    D["recovery layer (opt-in)<br/>plans manoeuvres after 3 s<br/>without progress"] -. "action (v, ω)" .-> F
    E -. "state · map" .-> D
    E --> T["PPO trainer<br/>stores the policy's own action"]
    T --> K["checkpoints · logs"]
    K --> B["benchmark<br/>2×2 filter ablation + baselines<br/>seeded test scenarios"]
    B --> R["episodes.csv · summary.csv<br/>stall taxonomy · figures"]
```

| Part | Content |
|---|---|
| **Environment** | Gymnasium env: unicycle robot in a 10 × 10 m workspace with circular obstacles, a simulated 16-beam 360° range sensor, shaped reward, three-stage curriculum, seeded scenarios (`safenav/env/`) |
| **Safety filter** | discrete-time CBF on the speed, with obstacle and wall constraints and a closed-form solution; opt-in correction penalty and test-time heading escape (`safenav/safety/`) |
| **Agents** | PPO actor-critic; go-to-goal and potential-field baselines that read the same observation (`safenav/agents/`) |
| **Recovery (opt-in)** | when the robot has made no progress for 3 s, a receding-horizon planner on a shortest-path cost-to-go field proposes multi-step manoeuvres; the filter still checks every action (`safenav/recovery/`) |
| **Training** | PPO with GAE, truncation bootstrapping, linear LR decay, validation-based checkpoint selection, CSV logs, exact resumption, multi-seed runs (`safenav/training/`); PPO-Lagrangian baseline (`experiments/ppo_lagrangian_v2/`) |
| **Evaluation** | seeded test episodes; success, collision, timeout, SPL, clearance, filter interventions; Wilson and t intervals; geometric feasibility oracle; benchmark and safety-margin sweep (`safenav/evaluation/`) |
| **Analysis** | stall taxonomy and paired statistics (`research/scripts/`); pre-registered follow-up runners (`research/experiments/`) |

### The safety filter

For every obstacle and wall, a barrier `h` measures the clearance left beyond the margin (`h ≥ 0` means at least 0.30 m from every obstacle surface and 0.10 m from every wall). The filter keeps the policy's turn rate and lowers its speed until `v · a ≤ γ · h` for every barrier the robot is approaching. Here `a` is the closing rate per unit speed and `γ = 0.5 s⁻¹`. All constraints bound the same variable, so this closed form is the exact solution of the safety quadratic program.

| | |
|---|---|
| **Guaranteed** (in the simulator) | `h_{t+1} ≥ (1 − γ·dt) · h_t` at every step, so a robot that starts in the safe set stays in it. Proof in [`docs/SAFETY.md`](docs/SAFETY.md); tested with an adversarial policy. |
| **Assumptions** | exact forward-Euler unicycle dynamics; static circular obstacles known exactly; the true robot state; a safe start; the filter applied at every step. |
| **Between samples** | The guarantee holds at the sampled states. On a straight step of at most 0.1 m the robot can come at most about **1.4 mm** closer than the margin. A unit test checks this bound. Continuous-time motion of a real robot is not covered. |
| **Not guaranteed** | reaching the goal (deadlock is the main failure mode); moving obstacles; sensing errors; a physical robot. |

<p align="center"><img src="docs/figures/cbf_speed_limit.png" alt="Heat maps of the largest speed the filter allows around three obstacles, for a robot heading east and heading north" width="700"></p>

### How the filter and the learned policy interact

The next position depends only on the speed, so the filter can slow the robot but never steer it. Near the keep-out boundary, only headings pointing away from the obstacle allow motion. This gives two ways to stall:

| | Filter-blocked stall (Type I) | Self-stop (Type II) |
|---|---|---|
| Typical agent | trained **without** the filter, run with it | trained **with** the filter |
| What happens | the policy keeps commanding full speed (median 1.0 m/s) at the boundary; its heading stays within 90° of the obstacle, so the filter allows no motion | the policy itself commands zero speed, a median 0.41 m before the boundary, mostly with the goal roughly behind the obstacle |
| Responds to | a heading change (modestly) | sampled actions (strongly) |
| Cause | geometry of the one-step filter (manuscript, Proposition 1) | **not established**: action aliasing and the reward are untested candidate explanations |

### Research questions and design

| Question | Design |
|---|---|
| **RQ1.** Which properties of a one-step CBF speed filter determine where and how a filtered robot can stall? | analysis of the filter (manuscript, Section 4) |
| **RQ2.** By which mechanisms do learned policies deadlock behind the filter, and does training with the filter change the mechanism? | 5 seeds per variant × 100 test scenarios per stage; every timeout replayed and classified; paired hierarchical bootstrap over seeds and scenarios; replication on 500 unused scenarios |
| **RQ3.** Which simple remedies remove which mechanism? | sampled actions; test-time heading escape (pre-registered); correction penalty (E1a), Beta policy and risk-free reward (E4), all pre-registered |
| **RQ4.** Does a recovery layer that plans multi-step manoeuvres at stalls, with the filter unchanged, remove the deadlock; what information and computation does it need; and how does it compare with planning without the learned policy? | rounds 3–4 (pre-registered): recovery variants, ablations, latency, robustness, baselines; round 5 (pre-specified): two layout shifts outside the training distribution and a PPO-Lagrangian baseline |

## Results in detail

<p align="center"><img src="docs/figures/outcomes_by_condition.png" alt="Stacked bars of success, timeout and collision shares for eight conditions in each difficulty stage" width="900"></p>

<p align="center">
  <img src="docs/figures/safety_vs_success_expert.png" alt="Expert stage: success rate against collision rate for each controller with and without the filter, with arrows from filter off to filter on" width="560">
</p>
<p align="center"><sub>Expert stage: each arrow goes from filter off (hollow) to filter on (filled). The filter moves every controller to zero collisions; how much success it costs depends on the controller.</sub></p>

**Training.** Agents trained without the filter reach about 99 % validation success; agents trained with it level off near 80 % after roughly 0.2M steps. Three of the five filtered seeds selected their best checkpoint (highest validation success) within the first 0.31M steps.

<p align="center"><img src="docs/figures/training_curves.png" alt="Validation success over training for both PPO variants (mean and range over five seeds), and the training collision rate of the unfiltered variant" width="880"></p>

**Where the policies struggle.** Timeouts grow with the number of obstacles for every controller with the filter on. In every expert test scenario a path that keeps the margin exists (geometric oracle), so none of these timeouts is caused by a blocked path. Replaying every expert timeout of the PPO agents with the filter on (5 training seeds × 100 scenarios per agent type, policy mean):
- **Blocked by the filter (agent trained without the filter): 141 of its 175 timeouts.**
  - The robot sits on the keep-out boundary while the policy commands full speed.
  - The turn rate keeps changing sign (median 70 sign changes in the last 100 steps) without turning the robot away.
  - In all 141 cases the heading is less than 90° from the direction of the nearest obstacle (median 68°).
- **Stopped by the policy itself (agent trained with the filter): 122 of its 195 timeouts.**
  - The policy commands zero speed *before* the boundary (median 0.41 m; interquartile range 0.16–0.72 m).
  - In 89 of the 122, the goal lies within 45° of the direction of the nearest obstacle (median 26°).
  - The robot hardly turns (median |ω| 0.04 rad/s).
  - Another 67 timeouts of this agent are blocked by the filter, and 6 are not stalls.

Sampling actions removes most self-stops (122 → 13 for the agent trained with the filter, 34 → 1 for the agent trained without it), but not the filter-blocked stalls (67 → 71 and 141 → 147).

<sub>A timeout counts as a stall if the robot moves less than 0.10 m in its last 100 steps. It counts as blocked by the filter if the filter reduced the speed in at least half of those steps, and as stopped by the policy if the policy commanded at most 0.001 m/s in at least half of them. This is a post-hoc analysis; varying the thresholds and the window changed the expert counts by at most 4. Scripts: <a href="research/scripts/audit_diagnostics.py"><code>research/scripts/audit_diagnostics.py</code></a>, <a href="research/scripts/stall_taxonomy.py"><code>research/scripts/stall_taxonomy.py</code></a>; per-episode output: <a href="research/audit_outputs/stall_taxonomy_all.csv"><code>research/audit_outputs/stall_taxonomy_all.csv</code></a>.</sub>

<p align="center">
  <img src="docs/figures/difficulty_obstacles.png" alt="Success and timeout rate with the filter on, by number of obstacles, for the four controllers" width="880">
  <img src="docs/figures/failure_cases_expert.png" alt="The first six failed expert episodes of the filter-trained PPO agent (training seed 0). In four, the policy stops the robot 0.01 to 0.23 m before a dashed keep-out boundary; in one, the filter blocks the robot at the boundary; in one, the robot is still moving when time runs out" width="900">
</p>

**Safety margin.** With an exactly enforced 0.8 m margin (the value in version 0.1), only 54 % of the expert scenarios have any path that keeps the margin, so the default is 0.3 m ([`docs/SAFETY.md`](docs/SAFETY.md)).

<p align="center"><img src="docs/figures/safety_margin_sweep.png" alt="Share of test scenarios in which the goal is reachable while keeping the margin, and potential-field success with the filter, for margins from 0 to 0.8 m" width="880"></p>

## Follow-up experiments

### Pre-registered evaluation (no training)

These runs reuse the committed agents and train nothing. The hypotheses, the rule for choosing the one free parameter, and the decision criteria were committed **before** the runs ([protocol and full results](research/experiments/lightweight/README.md)).

| Experiment | Result |
|---|---|
| Reproducibility of the evaluation code | all 1,000 committed expert episodes reproduced exactly (outcome and step count) |
| Replication on 500 **unused** expert scenarios (same generator) | filter-blocked: 709 of 792 timeouts (agents trained without the filter); self-stops: 577 of 903 (agents trained with it). Training with the filter: filter-blocked rate −16.5 points [−22.8, −10.1], self-stop rate +19.8 [+12.8, +26.1] |
| **Heading escape** at test time: when the filter cuts the speed, also turn toward the obstacle's tangent (`safenav/safety/heading_escape.py`, opt-in) | agents trained without the filter: success **+7.2 points [+5.0, +9.7]**, filter-blocked rate −7.4 [−10.2, −4.8]. Filter-trained agents: no change in self-stops (+1.5 [−0.8, +3.9]). 0 collisions in 10,000 episodes. The effect is **below** the pre-registered 10-point threshold, and most filter-blocked stalls remain |
| Final 1M-step checkpoints vs. the selected checkpoints (filter-trained agents) | self-stops **+11.7 points [+3.0, +20.8]**, success −4.8 [−8.8, −1.2]: self-stops are not caused by picking early checkpoints. The final checkpoints are local training outputs and are **not** in this repository |

<sub>Brackets: 95 % paired hierarchical bootstrap intervals over 5 training seeds × 500 scenarios (approximate with 5 seeds). Fresh scenarios: expert seeds 9,000,000–9,000,499.</sub>

### E1 pilot: correction penalty (one seed; inconclusive)

The correction penalty of Pizarro Bejarano et al. (RA-L 2025) is implemented as an opt-in term, `safety.correction_penalty`, with a default of 0: during training only, the reward becomes `r − α‖u − u_exec‖²`. The pilot compared α = 1 with an identical control (seed 0, 150k steps per arm) to check the implementation and the cost before the full experiment. The protocol and decision rules were committed before the runs ([pilot README](research/experiments/e1_pilot/README.md)).

| Best checkpoints, 500 fresh expert scenarios (seed base 9,000,000) | Control | Penalty |
|---|---:|---:|
| Success | 58.6 % | 55.4 % |
| Deadlock rate (filter-blocked + self-stop + other stalls) | 39.8 % | 38.6 % |
| Collisions | 0 | 0 |

- **Implementation verified.** With α = 0, a 4,096-step check produced bit-identical weights to the original training code. With α = 1, the penalty demonstrably reached the PPO reward.
- **Effect on actions.** The penalty reduced how much the filter had to correct the policy (the squared correction was about 5× smaller at the end of training) and the intervention rate (45 % → 29 %).
- **Effect on deadlocks.** Penalty − control was −1.2 points [−5.2, 2.8]. This interval reflects scenario variation only, not seed variation.
- **Reading.** By the pre-registered rule, the result is **inconclusive**. With one seed it can neither confirm nor rule out an effect, and it supports no claim in the manuscript.
- **Next step.** This was the multi-seed experiment E1a, which has now been run (below).

### Round 2: E1a, E3, E4 and a DWA-style planner (pre-registered; 2026-11-08)

The protocols, analysis scripts and decision rules were committed and pushed **before** any of these runs (`d65e576`, `cbbe766`, `3aed35e`). The results, run records, checkpoints and per-episode files are in [`research/experiments/e1a/`](research/experiments/e1a/README.md) and [`research/experiments/round2/`](research/experiments/round2/README.md). The primary contrasts were recomputed by an independent script ([`verify_primary.py`](research/experiments/tools/verify_primary.py)), and all 8 agree.

| Experiment | Status | Primary result | Decision |
|---|---|---|---|
| **E1a** correction penalty (α = 1) vs. control, 5 seeds × 300k | completed, confirmatory | deadlock −5.1 points [−11.6, +1.7] (Holm p = 0.28); success +0.5 [−5.8, +6.3] | **H1 not supported.** Secondary: self-stops −19.7, filter-blocked +14.0 |
| **E3** corrected generator, 1,000 scenarios per stage | completed, confirmatory | expert: 3 of 4 contrasts as before; sampling now *adds* filter-blocked stalls (+7.3 [+2.5, +14.3]) | **H3 partly supported** (expert); supported (intermediate) |
| **E4** Beta policy / risk-free reward vs. control, 5 seeds × 300k each | completed, confirmatory | policy-side stalls −33.8 [−41.3, −25.2] / −31.6 [−39.4, −22.9] | **both H4a and H4b hold**; in both arms filter-blocked stalls take the place of self-stops |
| DWA-style planner (frozen after tuning on 100 validation scenarios) | completed, descriptive | expert test success 96 % without the filter, 48 % with it (all timeouts filter-blocked) | – |
| Filter-aware DWA margin (0.35 / 0.45 m) | completed, **exploratory** (post hoc) | no filter-blocked stalls at all; expert test success 63 % / 55 % | – |
| E3-dense (8–14 obstacles placed, mean 10.7; 15–25 requested) | completed, exploratory | same ranking, lower success | – |
| PPO-Lagrangian, MPC with DT-CBF, E1b | **not executed in round 2** (PPO-Lagrangian: see December 2026 below) | – | reasons in the [round-2 protocol](research/experiments/round2/README.md) |

<sub>Brackets: 95 % paired hierarchical bootstrap intervals (scenarios paired, seeds resampled), so they include seed-level uncertainty. Per-seed rates, seed-level t-intervals, Welch tests and Hedges' g are reported next to them in the experiment READMEs.</sub>

### Round 3: deadlock recovery (pre-registered; 2026-11-14)

Round 2 showed that removing self-stops only moved the stalls to the filter boundary. Round 3 asked whether supplying the missing manoeuvre *at* a stall removes the deadlock itself, without touching the filter. The [protocol](research/experiments/round3/PROTOCOL.md) (methods, parameters, endpoints, claim rule) was pushed before the pilot and the main run; the code is in [`safenav/recovery/`](safenav/recovery/), opt-in and unused by default.

| Method | Agents trained with the filter: success / deadlock / moving timeout | Agents trained without it: success / deadlock / moving timeout |
|---|---:|---:|
| baseline (policy + filter) | 39.2 % / 58.8 % / 2.0 % | 46.4 % / 53.4 % / 0.3 % |
| A: escape planning, immediate trigger | 87.9 % / 7.9 % / 4.2 % | 94.1 % / 2.4 % / 3.5 % |
| B: triggered tangent-following behaviour (no map) | 69.6 % / 9.8 % / 20.6 % | 74.6 % / 22.9 % / 2.5 % |
| **C: triggered receding-horizon planning (primary)** | **85.9 % / 0.6 % / 13.5 %** | **85.2 % / 0.4 % / 14.5 %** |
| C with a straight-line cost (ablation, no global information) | 72.9 % / 25.3 % / 1.8 % | 72.2 % / 27.0 % / 0.8 % |

<sub>25,000 episodes: 5 methods × 10 committed agents × 500 expert scenarios of the corrected generator (seeds 8,500,000+), policy mean, filter on. 0 collisions; minimum clearance 0.300 m. Primary tests (C vs. baseline, deadlock and success per agent type, Holm over 4): all p &lt; 0.001; intervals from a paired hierarchical bootstrap over seeds and scenarios.</sub>

<p align="center"><img src="docs/figures/recovery_outcomes.png" alt="Stacked bars of outcome shares for the baseline and the four recovery variants, for agents trained with and without the filter. Success rises from 39 and 46 percent at baseline to 86 and 85 percent with triggered planning (C), whose remaining failures are moving timeouts" width="900"></p>
<p align="center"><sub>Round 3 outcomes in % of 2,500 episodes per bar (manuscript revision 5, Figure 11, top). C, straight-line cost: the same planner without global information.</sub></p>

- **Decision.** The pre-registered claim rule is met for both agent types: C reduces total deadlock by more than 50 points, raises success, and causes no collision.
- **Not covered by the claim.**
  - Part of the deadlock becomes timeouts in which the robot is still moving (13.5–14.5 %).
  - The immediate trigger (A) is more successful than C for agents trained without the filter; this is a secondary finding.
  - Planner calls take 13–18 ms on average, but the pre-set 99th-percentile limit (100 ms) was not met on the measure recorded (189 ms).
- **Mechanism analysis (exploratory, 6,000 replays).**
  - The goal stays reachable from practically every stall.
  - In 58.5 % of stalls the shortest safe path starts more than 45° away from the goal direction (close passages of successful episodes: 10.9 %).
  - One 4 s manoeuvre is enough in only 46.5 % of stalls.
  - The two stall types are geometrically different ([`MECHANISM.md`](research/experiments/round3/MECHANISM.md)).
- **Audit of round 2.** 223 independent checks; all numbers reproduce. It found a checkpoint-loading bug in the reproduction path (fixed) and two inaccurate execution notes (corrected; results unaffected) ([`audit/README.md`](research/experiments/round3/audit/README.md)).

### Round 4: latency, robustness and baselines (pre-registered; 2026-11-17)

The [protocol](research/experiments/round4/PROTOCOL.md) (acceptance criteria, 24-test primary family, claim rule) was pushed before the pilots; one dated amendment after the pilots added an exploratory baseline variant and a supplementary metric before any confirmatory run. All scenario sets are new (seeds 4,200,000+).

- **Audit of round 3.** 68 independent checks, 0 failed. The 776 main-run episodes without a run record were replayed and are identical ([`audit/`](research/experiments/round4/audit/README.md)).
- **Latency** ([profiling](research/experiments/round4/profile/README.md)).
  - An equivalent planner (`RecoveryConfig(planner="fast")`, opt-in) skips only work whose result is known in advance; every candidate is still rolled through the exact filter model.
  - Plans are identical in 4,000 of 4,000 calls and episodes in 2,000 of 2,000; it uses 0.58 [0.57, 0.59] of the CPU time per call.
  - In a dedicated run (laptop, normal priority, mains power, about 33 % background load), the call p99 was 25.0 ms against 45.7 ms, and 0.003 % of control steps took ≥ 100 ms. Every call above 100 ms was pre-empted by the OS.
  - The original planner met the target too: the round-3 189 ms was the per-episode maximum under background load. **Not a real-time guarantee.**
- **Robustness of C** (C vs. baseline, 200 scenarios per condition, 10 agents; all 24 Holm-adjusted tests pass; 0 collisions):

| Condition | Deadlock: baseline → C (with / without filter in training) | Success: baseline → C |
|---|---|---|
| intermediate stage | 35.3 → 0.1 / 29.2 → 0.3 % | 61.3 → 91.5 / 70.5 → 92.9 % |
| dense (8–13 obstacles placed, mean 10.7; 15–25 requested) | 64.2 → 0.7 / 65.6 → 0.7 % | 33.2 → 83.3 / 34.0 → 80.2 % |
| random initial heading | 60.5 → 0.4 / 55.8 → 0.1 % | 37.4 → 83.3 / 43.9 → 81.0 % |
| position noise (5 cm, 0.05 rad) | 54.9 → 0.1 / 50.8 → 0.2 % | 43.0 → 84.5 / 49.1 → 84.7 % |
| wrong map (shifted, resized, 10 % missing) | 54.9 → 18.4 / 50.8 → 21.3 % | 43.0 → 71.5 / 49.1 → 71.6 % |
| map known only when seen (idealised) | 54.9 → 0.1 / 50.8 → 0.5 % | 43.0 → 86.6 / 49.1 → 85.2 % |

  The filter always uses the true state and map; only the recovery layer's information changes.
- **Baselines on the same scenarios.**
  - The planner alone, with the exact map at every step, reached 95.0 % success, against 86.3 / 85.2 % for C. The difference is 8.7 [4.4, 13.2] and 9.8 [5.0, 14.9] points.
  - A classical shortest-safe-path follower reached 11 % (89 % filter-blocked). With a 0.2 m larger margin (exploratory) it reached 64.5 %.
  - The policy without the filter collided in 9.1 / 1.0 % of episodes.
- **Moving timeouts (exploratory).**
  - The 700 round-3 cases are mostly slow progress: 0.22 m/s on average, and the filter limits speed in 66 % of steps.
  - On 200 of them, 800 steps rescue 75 %, and planning from the start 82 %.

### Round 5: layouts outside the training distribution, and a PPO-Lagrangian baseline (2026-12-17)

The [protocol](experiments/distribution_shift/PROTOCOL.md) (hypotheses, the four primary tests, the claim rule) was committed locally before the main run, but it was not public before the results; one dated [amendment](experiments/distribution_shift/AMENDMENT_1.md). No agent was retrained: the committed agents were run on new layouts.
- **A, reference:** the corrected generator, expert stage; 6–13 obstacles placed (mean 9.3), at least 1.0 m apart.
- **B, moderate shift:** more obstacles requested and a required gap of 0.8 m; 10–16 placed (mean 13.3).
- **C, severe shift:** a wall of overlapping discs across the workspace, perpendicular to the start–goal line, with one doorway 1.50–1.80 m wide, plus 3–6 requested free obstacles.

The same 300 starts and goals are used in all three layouts, and each layout has a margin-keeping path. The training generator rejects any obstacle closer than 1.0 m to another one, so it cannot produce B or C.

<p align="center"><img src="docs/figures/shift_scenarios.png" alt="Three panels with the same start and goal: (a) reference layout, (b) denser layout with 0.8 m gaps, (c) a wall of obstacles with one doorway. In (a) and (b) the policy with the filter and the policy with filter and recovery both time out; in (c) the recovery run passes the doorway and reaches the goal" width="900"></p>
<p align="center"><sub>One base scenario in its three layouts, chosen by rule: the lowest-index scenario in which the policy with the filter deadlocks in all three (manuscript revision 5, Figure 16). Recovery times out in (a) and (b) and succeeds in (c). Dotted circles: the keep-out boundary.</sub></p>

Success / deadlock in % (400-step limit), 300 scenarios per layout, agents trained without the filter.

| Method | Reference | Moderate shift (gaps of 0.8 m) | Severe shift (wall with a doorway) |
|---|---|---|---|
| policy, no filter | 93.8 / 5.3 (0.9 % collisions) | 84.0 / 10.3 (5.6 % collisions) | 70.6 / 22.5 (6.6 % collisions) |
| policy + filter | 43.5 / 56.2 | 22.4 / 77.4 | 34.8 / 64.1 |
| policy + filter + recovery | 86.5 / 0.2 | 63.0 / 0.7 | 73.8 / 0.5 |
| planner only, exact map | 97.3 / 1.0 | 87.0 / 1.7 | 94.3 / 2.0 |

- **The gain of recovery over the filter alone held:** +40.6 [35.2, 46.2] and +39.0 [33.3, 45.0] points (both Holm p < 0.001). Its change from the reference layout (−2.4 and −4.0 points) was not resolved, which does not show that it is constant.
- **Success itself fell**, by 23.5 and 12.7 points. About 98 % of the failures of the policy with recovery were still moving at step 400; with 800 steps, its success would have been 96.9 / 80.2 / 92.5 %.
- **The planner without the learned policy was again better** in all three layouts. It uses the exact map at every step.
- **The policy without the filter** reached the goal more often than the policy with recovery in A and B, less often in C, but it violated the safety margin in 41–68 % of its episodes and collided in up to 6.6 %.
- **Scope.** Two static layout types, one robot model, simulation only. These results do not show robustness to other shifts.

<p align="center"><img src="docs/figures/shift_outcomes.png" alt="Stacked outcome bars in the three layouts for PPO, PPO with the filter, PPO with filter and recovery, the same with a sensor-built map, and the planner only. Success of PPO with filter and recovery: 86, 63 and 74 percent; planner only: 97, 87 and 94 percent; PPO with the filter alone: 43, 22 and 35 percent, mostly filter-blocked" width="900"></p>
<p align="center"><sub>Outcomes in % of episodes (manuscript revision 5, Figure 17). "C": the recovery layer; "sensed map": the map built from the robot's own range sensor.</sub></p>

**PPO-Lagrangian baseline.** A Lagrangian version of the same PPO agent, trained without the filter with a zero cost budget on margin violations (5 seeds × 1M steps; default multiplier settings, not tuned). The first version divided the cost advantage by its standard deviation, a scaling error; it is superseded and kept unchanged in [`experiments/ppo_lagrangian/`](experiments/ppo_lagrangian/). The corrected version only centres the cost advantage ([report](experiments/ppo_lagrangian_v2/RESULTS_REPORT.md)). The correction changed none of the five primary conclusions. This version was planned after the first results were known, so it is not blind.

| Expert test set, 5 seeds × 100 scenarios | PPO-Lagrangian | PPO | Difference [95 % CI] |
|---|---:|---:|---|
| success, no filter | 55.4 % | 94.6 % | −39.2 [−49.2, −29.6], resolved |
| margin violation, no filter | 15.2 % | 30.8 % | −15.6 [−26.4, −4.8], resolved |
| collision, no filter | 5.6 % | 1.0 % | +4.6 [−0.2, 11.2], not resolved |
| deadlock, with the filter | 52.4 % | 35.0 % | +17.4 [10.8, 24.6], resolved |

- With the filter and the recovery layer, PPO-Lagrangian had no deadlock and 88.8 % success. In the shifted layouts its success without the filter was 31.1 / 20.0 / 24.8 %.
- **The zero budget was never met** in training, and validation success fell after the first checkpoints. Its failures were mostly self-stops.
- **What this shows:** in this setting, one zero-budget configuration of PPO-Lagrangian did not replace the filter. It does **not** show that PPO-Lagrangian fails in general, or that the constraint causes self-stops.

<p align="center"><img src="docs/figures/shift_outcomes_lagrangian.png" alt="Stacked outcome bars in the three layouts for the agents trained with the filter and for PPO-Lagrangian (L), alone, with the filter, and with filter and recovery. L alone: 31, 20 and 25 percent success with 12 to 18 percent collisions; L with filter and recovery: 81, 58 and 61 percent success" width="900"></p>
<p align="center"><sub>The other agents in the three layouts (manuscript revision 5, Supplementary Figure S4). F: PPO trained with the filter; L: PPO-Lagrangian (corrected version). "L, last checkpoint": the final 1M-step checkpoint instead of the selected one.</sub></p>

Reports: [layout shifts](experiments/distribution_shift/DISTRIBUTION_SHIFT_RESULTS_REPORT.md) · [PPO-Lagrangian](experiments/ppo_lagrangian_v2/RESULTS_REPORT.md) · [audits of revision 5](experiments/revision5_audits/) · [checksum files](experiments/CHECKSUMS.md). The manuscript's round-5 and PPO-Lagrangian numbers are recomputed from the per-episode files by [`verify_numbers_r5.py`](paper_draft/revision_5/verify_numbers_r5.py) and [`verify_lagrangian_r5.py`](paper_draft/revision_5/verify_lagrangian_r5.py).

## Manuscript and literature review

| Document | Content |
|---|---|
| [`paper_draft/revision_5/final_manuscript.pdf`](paper_draft/revision_5/final_manuscript.pdf) · [`final_supplementary.pdf`](paper_draft/revision_5/final_supplementary.pdf) · [`REVISION_REPORT.md`](paper_draft/revision_5/REVISION_REPORT.md) | **current version** (revision 5, December 2026; not peer reviewed): adds the corrected PPO-Lagrangian baseline (Section 7.13) and the layout-shift experiment (Section 7.14), and corrects the dense obstacle counts. The LaTeX is generated from the revision-4 sources by scripted, logged edits; tracked-changes PDFs are in [`tracked_changes/`](paper_draft/revision_5/tracked_changes/) |
| [`paper_draft/manuscript.pdf`](paper_draft/manuscript.pdf) · [`manuscript.tex`](paper_draft/manuscript.tex) · [`references.bib`](paper_draft/references.bib) | earlier draft (rounds 1–4), kept unchanged; manuscript prepared for submission; **not submitted or peer reviewed**. Every number is traceable to a repository file ([`figures_and_tables_plan.md`](paper_draft/figures_and_tables_plan.md)); the round-4 numbers are checked by [`verify_manuscript_round4.py`](research/scripts/verify_manuscript_round4.py) |
| [`paper_draft/supplementary.pdf`](paper_draft/supplementary.pdf) · [`supplementary.tex`](paper_draft/supplementary.tex) | supplementary material: configuration, recovery parameters, pre-registration record, additional tables, timeout analysis, statistics, reproduction |
| [`paper_draft/q1_readiness_review.md`](paper_draft/q1_readiness_review.md) · [`submission/`](paper_draft/submission/README.md) | internal readiness review: audit, three-reviewer critique, journal strategy, merge advice. Submission package: abstract, highlights, cover letter and declarations to confirm |
| [`paper_draft/evidence_gap_analysis.md`](paper_draft/evidence_gap_analysis.md) · [`minimum_experiments.md`](paper_draft/minimum_experiments.md) | what is supported now, what is missing, and the experiments that would close each gap |
| [`paper_draft/reproducibility_checklist.md`](paper_draft/reproducibility_checklist.md) · [`journal_targeting.md`](paper_draft/journal_targeting.md) | reproducibility status; candidate venues and a realistic readiness assessment |
| [`research/literature_review_gap_analysis.md`](research/literature_review_gap_analysis.md) | targeted (not systematic) literature review: closest work, claim-by-claim novelty assessment, reading depth for each source |
| [`research/LITERATURE_REVIEW.md`](research/LITERATURE_REVIEW.md) · [`research/REPOSITORY_AUDIT.md`](research/REPOSITORY_AUDIT.md) | earlier review and repository audit |

No **[EVIDENCE REQUIRED]** markers remain.
- On 2026-11-08, six of the eight were removed after their experiments.
- On 2026-11-17:
  - the missing PPO-Lagrangian and MPC baselines became a stated limitation (PPO-Lagrangian was added in December 2026);
  - the archive DOI became an author item.
- Blue **Author to confirm** markers flag what only the author can supply: affiliation, declarations and the archive DOI.
- All 52 DOIs in the bibliography were checked against Crossref ([`verify_bibliography.py`](research/scripts/verify_bibliography.py)).

## Limitations and open evidence

| Verified | Not verified or not done |
|---|---|
| 166 tests pass; GitHub Actions runs them on Python 3.10 and 3.12 | any physical robot, Gazebo or sim-to-real transfer |
| the committed checkpoints reproduce the published per-episode benchmark results byte for byte | the ROS 2 node in `ros2_integration/` (an untested scaffold; only its scan helpers are tested) |
| the filter's one-step bound under an adversarial policy, and the gap between samples | safety between samples for continuous-time dynamics, moving obstacles or sensing errors |
| the stall taxonomy is insensitive to its thresholds and replicates on 500 unused scenarios (pre-registered) | an MPC baseline; a tuned constrained-RL baseline (PPO-Lagrangian was tested in one untuned configuration); E1b (1M steps); more than 5 seeds; the new arms (E1a, E4) were trained for 300k steps only |
| the recovery gain over the filter alone in two layout types outside the training distribution (round 5) | robustness to other shifts: moving obstacles, other obstacle shapes, other robots, real sensing |
| the training pipeline end to end at a tiny scale (test); deterministic training and exact resumption | the 1M-step training runs were not repeated on another machine |

- **Simulation only:** 2D, static circular obstacles, exact kinematics, perfect obstacle knowledge for the filter.
- **Scale and tuning:** five training seeds per variant and 100 test scenarios per stage; PPO hyperparameters were not tuned for the filtered setting; the potential field was tuned briefly by hand.
- **Scenario generator:** with the default generator, goal distances are often shorter than the configured stage ranges (see *Environment details*). An opt-in corrected generator (`env.goal_sampling: rejection`) keeps them, and with it expert success roughly halves (E3). Three of the 300 test scenarios start inside the goal region, which adds 1–2 points to every success rate in their stages.
- **Test-set reuse:** the safety margin and the sampled-action evaluation were chosen after inspecting the test scenarios. The pre-registered evaluation on 500 unused scenarios reduces this problem but uses the same generator.
- **Literature:** the search behind the novelty claim was targeted, not systematic; some sources were checked only through abstracts or arXiv versions ([details](research/literature_review_gap_analysis.md)).

<details>
<summary><b>Environment details</b></summary>

| | |
|---|---|
| Observation (23 values) | normalised position, sin/cos heading, distance and bearing to the goal, proximity risk, 16 range readings (0–3 m, Gaussian noise) |
| Action | `v ∈ [0, 1] m/s`, `ω ∈ [-1, 1] rad/s` (clipped) |
| Dynamics | forward-Euler unicycle, `dt = 0.1 s` |
| Reward | −0.01 per step + (distance gained) − 0.5 × risk + 10 on reaching the goal − 5 on collision or leaving the workspace |
| Episode end | goal within 0.5 m; collision; leaving the workspace; step limit (200 / 300 / 400 by stage) |
| Curriculum | beginner (2–4 obstacles, goal distance 3–5 m) → intermediate (4–8, 5–8 m) → expert (8–15, 5–12 m); advance at 70 % success over 100 episodes. **These are the requested values, not the generated ones.** Obstacles that do not fit are skipped (8–12 were placed in the 100 expert test scenarios). The start is drawn from [1.5, 5]², and `reset()` clips the goal to [1.5, 8.5]², which shortens many goal distances: 42 of 100 beginner goals are closer than 3 m, and 66 of 100 intermediate and 53 of 100 expert goals are closer than 5 m ([`research/audit_outputs/goal_distances.csv`](research/audit_outputs/goal_distances.csv)) |

</details>

## Quick start

```bash
git clone https://github.com/pouyapd/SafeNav-RL.git
cd SafeNav-RL
pip install -e ".[dev]"              # Python 3.10+; CPU PyTorch is enough
```

The ten trained agents used for the tables are committed in [`results/checkpoints/`](results/checkpoints/): `filtered/` were trained with the filter and `unfiltered/` without it, seeds 0–4.

```bash
# evaluate a committed agent (trained with the filter, seed 0) on the first 20 test scenarios per stage
python -m safenav evaluate --checkpoint results/checkpoints/filtered/seed_0.pt --episodes 20
```

Expected output (filter on by default):

```text
Policy: PPO | safety filter at test time: on
  beginner      success  90.0% [70%, 97%] | collision   0.0% | timeout  10.0% | SPL 0.73 | min clearance (5th pct) 0.56 m
  intermediate  success  65.0% [43%, 82%] | collision   0.0% | timeout  35.0% | SPL 0.51 | min clearance (5th pct) 0.31 m
  expert        success  60.0% [39%, 78%] | collision   0.0% | timeout  40.0% | SPL 0.51 | min clearance (5th pct) 0.30 m
```

```bash
# a baseline, with and without the filter
python -m safenav evaluate --baseline potential_field --episodes 20 --safety-filter off

# plot or animate one seeded episode
python scripts/visualize_trajectory.py --checkpoint results/checkpoints/unfiltered/seed_0.pt --stage expert --seed 2200001 --safety-filter off
python scripts/visualize_trajectory.py --baseline potential_field --animate --save episode.gif

# train one agent (200k steps; roughly 10-15 min on one laptop core, an estimate)
python -m safenav train --run-dir runs/demo --seed 0 --set ppo.total_timesteps=200000
python -m safenav train --run-dir runs/demo --resume          # continue after an interruption

# low-resource, evaluation-only check (one process, below-normal priority, ~1 min, ~210 MB):
# reproduces 1,000 committed expert episodes and classifies every timeout
python research/experiments/lightweight/run_eval.py --tag my_check --agents results/checkpoints \
    --stage expert --seed-base 2200000 --n 100 --kappa 0 --deadline-s 300 --out-root runs/checks
```

<sub>On 2026-10-26 (Windows, Python 3.12, CPU), the evaluate, baseline, plot, animate and low-resource commands ran as shown, and the evaluate output matched the text above exactly. The training command was run with 2,048 steps only; its duration at 200k steps is an estimate. All argument names were re-checked against each command's <code>--help</code> on 2026-11-01.</sub>

## Reproduce the results

**From the committed checkpoints (no training, a few minutes).** These commands regenerate the benchmark and the sampled-action evaluation. Their per-episode outputs are byte-identical to `results/benchmark/episodes.csv` and `results/stochastic_eval/episodes.csv` (verified on 2026-10-25). Each worker process needs about 200 MB of memory; on a machine with little free RAM, use fewer jobs, e.g. `--jobs 2`.

```bash
python -m safenav benchmark --runs results/checkpoints --out runs/check/benchmark --jobs 8
python scripts/stochastic_eval.py --out runs/check/stochastic_eval     # falls back to results/checkpoints/
```

**Everything from scratch.** This means ten 1M-step training runs; on a 10-core laptop CPU they ran in parallel and took 2.6–3.7 hours each.

```bash
python -m safenav train-many --out runs/benchmark --seeds 0 1 2 3 4 --jobs 10
python -m safenav benchmark --runs runs/benchmark --out results/benchmark --jobs 8
python -m safenav safety-sweep --out results/safety_sweep
python scripts/stochastic_eval.py --runs runs/benchmark --out results/stochastic_eval
python -m safenav plot --benchmark results/benchmark --runs results/training_logs --sweep results/safety_sweep
```

**Follow-up experiments.** See the [pre-registered evaluation](research/experiments/lightweight/README.md) and the [E1 pilot](research/experiments/e1_pilot/README.md). Both documents list their exact commands. The pilot trains two agents (150k steps each, a few minutes per arm on an idle machine). Its scripts write to `research/experiments/e1_pilot/results/` by default, so rerun them in a separate clone if you want to keep the committed records unchanged.

**Round 5 and PPO-Lagrangian (from the stored files, a few minutes).** These scripts recompute every round-5 and PPO-Lagrangian number quoted in revision 5 from the per-episode files, with their own bootstrap code. On 2026-12-18 they reported 315 of 315 and 271 of 271 checks passed.

```bash
python paper_draft/revision_5/verify_numbers_r5.py       # layout shifts (experiments/distribution_shift/full_v2/)
python paper_draft/revision_5/verify_lagrangian_r5.py    # PPO-Lagrangian, corrected version
```

The runs themselves were produced by [`run_shift_v2.py`](experiments/distribution_shift/run_shift_v2.py) (layout shifts) and [`run_all.py`](experiments/ppo_lagrangian_v2/run_all.py) (PPO-Lagrangian training and evaluation; training took 84 minutes for five seeds in parallel on a laptop); see the [shift protocol](experiments/distribution_shift/PROTOCOL.md) and the [PPO-Lagrangian README](experiments/ppo_lagrangian_v2/README.md). The selected PPO-Lagrangian checkpoints of both versions are in [`training_records/`](experiments/ppo_lagrangian_v2/training_records/); the final 1M-step checkpoints are not in the repository (their hashes are). Per-episode files list checkpoints by paths relative to the repository root; [`normalise_local_paths.py --verify`](experiments/tools/normalise_local_paths.py) checks them against the hashes of the files as first written.

| Output | Content |
|---|---|
| `results/benchmark/` | `episodes.csv` (one row per episode), `summary.csv` (rates with intervals per condition and stage), `scenarios.csv` (feasibility oracle per test scenario), `trajectories.npz`, `metadata.json` |
| `results/stochastic_eval/` | deterministic vs. sampled actions for both PPO variants, filter on |
| `results/safety_sweep/` | feasibility and potential-field results for margins 0–0.8 m |
| `results/training_logs/` | progress, validation and summary of each training run |

Training is deterministic for a given seed on CPU, and resumption is exact; tests cover both. Checkpoints were selected by validation success on seeds disjoint from the test seeds.

## Tests

```bash
pytest            # 166 tests, about two to four minutes depending on the machine
```

The tests cover:
- **Simulator:** the unicycle update, termination and reward terms, the range sensor against analytic geometry, and seeding.
- **Safety filter:** its closed-form limits, its invariance under an adversarial policy, and the gap between samples.
- **Opt-in options:** the heading escape and the correction penalty, including an end-to-end check that the penalty reaches the training reward; the Beta policy (bounds, log-probabilities, training and reloading); the corrected goal sampling; and the DWA-style planner.
- **Training:** GAE against hand-computed values, bit-for-bit reproducibility, and exact resumption.
- **Evaluation:** metrics and intervals, and the feasibility oracle.
- **Recovery (opt-in):** the planner's model equals the environment step by step; every mode is collision-free, ends its activations and cannot bypass the filter; determinism.
- **The rest:** the supplementary seed-level statistics, config validation, the baselines, the committed checkpoints, the ROS 2 scan conversion, and an end-to-end train → benchmark → plot run.

## Repository map

```text
SafeNav-RL/
├── safenav/
│   ├── env/          # navigation_env.py, obstacle_map.py (geometry, ray casting), curriculum.py
│   ├── safety/       # cbf_filter.py: CBF filter, SafetyFilterWrapper (opt-in correction penalty);
│   │                 # heading_escape.py: opt-in test-time heading escape
│   ├── agents/       # actor_critic.py, policy.py (PPOPolicy, checkpoints), baselines.py
│   ├── recovery/     # opt-in deadlock recovery: filter model, cost-to-go fields, planner, controller
│   ├── training/     # ppo_trainer.py, rollout_buffer.py, callbacks.py (logs, checkpoints)
│   ├── evaluation/   # metrics.py, runner.py, feasibility.py, benchmark.py, sweep.py
│   ├── viz/          # figures.py, plots.py, style.py
│   ├── config.py     # loading, overrides, validation
│   └── cli.py        # python -m safenav ...
├── configs/default_config.yaml
├── results/          # committed checkpoints, benchmark, safety sweep, sampled-action evaluation, training logs
├── docs/             # SAFETY.md (proof and assumptions), figures/, assets/, index.html (project page)
├── scripts/          # visualize, train/evaluate wrappers, stochastic_eval.py, v01_safety_layer_check.py
├── research/
│   ├── experiments/  # lightweight/ (pre-registered evaluation), e1_pilot/ (E1 pilot),
│   │                 # E1_correction_penalty.md, e1_evaluate.py and e1a/ (E1a results),
│   │                 # round2/ (E3, E4, DWA: protocol, runners, results), tools/ (queue, statistics),
│   │                 # round3/ (recovery experiment, mechanism analysis, audit of round 2),
│   │                 # round4/ (audit of round 3, profiling, latency, robustness, baselines, timeouts)
│   ├── scripts/      # stall taxonomy, statistics, audit diagnostics (read stored outputs only)
│   ├── audit_outputs/
│   └── *.md          # audit, literature reviews, plans
├── experiments/      # round 5: distribution_shift/ (layout shifts), ppo_lagrangian_v2/ (corrected baseline),
│                     # ppo_lagrangian/ (version 1, superseded), revision5_audits/, tools/
├── paper_draft/      # manuscript drafts (LaTeX, PDF, bibliography), revision_5/ (current version), planning documents
├── ros2_integration/ # untested ROS 2 node scaffold + tested scan helpers
└── tests/
```

<details>
<summary><b>Changes in version 0.2</b></summary>

- **Fixed (PPO):** the rollout stored the safety-projected action together with the log-probability of the unprojected sample, so the PPO probability ratio was wrong from the first epoch. The filter now runs inside the environment, and the buffer keeps the policy's own sample.
- **Fixed (GAE):** advantages used `dones[t+1]` for transition `t`, although the buffer stores each transition's own done flag, so bootstrapping leaked across episode boundaries. Time-limit truncations now bootstrap from the value of the final observation.
- **Replaced (safety layer):** version 0.1 only reacted after the robot was inside the margin and had no wall constraint; see [`docs/SAFETY.md`](docs/SAFETY.md) for the measured behaviour and the new filter.
- **Fixed:** `step()` returned NumPy booleans; evaluation episodes were not seeded; the observation size was hard-coded.
- **Added:** range sensor, baselines, evaluation metrics and intervals, feasibility oracle, benchmark, safety-margin sweep, CLI, config validation, exact resumption, committed checkpoints, tests and a CI workflow. The demo images of version 0.1 (`assets/`) came from a checkpoint that is not available and were produced by the old code.

</details>

<details>
<summary><b>Documentation corrections and research additions after version 0.2.0</b></summary>

An audit of version 0.2.0 ([`research/REPOSITORY_AUDIT.md`](research/REPOSITORY_AUDIT.md)) found two statements that the stored data contradict. Both are corrected above, and no code, checkpoint or result file was changed:
- **Failure mechanism.** Steering into the boundary describes the agent trained *without* the filter; the filter-trained agent mostly stops by itself before the boundary.
- **Goal distances.** The curriculum table gave the requested goal-distance ranges as if they were the generated ones.

**Research tools.** None of these changes the default behaviour or any stored result:
- an opt-in heading escape (`safenav/safety/heading_escape.py`);
- an opt-in correction penalty (`safety.correction_penalty`, default 0) and per-update logging of the penalty and of the filter's correction;
- low-resource runners for evaluation and chunked training;
- the pre-registered follow-up evaluation, the E1 pilot, and the manuscript draft;
- an opt-in Beta policy (`network.distribution: beta`), an opt-in corrected goal sampling (`env.goal_sampling: rejection`), and a DWA-style baseline (`--baseline dwa`). With the default configuration, training gives bit-identical weights to the earlier code.

</details>

## Related projects

- [SafeTraj-Experiments](https://github.com/pouyapd/SafeTraj-Experiments): MSc thesis, failure analysis of pretrained neural trajectory predictors for a smart wheelchair (EU project REXASI-PRO).
- [SafeTraj-Prototype](https://github.com/pouyapd/SafeTraj-Prototype): toolkit for trajectory checks, novelty scores, risk maps and failure rules.
- [trajectory-failure-analysis](https://github.com/pouyapd/trajectory-failure-analysis): interpretable failure analysis of pedestrian trajectory prediction (ETH dataset), preprint.

## Citation

If you use the software, please cite the repository. The manuscript is an unpublished draft, and there is no archived release with a DOI yet.

```bibtex
@software{safenav_rl,
  author  = {Bathaei Pourmand, Pouya},
  title   = {SafeNav-RL: Reinforcement Learning with a Control-Barrier-Function Safety Filter for 2D Robot Navigation},
  year    = {2026},
  version = {0.2.0},
  url     = {https://github.com/pouyapd/SafeNav-RL}
}
```

## License

MIT, see [LICENSE](LICENSE).
