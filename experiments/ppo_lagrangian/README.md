# PPO-Lagrangian baseline (experimental branch `exp/ppo-lagrangian`; not part of the paper)

> **SUPERSEDED (17 December 2026).** This is version 1. It divides the cost advantage by its standard deviation, unlike the reference implementations, so it is not a standard PPO-Lagrangian. See `SUPERSEDED.md`. Current version: `../ppo_lagrangian_v2/`. The text below is unchanged, except that the status line now names the results report.

This folder adds a standard constrained-RL baseline, PPO-Lagrangian, to SafeNav-RL. It lives on a local
experimental branch, in a separate worktree. The submission package, the committed results, the manuscript and
the public repository are untouched.

Status and results: see `PPO_LAGRANGIAN_RESULTS_REPORT.md`.

## Design

| Item | Choice | Source |
|---|---|---|
| Environment, observation, action space, task reward, curriculum | unchanged (`configs/default_config.yaml`) | same as the committed PPO agents |
| Safety filter in training | **off** | design M8 in `research/EXPERIMENT_PLAN.md` ("PPO-Lagrangian (no filter in training)") |
| Safety cost | `c_t = 1[min_k h_k(p_{t+1}) < 0]`: the next position is outside the margin set S of the paper's CBF filter (0.3 m from obstacle surfaces, 0.1 m from walls). Any collision or leaving the workspace is such a step | paper Eq. (2); computed with `CBFSafetyFilter.barriers`, so it is the filter's own definition |
| Cost budget | `d = 0` cost per episode | the paper's safety requirement; the filter keeps `c_t = 0` at every step. Any `d > 0` is an author decision |
| Algorithm | PPO with a cost critic; advantage `(A_r − λ·A_c)/(1+λ)`; λ ≥ 0 updated by Adam on `−λ·(J_c − d)` once per rollout, before the policy update | OmniSafe PPOLag (commit 93d4975) |
| λ settings | init 0.001, learning rate 0.035, Adam | OmniSafe PPOLag defaults; not tuned |
| Cost critic | MLP 256×256 tanh, as the reward critic; loss weight 0.5; γ_c = 0.99, λ_c = 0.95 | same as the reward critic |
| PPO settings | rollout 2048, 10 epochs, batch 64, lr 3·10⁻⁴ linear, clip 0.2, entropy 0.01, γ = 0.99, GAE λ = 0.95 | unchanged |
| Training budget | 10⁶ steps, seeds 0–4 | same as the committed PPO agents |
| Checkpoint | best validation (success, −collision, return) on 60 validation episodes every 50k steps, filter off | unchanged rule |

**Evaluation configurations** are reported separately, never mixed:

1. **standalone**: PPO-Lagrangian policy, no filter (the setting it was trained for);
2. **with the filter at test time**: the same policy behind the paper's CBF filter, for the stall taxonomy;
3. the recovery layer C is not evaluated here.

**Comparison** runs on the same 100 test scenarios per stage (seeds 2·10⁶ + 10⁵·stage) as `results/benchmark/`, with the policy mean.

The committed PPO agents (trained without and with the filter) are re-evaluated by the same script, so the cost and every other metric are measured in the same way for all methods.

## Files

| File | Purpose |
|---|---|
| `ppo_lagrangian.py` | `PPOLagrangianTrainer`, a subclass of the unchanged `PPOTrainer`: cost, cost critic, λ, exact resumption |
| `train.py` | trains one seed; writes `run_record.json` with the command, commit, versions and power state |
| `evaluate.py` | per-episode evaluation of any set of agents: outcome, steps, path length, return, cost steps, clearance, interventions, stall class |
| `analyze.py` | paired hierarchical bootstrap contrasts and an outcome-composition figure |
| `config.yaml` | all PPO-Lagrangian settings with their sources |
| `test_ppo_lagrangian.py` | smoke tests: cost agrees with the filter's barriers; λ direction and clamp; a tiny training run; bit-identical resumption |
| `PROTOCOL.md` | the full experiment's protocol, fixed before the first full run (cost, d = 0, hyperparameters, seeds, scenarios, configurations, primary family P1–P5 with Holm, validity checks) |
| `run_all.py` | runs the protocol end to end: power-gated training (mains only, automatic stop and resume), evaluations, validity checks, analysis |
| `check_validity.py` | the protocol's validity checks (benchmark reproduced, no cost with the filter, all runs complete) |
| `checks/` | evaluation-path check: the recovery configuration reproduces round-3 episodes (60 of 60) |
| `pilot/` | the pilot run and its evaluation |

## Reproduce

```bash
python -m pytest -q experiments/ppo_lagrangian                       # smoke tests
python experiments/ppo_lagrangian/train.py --seed 0 --run-dir experiments/ppo_lagrangian/pilot/seed_0_100k \
       --timesteps 100000 --low-priority                               # pilot
# full experiment (not run without approval): seeds 0-4, 10^6 steps each
for s in 0 1 2 3 4; do python experiments/ppo_lagrangian/train.py --seed $s \
       --run-dir experiments/ppo_lagrangian/runs/seed_$s --low-priority; done
python experiments/ppo_lagrangian/evaluate.py --agent ppo_lag=experiments/ppo_lagrangian/runs \
       --agent ppo_unfiltered=results/checkpoints/unfiltered --agent ppo_filtered=results/checkpoints/filtered \
       --filter off on --episodes 100 --jobs 4 --out experiments/ppo_lagrangian/results/eval
python experiments/ppo_lagrangian/analyze.py --episodes experiments/ppo_lagrangian/results/eval/episodes.csv \
       --out experiments/ppo_lagrangian/results/analysis
```
