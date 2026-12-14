# PPO-Lagrangian baseline: feasibility report (14 December 2026)

**Location.** Branch `exp/ppo-lagrangian` (local only, not pushed), worktree `C:\Users\user\Desktop\GITHUB\SafeNav-RL-ppo-lagrangian`, folder `experiments/ppo_lagrangian/`. The main checkout, the submission package, the committed results, the manuscript and GitHub are unchanged. Nothing has been committed.

**Status.**

| Item | Status |
|---|---|
| Implementation and smoke tests | **Done** |
| Pilot (1 seed, 100,000 steps) | **Run** |
| Full experiment (5 seeds × 10⁶ steps) | **Not run**: it takes several hours, and one scientific choice needs your decision first (section 7) |

---

## 1. Was the existing code enough?

**Yes.** The existing trainer, `safenav/training/ppo_trainer.py`, is reused unchanged through a subclass. Everything else stays identical to the committed PPO agents:
- the environment, observation space (23-D) and action space;
- the task reward, including the risk and collision terms;
- the curriculum and network sizes;
- the PPO hyperparameters;
- the validation and checkpoint rule, logging and exact resumption.

No new infrastructure or libraries were needed. It runs on the CPU only, as before.

## 2. Exact code changes

New files only, all in `experiments/ppo_lagrangian/`. The modified-file count against `main` (54a9a1c) is zero.

| File | Content |
|---|---|
| `ppo_lagrangian.py` | `PPOLagrangianTrainer(PPOTrainer)`, which adds the cost, the cost critic, cost GAE, λ and the combined advantage, extends exact resumption, and writes `lagrangian.csv` |
| `train.py` | Training command line; writes `run_record.json` with the command, git commit, versions, wall and CPU time, peak memory and power state |
| `evaluate.py` | One evaluation path for every agent; per-episode outcome, steps, path length, return, cost, clearance, interventions and stall class |
| `analyze.py` | Paired hierarchical bootstrap contrasts and an outcome-composition figure |
| `config.yaml` | Every PPO-Lagrangian setting, with its source |
| `test_ppo_lagrangian.py` | 4 smoke tests |
| `README.md` | Design and how to reproduce |

**Design:**

| Element | Definition | Source |
|---|---|---|
| Safety cost | `c_t = 1[min_k h_k(p_{t+1}) < 0]`: the next position leaves the margin set S (0.3 m from obstacle surfaces, 0.1 m from walls). Every collision or exit from the workspace is such a step | The paper's Eq. (2), computed with the filter's own `CBFSafetyFilter.barriers`. Not invented |
| Budget | `d = 0` cost per episode | The paper's safety requirement: the filter keeps `c_t = 0` at every step |
| Filter in training | Off | Design M8 in `research/EXPERIMENT_PLAN.md` |
| Policy objective | PPO clip on `(A_r − λA_c)/(1+λ)`; `A_r` normalised as in PPO, `A_c` standardised | OmniSafe PPOLag, commit 93d4975 |
| Multiplier | λ ≥ 0; Adam (learning rate 0.035, initial value 0.001) on `−λ(J_c − d)`; updated once per rollout before the policy update; clamped at 0 | OmniSafe defaults, not tuned |
| Cost critic | 256×256 tanh MLP like the reward critic; loss weight 0.5; γ_c = 0.99, λ_c = 0.95 | Mirrors the reward critic |
| Budget, seeds, checkpoint | 10⁶ steps; seeds 0–4; best validation (success, −collision, return) | Same as the committed PPO agents |

## 3. Smoke tests and pilot (run on 14 Dec 2026)

**Smoke tests:** `python -m pytest -q experiments/ppo_lagrangian` gave **4 passed**:
- the cost equals the filter's barrier test for obstacles and walls;
- λ grows when `J_c > d`, shrinks when `J_c < d`, and never goes below 0;
- a tiny training run writes its logs and a checkpoint that `PPOPolicy` loads;
- an interrupted and resumed run is bit-identical to an uninterrupted one (weights, cost critic, λ).

**Evaluation pipeline check.** `evaluate.py` was run on the committed PPO agent (trained without the filter, seed 0) on 20 scenarios per stage, with the filter off and on.
- It reproduces `results/benchmark/episodes.csv` exactly. For **120 of 120 episodes**, the outcome, number of steps, path length and filter interventions are identical.
- All **14 of 14** timeout classes are identical to `stall_taxonomy_all.csv`.
- With the filter on, the measured cost is **0 in every episode**, as the filter guarantees. With the filter off, 11 of 60 episodes of that agent had margin violations.

**Pilot run:** `train.py --seed 0 --timesteps 100000 --low-priority`

| Measure | Value |
|---|---|
| Wall time | **240.8 s** for 100,352 steps (242.7 s including set-up) |
| CPU time | 233 s |
| Speed | Median **436 steps/s** (range 330–575) |
| Peak memory | 322 MB |
| Machine | One process at below-normal priority, Intel i7-1255U. **On battery** (`PowerOnline = False` at start and end), with about 31 % background load. These timings are battery measurements |
| Curriculum | Intermediate stage at 44.5k steps, expert at 57.7k. The committed PPO seed 0 reached them at 36.9k and 49.2k |
| λ | 0.001 → 0.036 after update 1 → **1.545 after update 49**, rising by about 0.03 per update. With `d = 0`, λ never decreases |
| Mean episode cost `J_c` | 6.5 at the start; it fell to between 0 and 0.07 near 39–46k steps, then rose to peaks of up to 16.75 after the move to harder stages, and was 3.8 at 100k. Plot: `pilot/pilot_training_curves.png` |
| Cost critic | Explained variance 0.6–0.9 after the first updates; it learns |
| Validation | 76.7 % success and 3.3 % collisions at 51k; **81.7 % / 3.3 %** at 100k. The committed PPO seed 0 had 91.7 % / 6.7 % and 90.0 % / 1.7 % at the same points |

**Pilot evaluation:** 20 test scenarios per stage, policy mean. The best checkpoint is the final one, at 100k steps.

| Setting | Stage | Success | Collision | Episodes with cost | Timeout classes |
|---|---|---|---|---|---|
| PPO-Lag pilot, no filter | beginner / intermediate / expert | 85 / 85 / 70 % | 0 / 5 / 0 % | 10 / 25 / 15 % | expert: 6 self-stops |
| PPO-Lag pilot, filter on | beginner / intermediate / expert | 85 / 60 / 60 % | 0 / 0 / 0 % | 0 / 0 / 0 % | intermediate: 6 filter-blocked; expert: 2 filter-blocked, 6 self-stops |
| *Reference:* committed PPO, no filter in training, seed 0 (10⁶ steps), no filter | beginner / intermediate / expert | 100 / 100 / 90 % | 0 / 0 / 0 % | 5 / 35 / 15 % | — |
| *Reference:* the same agent, filter on | beginner / intermediate / expert | 95 / 65 / 70 % | 0 | 0 | intermediate: 7 filter-blocked; expert: 4 filter-blocked, 2 self-stops |

**The pilot is not a result.** It is one seed, a tenth of the training budget, and 20 scenarios per stage. It shows only that the pipeline works, that the multiplier and the cost behave as designed, and that the agent learns. It does not compare the methods.

## 4. Estimated cost of the full experiment

**Training:** 5 seeds × 10⁶ steps.
- At the pilot's rate, about **40 min per seed** on battery, plus validation runs, which take longer at the expert stage. **Sequential: about 3.5–4 h.**
- **In parallel:** not measured. The i7-1255U has 2 performance and 8 efficiency cores, and the committed agents, four at a time in October, reached only about 120 steps/s each. Parallel runs may therefore save little; measure before relying on it.
- **On mains power:** probably faster, also not measured.
- **Memory:** about 0.3 GB per process.

**Evaluation:** 3 agent groups (PPO-Lagrangian, and the committed PPO without and with the filter in training) × 5 seeds × 2 filter settings × 300 scenarios = **9,000 episodes**. About 10–25 min with 4 processes; not measured.

**Analysis and figures:** seconds.

**Total:** about **4–4.5 h** of compute, plus about 1 h to write it up.

## 5. Were the full experiments completed?

**No.** Only the pilot ran. No full-scale result exists.

## 6. Results and statistical comparison

**None yet.** `analyze.py` is ready. It computes the paper's paired hierarchical bootstrap: scenarios shared, seeds resampled within each method, 10,000 replicates.

The comparison will cover the same 100 test scenarios per stage, with two configurations reported separately:
- **(i) standalone**, no filter: PPO-Lagrangian against PPO trained without the filter;
- **(ii) with the filter at test time**: both PPO agents, against the paper's stall taxonomy.

The recovery layer is not part of this design.

**Limitation to state:** five seeds per method. The paper already notes that the bootstrap then underestimates seed variance and that intervals are approximate. Differences of a few points will not be resolvable.

## 7. Decision needed before the full run

**The cost budget `d`.** `d = 0` follows from the paper: the filter allows no margin violation. Its consequence is now measured:
- λ can only grow (1.55 after 10 % of training);
- extrapolated, it reaches about 15–17 by 10⁶ steps unless whole rollouts become cost-free;
- late in training, the policy update then mostly minimises cost. This may make the agent conservative, with more stops, which is the paper's self-stop mechanism.

That is a legitimate and interesting test: does a constrained policy without a filter also learn to stop? But it is a choice.

A budget `d > 0` cannot be derived from the paper:
- OmniSafe's default of 25 is calibrated for Safety-Gymnasium's 1,000-step episodes;
- the committed PPO agents' own cost level would be one defensible reference, but choosing it is a scientific decision.

**Recommendation:** run `d = 0` as the primary arm, because it is the paper's own safety requirement. Add one `d > 0` arm only if you choose the value. A second arm would add about 3.5–4 h.

**Other open points:**
- **Pre-specification.** The paper labels results "pre-specified" only when the protocol was committed before the runs. If you want this baseline to count as more than exploratory, the protocol (this design plus the decision rule) should be committed on the experimental branch before the full run. Under your rule, without a Claude co-author line, the AI-use paragraph would then need updating, because it says such commits name the model. Otherwise, label the baseline exploratory.
- **Checkpoint rule.** Kept identical to PPO (validation success first). It may pick a checkpoint that violates the constraint more. It is kept for fairness and stated.
- **Power.** For timing claims, run on mains power. The results themselves are deterministic and do not depend on power.

## 8. Do the results justify adding this baseline to the manuscript?

**Not yet decidable.** There are no full results.

Adding the baseline later would mean a new results subsection, table and figure, changes to the abstract and limitations (which currently say the baseline was not run), and a new round of checks on the submission package.

It addresses one predictable reviewer request. The paper makes no claim about constrained RL, though, so the baseline is useful but not essential. It is equally reasonable to submit now and run it during revision if a reviewer asks.

## Reproduce

See `README.md`. Pilot outputs are in `pilot/`:
- `seed_0_100k/`: logs, `lagrangian.csv`, `run_record.json`, checkpoints;
- `eval_best/` and `eval_final/`: pilot evaluation;
- `consistency_check/`: evaluation-pipeline check;
- `pilot_summary.csv` and `pilot_training_curves.png` / `.pdf`.
