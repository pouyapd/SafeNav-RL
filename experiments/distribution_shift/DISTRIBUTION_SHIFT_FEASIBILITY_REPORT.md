# Generalisation under distribution shift: feasibility report (17 December 2026)

**Location.** Local branch `exp/ppo-lagrangian`, new folder `experiments/distribution_shift/`. Nothing is committed or pushed. No model was trained. The manuscript, the submission package, the checkpoints and all earlier results are unchanged.

**Recommendation: GO**, for two static layout shifts with 300 scenarios per condition. **NO-GO** for moving obstacles in this paper.

| Question | Answer |
|---|---|
| Can existing checkpoints be used? | Yes. 15 agents (3 types × 5 seeds), all compatible |
| Computation, recommended size | About 1.3 h with 4 processes (41,400 episodes); allow 1–2.5 h |
| Main limit on precision | Five training seeds per agent, not the number of scenarios |
| Still missing | A protocol, an analysis script and a few tests |
| Defensible claim | Robustness to two *specified* static layout shifts. Not "generalisation" in general |

---

## 1. Existing infrastructure

### 1.1 Checkpoints

All 15 load in the same policy class, with one architecture (23 inputs, 256×256, 2 actions).

| Label | Agent | Checkpoints | Selected at step |
|---|---|---|---|
| **U** | PPO trained without the filter | `results/checkpoints/unfiltered/seed_0…4.pt` | 901k–1,001k |
| **F** | PPO trained with the filter | `results/checkpoints/filtered/seed_0…4.pt` | 100k–1,001k |
| **L** | PPO-Lagrangian (d = 0) | `experiments/ppo_lagrangian/runs/seed_0…4/checkpoints/best.pt` | 51k–152k |

**The four methods are not four sets of checkpoints.** The filter and the recovery layer are added at test time:

| Method | Built from |
|---|---|
| PPO | U, filter off |
| PPO + Safety Filter | U (or F), filter on |
| Full SafeNav-RL | U (or F), filter on, recovery mode C |
| PPO-Lagrangian | L, filter off |

The L checkpoints are ignored by git and exist only on this disk. They should be backed up before the paper depends on them.

### 1.2 What the simulator supports

| Change | Supported? | How | Use it? |
|---|---|---|---|
| Obstacle count | Yes | Config (stage settings) | Only together with spacing (see 1.3) |
| Obstacle spacing and size | Yes, but not in the config | Attributes of the obstacle map, set from the evaluation script | Yes |
| Obstacle shape | Discs only | Walls can be built from overlapping discs. Polygons need core changes | Walls: yes |
| **Moving obstacles** | **No** | Needs changes to the simulator, filter, planner and analysis | **No** (see 6.2) |
| Workspace size | Yes (config) | It also rescales the observation and the start area, so it mixes several changes | No |
| Sensor noise | Yes (config) | Position and range noise | Optional, as a separate test |

No core training code has to change for the recommended design.

### 1.3 Finding: the existing "dense" condition is barely denser

Rounds 2 and 4 used a dense set with 15–25 *requested* obstacles. The generator keeps 1.0 m between obstacles and skips those that do not fit. I regenerated these scenarios and counted:

| Set | Requested | Placed: mean (range) | Scenarios with ≥ 15 |
|---|---|---|---|
| Round 4 expert (200) | 8–15 | 9.4 (7–13) | 0 |
| Round 4 dense (200) | 15–25 | **10.7 (8–13)** | **0** |
| Round 2 dense (500) | 15–25 | **10.7 (8–14)** | **0** |

- The existing dense results cannot serve as the shift experiment.
- **This affects the submission package.** The methods text says "requested", but the robustness paragraph and the results text say "15–25 obstacles". That describes the request, not the scenes. The results themselves are not wrong. I changed nothing; I recommend correcting the wording before submission.

### 1.4 Reusable parts

- **Evaluation:** `experiments/ppo_lagrangian/evaluate.py` and `research/experiments/round4/run_round4.py`. Each covers only part of the methods and metrics, so I wrote one isolated runner for all of them.
- **Seeds:** one seed fixes a scenario. Training uses random streams from seeds 0–4, validation starts at 1,000,000 and the paper's test set at 2,000,000. I found no use of the proposed range from 11,000,000.
- **Checkpoint rule:** best validation result (success, then fewer collisions, then return) on training-type scenarios.
- **Statistics:** the paired hierarchical bootstrap and Holm adjustment in `analyze.py` and `analyze_round4.py`.

---

## 2. What was built and what is missing

**Built and tested (new files only):**

| File | Purpose |
|---|---|
| `shift_scenarios.py` | Conditions A, B and C, solvability screening, and a manifest with a hash per scenario |
| `run_shift.py` | Runs every method on the manifest, checks each hash, resumes after interruption |
| `precision_estimate.py` | Expected interval widths from existing results |
| `candidate_geometry.py` | Compares candidate generators (geometry only) |

**Checks:**

| Check | Result |
|---|---|
| Runner against round 4 (7 method configurations × 20 scenarios) | 140 of 140 episodes identical (outcome, stall class, steps, path, activations) |
| Same results with 1 and 4 processes | 690 of 690 identical |
| Simulator failures in the pilot | None |
| Margin violations or collisions with the filter | None |

**Missing:**
1. A protocol with fixed hypotheses, committed before the full run.
2. An analysis script for effects *between* conditions, with figures.
3. Unit tests for the generator (doorway width, safe start, same start and goal across conditions).

---

## 3. Proposed scenario definitions

| | A: reference | B: moderate shift | C: severe shift |
|---|---|---|---|
| Layout | Training generator, expert stage | Same generator, tighter | **Wall across the workspace with one doorway**, plus free discs |
| Requested obstacles | 8–15 | 14–18 | Wall + 3–6 |
| Spacing | 1.0 m | 0.8 m | Wall discs overlap; others 0.8 m; doorway 1.5–1.8 m |

**Measured on 200 screened scenarios (no policy involved):**

| | A | B | C |
|---|---|---|---|
| Obstacles placed, mean (range) | 9.3 (7–12) | 13.3 (10–16) | 23.1 (19–30) |
| Smallest gap between obstacles | 1.00–1.43 m | 0.80–0.96 m | Overlapping |
| Area where the filter's margins hold | 51 % | 38 % | 52 % |
| Obstacles with a neighbour too close to pass between (< 1.2 m) | 53 % | 83 % | 90 % |
| Shortest safe path, mean | 6.4 m | 7.7 m | 8.0 m |

Example layouts: `geometry/example_layouts.png`.

**Why these are real shifts, not new seeds**
- The training generator never places two obstacles less than 1.0 m apart. Every scenario in B and C has a smaller gap, so **no B or C layout can occur in training**, whatever the seed.
- A new seed only draws another sample from the same distribution. That is condition A.
- C changes the *structure*: training only has separate round obstacles, while C has a connected wall the robot must go around.

**Design choices**
- **Same start, heading and goal** for scenario *i* in A, B and C. Only the obstacles differ.
- **Screening.** A seed is used only if a path that keeps the margins exists in all three conditions. Of 304 seeds, 200 passed; B failed in 71 and C in 43. The results therefore apply to solvable scenarios only.
- **Goal distances** use the paper's corrected generator (5 m or more), in all conditions. Training used the older version, which also gives shorter goals. A is thus the training distribution for obstacles, but only the longer part of it for distance.

---

## 4. Evaluation matrix

Each learned cell has 5 seeds.

| Cell | Method | Role |
|---|---|---|
| U, off | PPO | Core |
| U, on | PPO + Safety Filter | Core |
| U, recovery | Full SafeNav-RL | Core |
| L, off | PPO-Lagrangian | Core |
| F, on / F, recovery | The same with filter-trained agents | Both agent types, as in the paper |
| L, on / L, recovery | PPO-Lagrangian with the added layers | Separates policy from layers |
| U, recovery with sensor-built map | SafeNav-RL without the exact map | **Fairness control** |
| Planner only (1 run) | No learned policy | **Necessary control** |

- **Core:** 20 episodes per scenario and condition. **Full:** 46.
- Using U for the first three methods keeps the policy fixed, so differences come only from the filter and the recovery layer.

### Metrics

| Metric | Reliable? | Note |
|---|---|---|
| Success, collision | Yes | Leaving the workspace counts as a collision |
| Margin violation | Yes | Always 0 with the filter, by design. Informative only without it |
| Deadlock | Yes, with care | "Filter-blocked" cannot occur without the filter. Compare the total. Report timeouts while moving next to it |
| Path length, completion time | Only for successes | Methods succeed on different scenarios. Compare on scenarios both solve, or relative to the shortest path |
| Recovery activations | Yes | Only for methods with recovery |
| Recovery success | **Needs clarification** | The code and the supplement count a drop of at least 1 m in remaining path. A code comment also counts reaching the goal. In round 4 at most 4 of 2,037 activations could differ. State the 1 m rule |

**Step limit.** Paths are longer in B and C, so the 400-step limit could look like a generalisation failure. The runner scores each episode at 400 steps (main result) and at 800 (sensitivity).

---

## 5. Runtime and resources

**Pilot (5 scenarios per condition, all 10 cells, 690 episodes, on battery):**

| | 1 process | 4 processes |
|---|---|---|
| Wall time | 213 s | 83 s (2.6 × faster) |
| CPU time | 203 s | 313 s |
| Peak RAM | 269 MB | 4 × 267 MB (about 1.1 GB) |
| System CPU load | 17 % | 47 % |

**Mean time per episode (1 process):** A 0.20 s, B 0.32 s, C 0.37 s. The slowest episode took 1.1 s.

**The pilot outcomes are not results.** Five scenarios only test that the pipeline works.

**Estimates:**

| Scenarios per condition | Matrix | Episodes | 1 process | 4 processes |
|---|---|---|---|---|
| 20 (small) | Core | 1,200 | 5 min | 2 min |
| 20 (small) | Full | 2,760 | 14 min | 5 min |
| 100 | Core | 6,000 | 24 min | 9 min |
| 100 | Full | 13,800 | 69 min | 27 min |
| **300 (recommended)** | **Full** | **41,400** | **3.4 h** | **80 min** |

| Other step | Time |
|---|---|
| Generating and screening 300 scenarios | Under 1 min |
| Bootstrap statistics and figures | About 5 min (the PPO-Lagrangian analysis took 4.4 min) |

**Assumptions**
- Episodes are independent, so time grows about linearly with their number. Start-up is a small fixed cost (a few seconds).
- Five scenarios give a rough mean, because stalled episodes take much longer than successes. I therefore allow 1–2.5 h for the recommended run.
- Long runs can slow down through heat or other programs.

**Parallel use** is safe and worthwhile: each process has its own environment and output file. Four processes are a sensible limit while the laptop is in use. Run on mains power.

---

## 6. Scientific validity and risks

### 6.1 How many scenarios?

Expected half-width of the 95 % interval, in percentage points, estimated from existing results (500 scenarios for U and L, 200 for recovery):

| Comparison | n = 20 | 100 | 200 | **300** | 500 | No limit |
|---|---|---|---|---|---|---|
| Recovery − filter, success (U) | 17 | 8 | 6 | **5** | 4 | 1 |
| Change in success from A to a shift, recovery (U) | 22 | 10 | 7 | **6** | 4 | 0 |
| Is the recovery gain different under shift? (U) | 25 | 12 | 9 | **7** | 6 | 3 |
| PPO-Lagrangian − PPO, success | 19 | 12 | 11 | **11** | 10 | 10 |
| PPO-Lagrangian − PPO, collisions | 6 | 4 | 3 | **3** | 3 | 3 |

- **20 is too few** for any claim. It only tests the pipeline.
- **100 can show large effects** (about 14 points or more with 80 % power after Holm adjustment), but not whether a method's *advantage* changes under shift (about 20 points needed).
- **300 is recommended.** It detects about 8 points for the first row and about 13 for the third. Beyond 300 the gain is small.
- **More scenarios do not help the PPO-Lagrangian success comparison.** Only more training seeds would.
- These are planning values. They use a four-test adjustment and the old dense set as a stand-in for a shift. True variances in B and C may differ.

### 6.2 Risks

| Risk | Assessment | Handling |
|---|---|---|
| Training data in the test set | Very unlikely in A; impossible in B and C | New seeds from 11,000,000 |
| **Design chosen after seeing data** | B and C were chosen from geometry alone, before any policy ran on them. The pilot then showed 5 scenarios | Freeze both now. Pilot seeds are separate |
| **Different information** | Recovery and planner-only use the exact map; PPO and L use only sensors. In C this is a large advantage | Report the sensor-map version and planner-only |
| **Planner-only may win** | It did in round 4 (95 % against 85–86 %) | Always report it. Do not credit the learned policy with the planner's gain |
| Checkpoint selection | Uses training-type scenarios, so no test leakage. But L's checkpoints are much earlier | Same rule for all; state it; add L's final checkpoints as a sensitivity test |
| Very low success in C | Methods may become hard to compare | Report all outcome classes, not only success |
| The filter's guarantee | Still valid in B and C: obstacles are static and known, and starts are safe | "No collisions" with the filter is expected by design, not evidence of generalisation |
| Screening | Removes a third of the seeds, mostly because of B | Report the rates |

**Why not moving obstacles?**
- The filter's guarantee and the paper's analysis assume static obstacles. With moving ones, the current filter can fail by construction.
- The observation has no obstacle speeds, and the recovery planner uses a static map.
- It would need a new filter, a new planner model and a new analysis: a different study.

### 6.3 Which claims would be possible?

| Claim | Supported? |
|---|---|
| "Method X keeps / loses Y points of success under these two layout shifts" | Yes |
| "The recovery gain holds (or not) under these shifts" | Yes |
| "SafeNav-RL generalises to unseen environments" | **No**: one simulator, one robot, two shifts |
| "The learned policy generalises better" | Only if it also holds against planner-only and with the sensor-built map |
| "Robust to real-world conditions" | **No** |

---

## 7. Recommended configuration

| Item | Choice |
|---|---|
| Conditions | A, B and C as in section 3, frozen |
| Scenarios | 300 per condition, seeds from 11,000,000, screened jointly |
| Methods | Full matrix (10 cells), existing checkpoints, policy mean |
| Main score | 400 steps; 800 steps as sensitivity |
| Primary tests (suggested, Holm over 4, U agents) | Recovery − filter, success, in B and in C; change of this gain from A to B and from A to C |
| Secondary | Everything else, including all PPO-Lagrangian contrasts |
| Statistics | Paired hierarchical bootstrap, 10,000 replicates; scenarios resampled jointly, also across A, B and C |
| Execution | 4 processes, mains power |

**Optional:** a separate sensor-noise test. It should not be mixed into B or C.

---

## 8. Commands

Run from `C:\Users\user\Desktop\GITHUB\SafeNav-RL-ppo-lagrangian`.

**Pilot (already run).** The manifest command refuses to overwrite an existing file, and finished parts are skipped.

```
python experiments/distribution_shift/run_shift.py --verify-round4 20 --out experiments/distribution_shift/checks/round4_consistency
python experiments/distribution_shift/shift_scenarios.py --base 10900000 --n 5 --out experiments/distribution_shift/pilot/manifest.json
python experiments/distribution_shift/run_shift.py --manifest experiments/distribution_shift/pilot/manifest.json --out experiments/distribution_shift/pilot/jobs1 --cells full --jobs 1
python experiments/distribution_shift/run_shift.py --manifest experiments/distribution_shift/pilot/manifest.json --out experiments/distribution_shift/pilot/jobs4 --cells full --jobs 4
```

**Full experiment (NOT run; only after the protocol is approved and committed):**

```
python experiments/distribution_shift/shift_scenarios.py --base 11000000 --n 300 --out experiments/distribution_shift/full/manifest.json
python experiments/distribution_shift/run_shift.py --manifest experiments/distribution_shift/full/manifest.json --out experiments/distribution_shift/full --cells full --jobs 4
```

If it is interrupted, run the second command again; it continues with the missing parts. The analysis command will follow with the analysis script.

---

## 9. Go / no-go

| Option | Decision | Reason |
|---|---|---|
| Static shifts A, B, C; 300 scenarios; full matrix | **GO** | Low cost, checked pipeline, genuine shifts |
| Core matrix only | Possible, not advised | Leaves out planner-only and the sensor-built map, which reviewers are likely to ask about |
| 20 scenarios | **NO-GO** as evidence | Intervals of ±17–25 points for the main comparisons |
| Moving obstacles | **NO-GO** for this paper | Breaks the filter's assumptions |

**Conditions for GO:**
1. Approve the definitions of B and C and the primary tests.
2. Commit the protocol and the analysis script before the full run.
3. Back up the PPO-Lagrangian checkpoints.

---

## 10. Files

**Created, all in `experiments/distribution_shift/`:**
- this report;
- `shift_scenarios.py`, `run_shift.py`, `precision_estimate.py`, `candidate_geometry.py`;
- `geometry/`: `geometry_200_scenarios.json`, `candidate_table.txt`, `example_layouts.png`;
- `checks/round4_consistency/`: `verify.json` and 7 CSV files;
- `pilot/`: `manifest.json`, and `jobs1/` and `jobs4/` with `episodes.csv`, `run_records.jsonl` and 138 part files each.

Python also wrote cache folders (`__pycache__`). Temporary files went to the session's scratch folder, outside the repository.

**Modified:** no existing file.
