# Audit: "15–25 obstacles" in the dense scenario sets

17 December 2026. Script: `audit_obstacle_counts.py`. Data: `obstacle_counts/summary.csv`, `per_scenario.csv`.

## Finding

**The "dense" sets never contained 15 obstacles.** 15–25 is the number *requested* from the generator. The number placed was 8–14, with a mean of 10.7. The standard expert sets hold about 9.5, so "dense" means about one obstacle more.

| Set | Scenarios | Requested, range (mean) | Placed, range (mean) | Scenarios with 15 or more |
|---|---|---|---|---|
| E3 expert (round 2) | 1,000 | 8–15 (11.6) | 6–13 (9.5) | 0 |
| **E3-dense (round 2, exploratory)** | 500 | 15–25 (20.0) | **8–14 (10.7)** | **0** |
| Robustness, expert (round 4) | 200 | 8–15 (11.5) | 7–13 (9.4) | 0 |
| **Robustness, dense (round 4, confirmatory)** | 200 | 15–25 (20.1) | **8–13 (10.7)** | **0** |

## Cause

`safenav/env/obstacle_map.py` keeps 1.0 m between obstacles and 1.0 m to the walls, and 1.5 m to the start and goal. It tries 200 positions per obstacle and then skips it without a message. A 10 m × 10 m workspace is full at about 8–14 obstacles, whatever number is requested. In the dense sets, no scenario received all its requested obstacles.

## How this was verified

- Every scenario was rebuilt from its seed and the options in its run record.
- Rebuilt start–goal distances equal the stored ones in all sets that store them (4,400 scenarios, 0 mismatches).
- The stored shortest-path cost at the start depends on the obstacles. It is equal in all 1,400 scenarios of rounds 3 and 4.
- The run records contain `min_obstacles=15`, `max_obstacles=25`, which confirms the requested range.

## Are the results still valid?

**Yes, the results stand; the description was wrong.** Every method ran on the same scenarios, and the episodes reproduce. What changes is the reading:

- The dense condition is a **small** increase in density (about +13 %), made of layouts the training generator can also produce. It is not evidence for out-of-distribution generalisation.
- Success of the baseline still fell (round 4: 43.0 → 33.2 % and 49.1 → 34.0 %), on different scenarios.
- **One dense scenario (seed 4420198) has no safe path to the goal.** All its 20 episodes are timeouts, in both methods. It stays in the data. It lowers every dense success rate by at most 0.5 points and does not change the paired differences.

The new distribution-shift experiment was designed to fill this gap: its scenarios cannot be produced by the training generator.

## Corrections

| Place | Old | Status |
|---|---|---|
| Manuscript, "Corrected generator" | "15–25 requested obstacles" | Correct, but the placed number was missing: added |
| Manuscript, E3 results | "dense variant (15–25 obstacles)" | Wrong: corrected |
| Manuscript, "Robustness" | "15–25 obstacles" | Wrong: corrected |
| Manuscript, Table 6 (row "dense") | No number | Note added |
| Figures 13 and 14, axis labels | "dense, 15–25 obstacles" | Wrong: redrawn |
| Supplement | Not stated | Table of placed counts added |
| `README.md` lines 244 and 290; `paper_draft/minimum_experiments.md` line 33 | "15–25 obstacles" | Wrong: corrected on the local branch. The public page changes when the author pushes |
| Public draft `paper_draft/manuscript.tex` (3 places) and its PDF | "15–25 obstacles" | Corrected on the local branch, PDF rebuilt |
| Round-2 README, round-4 protocol | "15–25 requested obstacles" | Correct; historical records are not edited |
| Cover letter, highlights | Not mentioned | No change needed |
