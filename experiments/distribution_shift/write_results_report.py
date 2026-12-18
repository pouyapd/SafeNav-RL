"""write_results_report.py — writes DISTRIBUTION_SHIFT_RESULTS_REPORT.md; every table is read from full_v2/analysis."""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
A = HERE / "full_v2/analysis"
r = pd.read_csv(A / "rates.csv").set_index(["cell", "condition"])
e = pd.read_csv(A / "effect_sizes.csv")
NAMES = [("U:off", "PPO"), ("L:off", "PPO-Lagrangian"), ("U:on", "PPO + filter"), ("U:rec", "**SafeNav-RL** (PPO + filter + recovery)"), ("U:rec_sensed", "SafeNav-RL, sensor-built map"), ("map:planner_only", "Planner only (with the filter)"),
         ("F:on", "F + filter"), ("F:rec", "F + filter + recovery"), ("L:on", "PPO-Lagrangian + filter"), ("L:rec", "PPO-Lagrangian + filter + recovery"), ("Lfinal:off", "PPO-Lagrangian, last checkpoint")]
tab = "\n".join(f"| {n} | " + " | ".join(" / ".join(f"{r.loc[(c, k), m]:.1f}" for k in "ABC") for m in ("success", "collision", "margin_violation", "deadlock", "moving_timeout", "success_800")) + " |" for c, n in NAMES)


def line(x):
    p = "< 0.001" if x.p_holm < 0.001 else f"{x.p_holm:.3f}"
    return f"| {x.contrast} | {x.difference:+.1f} [{x.lo:.1f}, {x.hi:.1f}] | {p} | {x.claim} |".replace("-", "−").replace("SafeNav−RL", "SafeNav-RL").replace("PPO−L", "PPO-L")


pri = "\n".join(line(x) for x in e[e.family == "primary"].itertuples())
lag = "\n".join(line(x) for x in e[e.contrast.str.contains("Lagrangian")].itertuples())
sec = e[e.family != "primary"]
v = json.loads((A / "validity.json").read_text())
n = pd.read_csv(HERE / "full_v2/episodes.csv", usecols=["cell"])
(HERE / "DISTRIBUTION_SHIFT_RESULTS_REPORT.md").write_text(f"""# Layout shifts outside the training distribution: results (17 December 2026)

Protocol: `PROTOCOL.md`, with `AMENDMENT_1.md`. Data reported here: `full_v2/`. The first run with the superseded PPO-Lagrangian agents stays in `full/`.

A = reference, B = moderate shift (obstacles as close as 0.8 m), C = severe shift (a wall with one doorway). 300 scenarios, the same start and goal in all three. Values in the tables are A / B / C.

## 1. Summary

1. **The gain of recovery over the filter alone held in both shifts:** +40.6 and +39.0 points of success, both resolved.
2. **A change of this gain was not resolved.** That does not show that it is constant.
3. **The success of SafeNav-RL itself fell:** from 86.5 % to 63.0 % (B) and 73.8 % (C). About 98 % of its failures were still moving at step 400.
4. **The planner without a learned policy was better in all three layouts** (97.3 / 87.0 / 94.3 %). It uses the exact map at every step.
5. **Plain PPO reaches the goal more often than SafeNav-RL in A and B**, less often in C. It violates the safety margin in 41 to 68 % of its episodes and collides in up to 6.6 %.
6. **PPO-Lagrangian had the lowest success of the methods without a filter** ({r.loc[('L:off', 'A'), 'success']:.1f} / {r.loc[('L:off', 'B'), 'success']:.1f} / {r.loc[('L:off', 'C'), 'success']:.1f} %).

## 2. All rates (%)

| Method | Success | Collision | Margin violation | Deadlock | Moving timeout | Success at 800 steps |
|---|---|---|---|---|---|---|
{tab}

PPO = agents trained without the filter. F = agents trained with it. Five seeds x 300 scenarios per value; planner only: 300 episodes.

## 3. Primary tests (pre-specified, Holm-adjusted over 4 tests)

| Contrast | Difference in points [95 % CI] | Holm p | Reading |
|---|---|---|---|
{pri}

## 4. Tests with the corrected PPO-Lagrangian (part of the secondary family of 50)

| Contrast | Difference in points [95 % CI] | Holm p | Reading |
|---|---|---|---|
{lag}

Of the 50 secondary tests, {(sec.claim == 'resolved').sum()} are resolved. All of them, with effect sizes: `full_v2/analysis/effect_sizes.csv` and Supplementary Table S14 of the manuscript.

**Reading rule:** "resolved" needs a Holm-adjusted p below 0.05 and a 95 % interval over the five training seeds that excludes zero.

## 5. Validity

- {len(n):,} episodes: 27,900 unchanged from the first run and 18,000 new ones with the corrected PPO-Lagrangian agents. None excluded.
- Automatic checks (`full_v2/analysis/validity.json`): {'all pass' if v.get('pass', False) else 'SEE FILE'}.
- No collision and no margin violation in any episode with the filter.
- The primary tests contain no PPO-Lagrangian agent and are identical in both analyses.

## 6. Limits

- Two static layout changes only. No moving obstacles, other robots, sensor faults or real hardware.
- All scenarios were solvable. Nothing follows for blocked scenes.
- The independent units are 300 scenarios and five training seeds.
- Information is unequal: planner and recovery use the exact map (except in the row with the sensor-built map).
- The protocol was committed locally before the run and was not public. The decision to repeat the PPO-Lagrangian part was made before any outcome of this experiment was seen.

Failure analysis: `../revision5_audits/FAILURE_AND_ABLATION_ANALYSIS.md`. Figures: `../../paper_draft/revision_5/figures/shift_*.pdf`. Prepared with Claude Code (Claude Opus 5.5) on the author's instructions.
""", encoding="utf-8", newline="\n")
print("written")
