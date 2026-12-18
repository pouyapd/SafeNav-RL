"""
failures_shift.py — exploratory failure and doorway analysis of the shift experiment (PROTOCOL.md section 5, "Exploratory").
Written before the outcomes of the full run were seen. Descriptive; no tests. Reads episodes.csv and manifest.json of a results directory.

    python experiments/distribution_shift/failures_shift.py [results directory, default full]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "revision5_audits"))
from failure_geometry import CATS, features, scenario_bootstrap   # noqa: E402

DEAD = ["filter-blocked", "self-stop", "other stall"]
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "full"
out = RES / "analysis/failures"
out.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 250, "display.max_columns", 40)
man = {s["seed"]: s for s in json.loads((RES / "manifest.json").read_text(encoding="utf-8"))["scenarios"]}
d = pd.read_csv(RES / "episodes.csv")
d["class"] = d["class"].fillna("")
rows = []
for r in d.itertuples():
    s = man[r.episode_seed][r.condition]
    f = features(s["start"], s["goal"], (r.end_x, r.end_y), r.end_heading, s["obstacles"])
    u = np.array(s["goal"]) - np.array(s["start"])
    f["detour"] = s["oracle_path_m"] / s["start_goal_m"]
    f["beyond_wall"] = float((np.array([r.end_x, r.end_y]) - np.array(s["door_centre"])) @ u > 0) if r.condition == "C" else np.nan
    f["door_width"], f["door_third"] = (s["door_width_m"], s["door_offset_third"]) if r.condition == "C" else (np.nan, np.nan)
    rows.append(f)
d = pd.concat([d.drop(columns=["start_goal_m", "end_goal_m"]).reset_index(drop=True), pd.DataFrame(rows)], axis=1)
d["deadlock"], d["success"] = d["class"].isin(DEAD).astype(float), (d.outcome == "success").astype(float)
d["collision"] = (d.outcome == "collision").astype(float)

# 1. where robots stop
st = d[d["class"].isin(["self-stop", "filter-blocked"])]
t = st.groupby(["cell", "condition", "class"]).agg(n=("steps", "size"), goal_left_m=("end_goal_m", "median"), progress_m=("progress_m", "median"), obstacle_barrier_m=("end_obstacle_barrier_m", "median"),
                                                   line_blocked=("end_line_blocked", "mean"), beyond_wall=("beyond_wall", "mean"))
c = st.groupby(["cell", "condition", "class"]).category.value_counts(normalize=True).unstack().reindex(columns=CATS).fillna(0)
t.join(c).round(4).to_csv(out / "stops.csv")
print(t.join(100 * c).round(2).to_string())

# 2. scenario features that go with deadlock (conditions A and B; in C the line is blocked by design)
rows = []
for cell in sorted(d.cell.unique()):
    for k in "ABC":
        s = d[(d.cell == cell) & (d.condition == k)].copy()
        s["large_detour"] = s.detour > 1.1
        for col in ("start_line_blocked", "large_detour"):
            if s[col].nunique() < 2 or cell.startswith("map"):
                continue
            hi, lo, l, u = scenario_bootstrap(s, col, "deadlock")
            rows.append([cell, k, col, int(s.groupby("episode_seed")[col].first().sum()), hi, lo, hi - lo, l, u])
e = pd.DataFrame(rows, columns=["cell", "condition", "factor", "scenarios_with", "deadlock_with", "deadlock_without", "difference", "lo", "hi"]).round(1)
e.to_csv(out / "environment.csv", index=False)
print(e.to_string())

# 3. recovery
r = d[d.configuration.str.startswith("rec")].copy()
r["active"] = r.activations > 0
a = r.groupby(["cell", "condition"]).agg(episodes=("steps", "size"), with_activation=("active", "mean"), activations=("activations", "sum"), activations_success=("activations_success", "sum"),
                                         recovery_share_of_steps=("recovery_steps", "sum"), steps=("steps", "sum"))
a["recovery_success"], a["recovery_share_of_steps"] = a.activations_success / a.activations, a.recovery_share_of_steps / a.steps
q = r[r.active].groupby(["cell", "condition"]).agg(success_if_active=("success", "mean"), first_activation_s=("first_activation_step", lambda x: 0.1 * x.median()))
n = r[~r.active].groupby(["cell", "condition"]).agg(success_if_not_active=("success", "mean"))
a = a.join(q).join(n).round(4)
a.to_csv(out / "recovery.csv")
print(a.to_string())
x = r.assign(reason=r.exit_reasons.fillna("").str.split(";")).explode("reason")
x = x[x.reason != ""].groupby(["cell", "condition"]).reason.value_counts().unstack().fillna(0).astype(int)
x.to_csv(out / "recovery_exit_reasons.csv")
print(x.to_string())
f = r[r.outcome != "success"].groupby(["cell", "condition"]).agg(failures=("steps", "size"), moving=("class", lambda v: (v == "moving").mean()), success_by_800=("outcome_ext", lambda v: (v == "success").mean()),
                                                               goal_left_m=("end_goal_m", "median"), beyond_wall=("beyond_wall", "mean"))
f.round(4).to_csv(out / "remaining_failures_with_recovery.csv")
print(f.round(3).to_string())

# 4. doorway design (condition C): 9 cells, 33-34 scenarios each
w = d[d.condition == "C"]
g = w.groupby(["cell", "door_width", "door_third"]).agg(scenarios=("episode_seed", "nunique"), success=("success", "mean"), deadlock=("deadlock", "mean"), collision=("collision", "mean"))
g.round(4).to_csv(out / "doorway.csv")
for by in ("door_width", "door_third"):
    print((100 * w.groupby(["cell", by])[["success", "deadlock", "collision"]].mean().unstack()).round(1).to_string())
rows = []
for cell in sorted(w.cell.unique()):
    s = w[w.cell == cell].copy()
    s["wide"], s["far"] = s.door_width > 1.7, s.door_third == 2
    for col, keep in (("wide", s.door_width != 1.65), ("far", s.door_third != 1)):
        hi, lo, l, u = scenario_bootstrap(s[keep], col, "success")
        rows.append([cell, {"wide": "1.80 m - 1.50 m", "far": "far third - near third"}[col], hi, lo, hi - lo, l, u])
z = pd.DataFrame(rows, columns=["cell", "contrast", "success_first", "success_second", "difference", "lo", "hi"]).round(1)
z.to_csv(out / "doorway_contrasts.csv", index=False)
print(z.to_string())
