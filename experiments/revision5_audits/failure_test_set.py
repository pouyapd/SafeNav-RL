"""failure_test_set.py — failures of L, U and F on the expert test set (reads test_set_end_states.csv in failures/ or in the folder given)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from failure_geometry import CATS, features, scenario_bootstrap   # noqa: E402

pd.set_option("display.width", 220)
out = HERE / (sys.argv[1] if len(sys.argv) > 1 else "failures")
d = pd.read_csv(out / "test_set_end_states.csv")
obs = d.obstacles.map(lambda t: np.array([[float(v) for v in o.split(",")] for o in t.split(";")]))
f = pd.DataFrame([features((r.start_x, r.start_y), (r.goal_x, r.goal_y), (r.end_x, r.end_y), r.end_heading, o) for r, o in zip(d.itertuples(), obs)])
d = pd.concat([d.drop(columns="obstacles"), f], axis=1)
d["class"] = d["class"].fillna("")
d["self_stop"], d["deadlock"] = d["class"] == "self-stop", d["class"].isin(["self-stop", "filter-blocked", "other stall"])
d.to_csv(out / "test_set_features.csv", index=False)
g = d[d.self_stop].groupby(["agent", "configuration"])
t = g.agg(n=("steps", "size"), stop_step=("stop_step", "median"), goal_left_m=("end_goal_m", "median"), progress_m=("progress_m", "median"),
          barrier_m=("end_obstacle_barrier_m", "median"), line_blocked=("end_line_blocked", "mean"), heading_error=("heading_error_deg", "median"),
          raw_speed=("tail_raw_speed", "median"), stopped_in_first_10_steps=("stop_step", lambda x: (x <= 10).mean()))
print(t.round(3).to_string())
c = d[d.self_stop].groupby(["agent", "configuration"]).category.value_counts(normalize=True).unstack().reindex(columns=CATS).fillna(0) * 100
print(c.round(1).to_string())
d["long_goal"] = d.start_goal_m >= d.groupby("episode_seed").start_goal_m.first().median()
d["many_obstacles"] = d.n_obstacles >= 10
rows = []
for a in "LUF":
    for conf in ("off", "on"):
        s = d[(d.agent == a) & (d.configuration == conf)]
        for col in ("start_line_blocked", "long_goal", "many_obstacles"):
            hi, lo, l, u = scenario_bootstrap(s.assign(y=s.deadlock.astype(float)), col, "y")
            rows.append({"agent": a, "configuration": conf, "factor": col, "deadlock_with": hi, "deadlock_without": lo, "difference": hi - lo, "lo": l, "hi": u,
                         "scenarios_with": int(s.groupby("episode_seed")[col].first().sum())})
r = pd.DataFrame(rows).round(1)
print(r.to_string())
t.join(c).round(4).to_csv(out / "test_set_self_stops.csv")
r.to_csv(out / "test_set_environment.csv", index=False)
