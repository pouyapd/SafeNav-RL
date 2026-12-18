"""ppo_lagrangian_selection.py — checkpoint selection of L against U and F, from the stored training logs. Nothing is run. Argument v2: corrected L."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DIRS = {"U": "results/training_logs/unfiltered", "F": "results/training_logs/filtered", "L": "experiments/ppo_lagrangian_v2/runs" if "v2" in sys.argv else "experiments/ppo_lagrangian/runs"}
rows, matched = [], []
val = {(a, s): pd.read_csv(ROOT / d / f"seed_{s}/validation.csv") for a, d in DIRS.items() for s in range(5)}
for (a, s), v in val.items():
    p = pd.read_csv(ROOT / DIRS[a] / f"seed_{s}/progress.csv")
    key = list(zip(v.success_rate, -v.collision_rate, v.mean_return))
    i = max(range(len(key)), key=lambda j: key[j])             # first maximum = the rule in callbacks.py
    ex = p[p.stage == "expert"].timestep
    r = {"agent": a, "seed": s, "validations": len(v), "selected_step": int(v.timestep[i]), "expert_stage_from": int(ex.iloc[0]) if len(ex) else None,
         "val_success_selected": v.success_rate[i], "val_collision_selected": v.collision_rate[i], "val_success_last": v.success_rate.iloc[-1],
         "val_success_mean_last_5": v.success_rate.iloc[-5:].mean(), "entropy_last": p.entropy.iloc[-1]}
    if a == "L":
        l = pd.read_csv(ROOT / DIRS[a] / f"seed_{s}/lagrangian.csv")
        k = int((l.timestep - v.timestep[i]).abs().idxmin())
        r.update(lambda_selected=l.lagrange_multiplier[k], lambda_last=l.lagrange_multiplier.iloc[-1], lambda_never_fell=bool((l.lagrange_multiplier.diff().dropna() >= 0).all()),
                 zero_cost_rollouts_last_quarter=float((l.ep_cost_mean[l.timestep > 750_000] == 0).mean()))
        for b in "UF":
            w = val[(b, s)]
            matched.append({"seed": s, "step": int(v.timestep[i]), "L": v.success_rate[i], b: float(w.success_rate[w.timestep == v.timestep[i]].iloc[0])})
    rows.append(r)
r = pd.DataFrame(rows)
m = pd.DataFrame(matched).groupby(["seed", "step"]).first().reset_index()
out = ROOT / "experiments/revision5_audits" / ("ppo_lagrangian_v2" if "v2" in sys.argv else "ppo_lagrangian")
out.mkdir(exist_ok=True)
r.round(4).to_csv(out / "checkpoint_selection.csv", index=False)
m.round(4).to_csv(out / "validation_at_matched_steps.csv", index=False)
pd.set_option("display.width", 250)
print(r.round(3).to_string())
print(m.round(3).to_string(), "\nmeans", m[["L", "U", "F"]].mean().round(3).to_dict())
c = pd.DataFrame({a: np.mean([val[(a, s)].success_rate for s in range(5)], axis=0) for a in DIRS}, index=val[("U", 0)].timestep)
c.round(4).to_csv(out / "validation_curves_mean.csv")
print(c.round(2).T.to_string())
