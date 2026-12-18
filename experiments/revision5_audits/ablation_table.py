"""ablation_table.py — PPO / PPO + filter / SafeNav-RL from stored episodes of the paper's own sets (nothing is run)."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "research/experiments"
DEAD = ["filter-blocked", "self-stop", "other stall"]
NM = {"nofilter": "PPO", "baseline": "PPO + filter", "C": "SafeNav-RL", "planner_only": "Planner only", "off": "PPO", "on": "PPO + filter", "recovery": "SafeNav-RL"}
AG = {"unfiltered": "U", "filtered": "F", "map": "-"}
parts = []
e = pd.read_csv(ROOT / "experiments/ppo_lagrangian/results/eval_S1/episodes.csv")
parts.append(e[e.stage == "expert"].assign(set="test set (clipped goals), 100", method=lambda x: x["filter"], acts=lambda x: x.recovery_activations))
for nm, p in (("round 3, 500", "round3/results/main"), ("round 4, 200", "round4/results/r_expert"), ("round 4 dense, 200", "round4/results/r_dense")):
    x = pd.read_csv(R / p / "episodes.csv", low_memory=False)
    parts.append(x[x.method.isin(["nofilter", "baseline", "C", "planner_only"])].assign(set=nm, acts=lambda v: v.activations, agent=lambda v: v.agent.map(AG)))
d = pd.concat(parts)
d["class"] = d["class"].fillna("")
d["method"] = d.method.map(NM)
g = d.groupby(["set", "agent", "method"])
t = pd.DataFrame({"episodes": g.size(), "success": g.outcome.apply(lambda x: 100 * (x == "success").mean()), "collision": g.outcome.apply(lambda x: 100 * (x == "collision").mean()),
                  "deadlock": g["class"].apply(lambda x: 100 * x.isin(DEAD).mean()), "filter_blocked": g["class"].apply(lambda x: 100 * (x == "filter-blocked").mean()),
                  "self_stop": g["class"].apply(lambda x: 100 * (x == "self-stop").mean()), "moving_timeout": g["class"].apply(lambda x: 100 * (x == "moving").mean()),
                  "episodes_with_recovery": g.acts.apply(lambda x: 100 * (x > 0).mean()), "activations_per_episode": g.acts.mean()}).round(2).reset_index()
out = ROOT / "experiments/revision5_audits/ablation"
out.mkdir(exist_ok=True)
t.to_csv(out / "ablation_existing_data.csv", index=False)
pd.set_option("display.width", 250)
print(t.to_string())
