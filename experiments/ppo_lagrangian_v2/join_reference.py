"""
join_reference.py — joins the new L episodes with the stored U and F episodes, which are not re-run.

U and F rows come unchanged from experiments/ppo_lagrangian/results/eval_{S1,S2}/episodes.csv (same evaluator, same scenarios);
check_validity.py then compares them with the paper's benchmark. L rows of version 1 are dropped here and stay in that folder.
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OLD, NEW = HERE.parent / "ppo_lagrangian" / "results", HERE / "results"
for name in ("eval_S1", "eval_S2", "eval_S1_final"):
    new = pd.read_csv(NEW / "L_only" / name / "episodes.csv")
    assert set(new.agent) == {"L"} and new.checkpoint.str.contains("ppo_lagrangian_v2").all(), "not the corrected agents"
    parts = [new]
    if name != "eval_S1_final":
        old = pd.read_csv(OLD / name / "episodes.csv")
        ref = old[old.agent.isin(["U", "F"])]
        key = ["filter", "stage", "episode_seed"]
        assert set(map(tuple, new[key].drop_duplicates().to_numpy())) == set(map(tuple, ref[key].drop_duplicates().to_numpy())), "scenarios differ"
        parts.append(ref)
    (NEW / name).mkdir(parents=True, exist_ok=True)
    pd.concat(parts).to_csv(NEW / name / "episodes.csv", index=False)
    print(name, {a: len(g) for a, g in pd.concat(parts).groupby("agent")})
