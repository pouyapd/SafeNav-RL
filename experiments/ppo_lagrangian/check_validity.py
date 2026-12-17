"""
check_validity.py — the validity checks of PROTOCOL.md section 6. Exit code 1 if any check fails.

  1. U and F on S1 (off and on) reproduce results/benchmark/episodes.csv: outcome, steps, interventions identical.
  2. Cost steps are 0 in every episode with the filter (on and recovery).
  3. All five PPO-Lagrangian runs reached 10^6 steps.
"""

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--runs", default=str(HERE / "runs"))
    a = ap.parse_args()
    res, runs = Path(a.results), Path(a.runs)
    ok, report = True, {}
    s1 = pd.read_csv(res / "eval_S1" / "episodes.csv")
    b = pd.read_csv(ROOT / "results" / "benchmark" / "episodes.csv")
    b = b[b.method.str.startswith("PPO")].copy()
    b["agent"] = b.method.map({"PPO (no filter in training)": "U", "PPO (filter in training)": "F"})
    b["filter"] = b.safety_filter.map({True: "on", False: "off"})
    # the benchmark labels leaving the workspace "out_of_bounds"; the environment (and evaluate.py) count it as a
    # collision (info["collision"] = obstacle collision or out of bounds), so compare on that category
    b["outcome"] = b.outcome.replace({"out_of_bounds": "collision"})
    e = s1[s1.agent.isin(["U", "F"]) & s1["filter"].isin(["off", "on"])]
    m = e.merge(b, on=["agent", "filter", "train_seed", "stage", "episode_seed"], suffixes=("", "_b"))
    same = (m.outcome == m.outcome_b) & (m.steps == m.steps_b) & (m.interventions == m.interventions_b)
    # 2 agents x 5 seeds x 3 stages x 100 scenarios x 2 configurations (was 3000, a counting error; logs/notes.md)
    c1 = len(m) == len(e) == 6000 and bool(same.all())
    report["1_benchmark_reproduced"] = {"evaluated": len(e), "matched": len(m), "identical": int(same.sum()), "pass": c1}
    ok &= c1
    filt = pd.concat([pd.read_csv(res / n / "episodes.csv") for n in ("eval_S1", "eval_S2", "eval_S1_final")])
    filt = filt[filt["filter"].isin(["on", "recovery"])]
    c2 = bool((filt.cost_steps == 0).all())
    report["2_no_cost_with_filter"] = {"episodes": len(filt), "max_cost_steps": float(filt.cost_steps.max()), "pass": c2}
    ok &= c2
    steps = {}
    for s in range(5):
        p = runs / f"seed_{s}" / "train_summary.json"
        steps[s] = json.loads(p.read_text())["timesteps"] if p.is_file() else None
    c3 = all(v is not None and v >= 1_000_000 for v in steps.values())
    report["3_all_runs_complete"] = {"timesteps": steps, "pass": c3}
    ok &= c3
    report["all_pass"] = bool(ok)
    res.mkdir(exist_ok=True)
    (res / "validity_checks.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
