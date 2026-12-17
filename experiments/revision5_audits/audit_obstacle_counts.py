"""
audit_obstacle_counts.py — requested and placed obstacle counts of every scenario set used in the paper.

Each set is rebuilt from its seeds and the options in its run record. The rebuilt scenarios are matched with the stored
episodes: start-goal distance (all sets that store it) and the geodesic start cost (round 4; it depends on the obstacles).

    python experiments/revision5_audits/audit_obstacle_counts.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from safenav.config import get_stage, load_config            # noqa: E402
from safenav.factory import make_env                         # noqa: E402
from safenav.recovery import GeodesicField                   # noqa: E402

R2, R3, R4 = (ROOT / "research/experiments" / r / "results" for r in ("round2", "round3", "round4"))
DENSE = {"min_obstacles": 15, "max_obstacles": 25}
SETS = [  # name, stage, first seed, n, goal sampling, stage overrides, stored episodes, heading perturbed
    ("Test set, beginner", "beginner", 2_000_000, 100, "clip", {}, None, 0), ("Test set, intermediate", "intermediate", 2_100_000, 100, "clip", {}, None, 0),
    ("Test set, expert", "expert", 2_200_000, 100, "clip", {}, None, 0), ("Fresh set, expert (round 1)", "expert", 9_000_000, 500, "clip", {}, None, 0),
    ("E1a, expert (round 2)", "expert", 5_000_000, 500, "clip", {}, None, 0), ("E4, expert (round 2)", "expert", 6_500_000, 500, "clip", {}, R2 / "e4_mean", 0),
    ("E3, intermediate (round 2)", "intermediate", 7_500_000, 1000, "rejection", {}, R2 / "e3_intermediate_mean", 0),
    ("E3, expert (round 2)", "expert", 7_600_000, 1000, "rejection", {}, R2 / "e3_expert_mean", 0),
    ("E3-dense (round 2, exploratory)", "expert", 6_000_000, 500, "rejection", DENSE, R2 / "e3_dense_mean", 0),
    ("Recovery, expert (round 3)", "expert", 8_500_000, 500, "rejection", {}, R3 / "main", 0),
    ("Latency, expert (round 4)", "expert", 4_200_000, 100, "rejection", {}, R4 / "latency", 0),
    ("Robustness, expert (round 4)", "expert", 4_400_000, 200, "rejection", {}, R4 / "r_expert", 0),
    ("Robustness, intermediate (round 4)", "intermediate", 4_410_000, 200, "rejection", {}, R4 / "r_intermediate", 0),
    ("Robustness, dense (round 4)", "expert", 4_420_000, 200, "rejection", DENSE, R4 / "r_dense", 0),
    ("Robustness, random heading (round 4)", "expert", 4_430_000, 200, "rejection", {}, R4 / "r_heading", 1)]


class CountingRng:
    """Passes everything through; remembers the first integers() draw, which is the requested obstacle count."""
    def __init__(self, rng):
        self.rng, self.requested = rng, None

    def integers(self, *a, **k):
        v = self.rng.integers(*a, **k)
        self.requested = int(v) if self.requested is None else self.requested
        return v

    def __getattr__(self, k):
        return getattr(self.rng, k)


def main():
    rows, per = [], []
    for name, stage, base, n, goal, over, src, _ in SETS:
        cfg = load_config(ROOT / "configs" / "default_config.yaml", overrides={"env.goal_sampling": goal})
        task = dict(get_stage(cfg, stage), **over)
        env = make_env(cfg, task=task, safety_filter=True)
        m = env.unwrapped.obstacle_map
        gen, req = type(m).generate, {}

        def patched(robot_pos, goal_pos, rng):
            r = CountingRng(rng)
            out = gen(m, robot_pos, goal_pos, r)
            req["v"] = r.requested
            return out
        m.generate = patched
        stored = None
        if src is not None:
            d = pd.read_csv(src / "episodes.csv")
            d = d[d.stage == stage]
            cols = [c for c in ("start_goal_dist_m", "start_geo_cost") if c in d]
            stored = d.groupby("episode_seed")[cols].first() if cols else None
            assert stored is None or set(stored.index) == set(range(base, base + n)), name
        bad = checked_geo = 0
        for s in range(base, base + n):
            env.reset(seed=s)
            b = env.unwrapped
            sg = float(np.linalg.norm(b.goal_pos - b.robot_pos))
            if stored is not None and "start_goal_dist_m" in stored:
                bad += abs(stored.loc[s, "start_goal_dist_m"] - sg) > 6e-5
            if stored is not None and "start_geo_cost" in stored:
                g = float(GeodesicField(m.obstacles, b.goal_pos)(b.robot_pos))
                bad += abs(stored.loc[s, "start_geo_cost"] - g) > 1e-6
                checked_geo += 1
            per.append({"set": name, "episode_seed": s, "requested": req["v"], "placed": len(m.obstacles), "start_goal_m": round(sg, 4)})
        p = pd.DataFrame([r for r in per if r["set"] == name])
        rows.append({"set": name, "seed_base": base, "scenarios": n, "requested_range_config": f"{task['min_obstacles']}-{task['max_obstacles']}",
                     "requested_mean": p.requested.mean(), "requested_min": p.requested.min(), "requested_max": p.requested.max(),
                     "placed_mean": p.placed.mean(), "placed_min": p.placed.min(), "placed_max": p.placed.max(),
                     "placed_ge_15": int((p.placed >= 15).sum()), "all_requested_placed_pct": 100 * (p.placed == p.requested).mean(),
                     "stored_rows_checked": 0 if stored is None else n, "obstacle_dependent_check": checked_geo, "mismatches": int(bad)})
        print(rows[-1], flush=True)
    out = ROOT / "experiments/revision5_audits/obstacle_counts"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).round(3).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(per).to_csv(out / "per_scenario.csv", index=False)
    (out / "note.json").write_text(json.dumps({"generator": "safenav/env/obstacle_map.py", "max_attempts": 200, "min_clearance_m": 1.0}), encoding="utf-8")


if __name__ == "__main__":
    main()
