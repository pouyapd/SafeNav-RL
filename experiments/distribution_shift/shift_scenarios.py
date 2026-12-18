"""
shift_scenarios.py — scenario conditions A / B / C of the distribution-shift experiment (PROTOCOL.md).

Nothing in safenav/ or configs/ is changed. Conditions are set on the environment object after construction:
  A  reference : the training obstacle generator of the expert stage (8-15 requested, radius 0.3-0.8 m, spacing 1.0 m)
  B  moderate  : same generator, 14-18 requested, spacing 0.8 m (training never has a gap below 1.0 m)
  C  severe    : a wall of overlapping discs (radius 0.3 m) across the whole workspace, perpendicular to the line from
                 start to goal at 40-60 % of its length, with one doorway, plus 3-6 free discs with 0.8 m spacing.
                 Training never has touching obstacles. The doorway follows a balanced 3 x 3 design over the accepted
                 scenarios: width 1.50 / 1.65 / 1.80 m (the filter needs 1.20 m), and distance of its centre from the
                 straight start-goal line in the lower / middle / upper third of the range the workspace allows.
All conditions use env.goal_sampling=rejection. Start, heading and goal are drawn before the obstacles from the same
seed, so scenario i has the SAME start, heading and goal in A, B and C; only the obstacles differ.
A seed is used only if the grid oracle finds a path that keeps the filter's margins (0.3 m / 0.1 m) in all three
conditions, and the start and goal lie in the safe set. No policy is involved in this screening.

    python experiments/distribution_shift/shift_scenarios.py --base 10900000 --n 5 --out experiments/distribution_shift/pilot/manifest.json
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CONDITIONS = ("A", "B", "C")
SPEC = {"A": dict(n=(8, 15), spacing=1.0), "B": dict(n=(14, 18), spacing=0.8), "C": dict(n=(3, 6), spacing=0.8)}
DISC_R, DISC_STEP, DOOR_WIDTHS, N_STRATA = 0.3, 0.5, (1.50, 1.65, 1.80), 3


def load():
    from safenav.config import load_config
    return load_config(ROOT / "configs" / "default_config.yaml", overrides={"env.goal_sampling": "rejection"})


def build_env(config, cond, safety_filter, max_steps=None):
    from safenav.config import get_stage
    from safenav.factory import make_env
    s = SPEC[cond]
    task = dict(get_stage(config, "expert"), min_obstacles=s["n"][0], max_obstacles=s["n"][1])
    if max_steps:
        task["max_steps"] = max_steps
    env = make_env(config, task=task, safety_filter=safety_filter)
    env.unwrapped.obstacle_map.min_clearance = s["spacing"]
    return env


def door_cell(index):
    """Balanced doorway design: (width level, offset third) of accepted scenario number `index`."""
    return index % len(DOOR_WIDTHS), (index // len(DOOR_WIDTHS)) % N_STRATA


def _wall_layout(start, goal, size, seed, cell):
    """Discs of the wall (with a doorway), the free discs and the doorway data, from a generator of their own."""
    from safenav.env.obstacle_map import Obstacle
    rng = np.random.default_rng([int(seed), 303])
    u = (goal - start) / np.linalg.norm(goal - start)
    t = np.array([-u[1], u[0]])
    mid = start + u * np.linalg.norm(goal - start) * rng.uniform(0.4, 0.6)
    s = np.arange(-2 * size, 2 * size, 0.01)
    pts = mid + s[:, None] * t
    inside = s[np.all((pts >= 0) & (pts <= size), axis=1)]
    lo, hi = inside.min(), inside.max()
    door = DOOR_WIDTHS[cell[0]]
    half = door / 2 + DISC_R                      # disc centres keep this distance from the doorway centre
    reach = {-1: -(lo + half + 0.5), 1: hi - half - 0.5}     # largest offset of the doorway centre on each side
    nearest = {k: max(0.0, -reach[-k]) for k in (-1, 1)}     # > 0 only if the straight line itself leaves no room for a doorway
    room = np.array([max(0.0, reach[k] - nearest[k]) for k in (-1, 1)])
    side = int(rng.choice([-1, 1], p=room / room.sum()))
    c = side * (nearest[side] + (reach[side] - nearest[side]) * rng.uniform(cell[1] / N_STRATA, (cell[1] + 1) / N_STRATA))
    left, right = np.arange(c - half, lo, -DISC_STEP), np.arange(c + half, hi, DISC_STEP)
    out = [Obstacle(float(p[0]), float(p[1]), DISC_R) for p in (mid + k * t for k in np.concatenate([left, right]))]
    n_wall, sp = len(out), SPEC["C"]["spacing"]
    for _ in range(int(rng.integers(SPEC["C"]["n"][0], SPEC["C"]["n"][1] + 1))):
        for _ in range(200):
            r = rng.uniform(0.3, 0.8)
            q = rng.uniform(r + sp, size - r - sp, 2)
            cand = Obstacle(float(q[0]), float(q[1]), float(r))
            if min(cand.distance_to_point(*start), cand.distance_to_point(*goal)) < sp + 0.5:
                continue
            if any(np.hypot(o.x - q[0], o.y - q[1]) < o.radius + r + sp for o in out):
                continue
            out.append(cand)
            break
    return out, {"n_wall": n_wall, "door_width_m": door, "door_offset_third": cell[1], "door_offset_m": round(abs(float(c)), 4),
                 "door_centre": [round(float(x), 4) for x in mid + c * t]}


def reset(env, cond, seed, cell=(0, 0)):
    """env.reset(seed) and, for C, the replacement layout (doorway design cell `cell`). Returns (obs, info)."""
    obs, info = env.reset(seed=int(seed))
    if cond == "C":
        b = env.unwrapped
        layout, env.unwrapped.door = _wall_layout(b.start_pos, b.goal_pos, b.workspace_size, seed, cell)
        b.obstacle_map.set_obstacles(layout)
        obs, info = b._get_obs(), b._get_info()
    return obs, info


def describe(env, config, full=False):
    """Geometry of the current scenario, its oracle result and a hash of the exact instance."""
    from safenav.evaluation.feasibility import check_feasibility, free_space_mask
    from safenav.safety.cbf_filter import CBFSafetyFilter
    b = env.unwrapped
    flt = CBFSafetyFilter.from_config(config)
    obs = [(o.x, o.y, o.radius) for o in b.obstacle_map.obstacles]
    kw = dict(margin=flt.safe_distance, wall_margin=flt.wall_margin)
    f = check_feasibility(b.robot_pos, b.goal_pos, obs, b.workspace_size, b.robot_radius, b.goal_radius, **kw)
    free, _ = free_space_mask(obs, b.workspace_size, b.robot_radius, **kw)
    P = np.array(obs)
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1]) - P[:, None, 2] - P[None, :, 2]
    np.fill_diagonal(D, np.inf)
    key = np.round(np.concatenate([b.robot_pos, [b.robot_theta], b.goal_pos, P.ravel()]), 9).tobytes()
    dist = float(np.linalg.norm(b.goal_pos - b.robot_pos))
    d = {"hash": hashlib.sha256(key).hexdigest()[:16], "n_obstacles": len(obs), "start_goal_m": round(dist, 4),
            "safe_start": bool(flt.min_barrier(b.robot_pos, b.obstacle_map.obstacles) >= 0), "feasible": f.reachable,
            "oracle_path_m": round(f.shortest_path, 4) if f.reachable else None,
            "safe_area_fraction": round(float(free.mean()), 4), "min_gap_m": round(float(D.min()), 4),
            "obstacles_with_gap_below_1p2m": round(float((D.min(axis=1) < 1.2).mean()), 4)}
    if full:                                                # the complete scenario definition
        d.update(start=[float(x) for x in b.robot_pos], heading=float(b.robot_theta), goal=[float(x) for x in b.goal_pos],
                 obstacles=[[float(x) for x in o] for o in obs])
    return d


def make_manifest(base, n, limit=200_000):
    config = load()
    envs = {c: build_env(config, c, False) for c in CONDITIONS}
    out, tried, infeasible = [], 0, {c: 0 for c in CONDITIONS}
    t0 = time.perf_counter()
    for seed in range(base, base + limit):
        if len(out) == n:
            break
        tried += 1
        d = {}
        for c in CONDITIONS:
            reset(envs[c], c, seed, door_cell(len(out)))
            d[c] = describe(envs[c], config, full=True)
            if c == "C":
                d[c].update(envs[c].unwrapped.door)
            infeasible[c] += not (d[c]["feasible"] and d[c]["safe_start"])
        if all(d[c]["feasible"] and d[c]["safe_start"] for c in CONDITIONS):
            out.append({"index": len(out), "seed": seed, "door_cell": list(door_cell(len(out))), **d})
    return {"base": base, "n": len(out), "tried": tried, "rejected_per_condition": infeasible,
            "wall_s": round(time.perf_counter() - t0, 2), "spec": SPEC, "scenarios": out}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists; not overwritten")
    m = make_manifest(a.base, a.n)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(m), encoding="utf-8")
    print(json.dumps({k: v for k, v in m.items() if k != "scenarios"}))
    for c in CONDITIONS:
        g = [s[c] for s in m["scenarios"]]
        print(c, {k: round(float(np.mean([x[k] for x in g])), 3) for k in
                  ("n_obstacles", "start_goal_m", "oracle_path_m", "safe_area_fraction", "min_gap_m", "obstacles_with_gap_below_1p2m")})
