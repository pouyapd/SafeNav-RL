"""
replay_test_set.py — replays the expert test set (100 scenarios) for L, U and F, filter off and on, to record where each
episode ends. Deterministic replay of stored checkpoints; every episode must equal experiments/ppo_lagrangian/results/eval_S1.

    python experiments/revision5_audits/replay_test_set.py --jobs 2            # version 1 of L (first use of this script)
    python experiments/revision5_audits/replay_test_set.py --jobs 4 --v2       # corrected L; U and F rows are reused
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")
import numpy as np       # noqa: E402
import pandas as pd      # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CKPT = {"U": "results/checkpoints/unfiltered/seed_{s}.pt", "F": "results/checkpoints/filtered/seed_{s}.pt",
        "L": "experiments/ppo_lagrangian/runs/seed_{s}/checkpoints/best.pt", "L2": "experiments/ppo_lagrangian_v2/runs/seed_{s}/checkpoints/best.pt"}


def part(job):
    agent, s, filt = job
    import torch
    torch.set_num_threads(1)
    from safenav.agents.policy import PPOPolicy
    from safenav.config import get_stage, load_config
    from safenav.factory import make_env
    cfg = load_config(ROOT / "configs/default_config.yaml")
    env = make_env(cfg, task=get_stage(cfg, "expert"), safety_filter=filt == "on")
    pol, rows = PPOPolicy.from_checkpoint(str(ROOT / CKPT[agent].format(s=s)), deterministic=True), []
    for ep in range(2_200_000, 2_200_100):
        obs, _ = env.reset(seed=ep)
        pol.reset(seed=ep)
        b, raw, done = env.unwrapped, [], False
        start = b.robot_pos.copy()
        while not done:
            a = np.asarray(pol.act(obs), dtype=float)
            raw.append(float(a[0]))
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        tr = np.asarray(b.trajectory)
        still = np.linalg.norm(tr - tr[-1], axis=1) >= 0.10                # last time the robot was 0.10 m away from its end position
        rows.append({"agent": agent, "configuration": filt, "train_seed": s, "episode_seed": ep, "steps": len(raw),
                     "outcome": "success" if info["goal_reached"] else "collision" if info["collision"] else "timeout",
                     "start_x": start[0], "start_y": start[1], "goal_x": b.goal_pos[0], "goal_y": b.goal_pos[1],
                     "end_x": tr[-1][0], "end_y": tr[-1][1], "end_heading": float(b.robot_theta), "tail_raw_speed": float(np.mean(raw[-100:])),
                     "stop_step": int(np.flatnonzero(still)[-1] + 1) if still.any() else 0,
                     "obstacles": ";".join(f"{o.x:.6f},{o.y:.6f},{o.radius:.6f}" for o in b.obstacle_map.obstacles)})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--v2", action="store_true")
    a_ = ap.parse_args()
    jobs = [(a, s, f) for a in (["L2"] if a_.v2 else "LUF") for s in range(5) for f in ("off", "on")]
    with ProcessPoolExecutor(a_.jobs) as pool:
        d = pd.DataFrame([r for p in pool.map(part, jobs) for r in p])
    d["agent"] = d.agent.str[0]
    ref = pd.read_csv(ROOT / f"experiments/ppo_lagrangian{'_v2' if a_.v2 else ''}/results/eval_S1/episodes.csv")
    ref = ref[ref.stage == "expert"].rename(columns={"filter": "configuration"})
    k = ["agent", "configuration", "train_seed", "episode_seed"]
    j = d.merge(ref[k + ["outcome", "steps", "class", "path_length_m"]], on=k, suffixes=("", "_ref"))
    same = (j.outcome == j.outcome_ref) & (j.steps == j.steps_ref)
    print(f"{same.sum()} of {len(d)} episodes identical to eval_S1")
    if not same.all() or len(j) != len(d):
        raise SystemExit("replay differs")
    old = ROOT / "experiments/revision5_audits/failures"
    out = old.with_name("failures_v2") if a_.v2 else old
    out.mkdir(exist_ok=True)
    j = j.drop(columns=["outcome_ref", "steps_ref"])
    if a_.v2:
        o = pd.read_csv(old / "test_set_end_states.csv")
        j = pd.concat([j, o[o.agent != "L"]])
    j.to_csv(out / "test_set_end_states.csv", index=False)
