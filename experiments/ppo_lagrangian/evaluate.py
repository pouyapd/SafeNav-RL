"""
evaluate.py — evaluate trained agents on the paper's test scenarios with one code path for every method.

    python experiments/ppo_lagrangian/evaluate.py --agent ppo_lag=experiments/ppo_lagrangian/runs \
        --agent ppo_unfiltered=results/checkpoints/unfiltered --agent ppo_filtered=results/checkpoints/filtered \
        --seeds 0 1 2 3 4 --filter off on --episodes 100 --out experiments/ppo_lagrangian/results/eval

An agent root is either a run root with seed_<k>/checkpoints/<which>.pt (PPO-Lagrangian) or a directory with
seed_<k>.pt files (the committed PPO agents). Scenarios: the paper's test seeds (evaluation.test_seed, stage
offsets 10^5), the same scenarios as results/benchmark/. Policy mean unless --actions sampled.

Per episode it records outcome, steps, path length, return, safety cost (steps whose next position is outside the
margin set S, the PPO-Lagrangian cost), minimum obstacle clearance, filter interventions and, for timeouts, the
stall class of Definition 1 (research/scripts/stall_taxonomy.py rules: last 100 steps, 0.10 m, 50 %).
Writes episodes.csv and summary.json; nothing else is touched.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

STAGES = ("beginner", "intermediate", "expert")
TAIL, STALL_DISP = 100, 0.10


def checkpoint_path(root: Path, seed: int, which: str) -> Path:
    for p in (root / f"seed_{seed}" / "checkpoints" / f"{which}.pt", root / f"seed_{seed}.pt",
              root / "checkpoints" / f"{which}.pt"):          # last: root is a single run directory
        if p.is_file():
            return p
    raise FileNotFoundError(f"no checkpoint for seed {seed} under {root}")


def run_agent(name, ckpt, seed, filt, actions, stages, n, config, seed_base=None):
    """filt: 'off' (standalone), 'on' (CBF filter at test time), 'recovery' (filter + recovery layer C,
    run exactly as research/experiments/round3/run_recovery.py: mode C, geodesic cost, reference planner)."""
    import torch
    torch.set_num_threads(1)
    from safenav.agents.policy import PPOPolicy
    from safenav.config import get_stage
    from safenav.evaluation.runner import episode_seeds
    from safenav.factory import make_env
    from safenav.recovery import RecoveryConfig, RecoveryController
    from safenav.safety.cbf_filter import CBFSafetyFilter

    policy = PPOPolicy.from_checkpoint(ckpt, deterministic=(actions == "mean"))
    ctl = RecoveryController(policy, RecoveryConfig(mode="C", cost="geodesic")) if filt == "recovery" else None
    barrier = CBFSafetyFilter.from_config(config)
    d = barrier.safe_distance
    rows = []
    for stage in stages:
        idx = STAGES.index(stage)
        env = make_env(config, task=get_stage(config, stage), safety_filter=(filt != "off"))
        seeds = (range(seed_base, seed_base + n) if seed_base is not None
                 else episode_seeds(config["evaluation"]["test_seed"], idx, n))
        for ep_seed in seeds:
            obs, _ = env.reset(seed=ep_seed)
            if ctl:
                ctl.reset(seed=ep_seed)
                ctl.bind(env)
            else:
                policy.reset(seed=ep_seed)
            base = env.unwrapped
            v_nom, interv, ret, cost, min_clear = [], [], 0.0, 0.0, np.inf
            done = False
            while not done:
                action = np.asarray((ctl or policy).act(obs), dtype=float)
                obs, r, term, trunc, info = env.step(action)
                done = term or trunc
                ret += float(r)
                h, _ = barrier.barriers(base.robot_pos, base.robot_theta, base.obstacle_map.obstacles)
                cost += float(h.min() < 0.0)
                n_obs = len(base.obstacle_map.obstacles)
                if n_obs:
                    min_clear = min(min_clear, float(h[:n_obs].min()) + d)
                v_nom.append(float(np.clip(action[0], 0.0, 1.0)))
                interv.append(bool(info.get("safety_intervened", False)))
            if ctl:
                ctl.notify_goal(int(info["step"]))
            outcome ="success" if info["goal_reached"] else ("collision" if info["collision"] else "timeout")
            traj = np.asarray(base.trajectory)
            cls = ""
            if outcome == "timeout":
                disp = float(np.linalg.norm(traj[-1] - traj[-TAIL - 1]))
                if disp >= STALL_DISP:
                    cls = "moving"
                elif np.mean(interv[-TAIL:]) >= 0.5:
                    cls = "filter-blocked"
                elif np.mean(np.asarray(v_nom[-TAIL:]) <= 1e-3) >= 0.5:
                    cls = "self-stop"
                else:
                    cls = "other stall"
            rows.append({"agent": name, "train_seed": seed, "checkpoint": str(ckpt), "filter": filt,
                         "actions": actions, "stage": stage, "episode_seed": ep_seed, "outcome": outcome,
                         "class": cls, "steps": len(v_nom), "path_length_m": float(np.sum(np.linalg.norm(np.diff(traj, axis=0), axis=1))),
                         "return": ret, "cost_steps": cost, "min_obstacle_clearance_m": min_clear,
                         "interventions": int(np.sum(interv)),
                         "out_of_bounds": bool(info.get("out_of_bounds", False)),
                         "recovery_activations": len(ctl.stats.activations) if ctl else 0,
                         "recovery_steps": ctl.stats.recovery_steps if ctl else 0})
        env.close()
    return rows


def summarise(df: pd.DataFrame) -> dict:
    out = {}
    for (agent, filt, actions, stage), g in df.groupby(["agent", "filter", "actions", "stage"]):
        per_seed = g.groupby("train_seed").apply(lambda x: (x.outcome == "success").mean(), include_groups=False)
        t = g[g.outcome == "timeout"]
        out[f"{agent}|filter={filt}|{actions}|{stage}"] = {
            "episodes": len(g), "seeds": int(g.train_seed.nunique()),
            "success_rate": float((g.outcome == "success").mean()),
            "success_seed_sd": float(per_seed.std(ddof=1)) if len(per_seed) > 1 else None,
            "collision_rate": float((g.outcome == "collision").mean()),
            "timeout_rate": float((g.outcome == "timeout").mean()),
            "mean_cost_steps": float(g.cost_steps.mean()), "episodes_with_cost": float((g.cost_steps > 0).mean()),
            "mean_steps": float(g.steps.mean()), "mean_path_length_m": float(g.path_length_m.mean()),
            "mean_return": float(g["return"].mean()), "intervention_rate": float(g.interventions.sum() / g.steps.sum()),
            "min_clearance_m": float(g.min_obstacle_clearance_m.min()),
            "timeout_classes": {c: int((t["class"] == c).sum()) for c in ("filter-blocked", "self-stop", "other stall", "moving")},
        }
    return out


def main() -> int:
    from concurrent.futures import ProcessPoolExecutor
    from safenav.config import load_config, parse_override

    p = argparse.ArgumentParser()
    p.add_argument("--agent", action="append", required=True, help="name=root")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--which", default="best", help="checkpoint name for run roots (best/final)")
    p.add_argument("--filter", nargs="+", default=["off", "on"], choices=["off", "on", "recovery"],
                   help="off: standalone; on: CBF filter; recovery: filter + recovery layer C")
    p.add_argument("--actions", default="mean", choices=["mean", "sampled"])
    p.add_argument("--stages", nargs="+", default=list(STAGES))
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed-base", type=int, default=None,
                   help="scenario seeds seed_base..seed_base+episodes-1 (default: the test seeds per stage)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config override")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    config = load_config(ROOT / "configs" / "default_config.yaml",
                         overrides=dict(parse_override(s) for s in args.set))
    tasks = []
    for spec in args.agent:
        name, root = spec.split("=", 1)
        for s in args.seeds:
            ck = checkpoint_path((ROOT / root) if not Path(root).is_absolute() else Path(root), s, args.which)
            for f in args.filter:
                for st in args.stages:          # one task per stage: finer parallelism
                    tasks.append((name, ck, s, f, args.actions, [st], args.episodes, config, args.seed_base))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = [r for part in pool.map(run_agent, *zip(*tasks)) for r in part]
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "episodes.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summarise(df), indent=1), encoding="utf-8")
    print(json.dumps(summarise(df), indent=1)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
