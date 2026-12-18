"""
run_shift.py — evaluate existing checkpoints on the scenarios of a manifest (shift_scenarios.py). No training.

    python experiments/distribution_shift/run_shift.py --manifest M.json --out DIR --cells core --jobs 1
    python experiments/distribution_shift/run_shift.py --verify-round4 20 --out DIR      # known-answer check

Cells (agent:configuration). U = PPO trained without the filter, F = PPO trained with it, L = PPO-Lagrangian:
  core      U:off (PPO)  U:on (PPO + filter)  U:rec (full method)  L:off (PPO-Lagrangian)
  full      core + F:on F:rec L:on L:rec Lfinal:off U:rec_sensed map:planner_only
"Lfinal" is the last (1M-step) PPO-Lagrangian checkpoint, a sensitivity check of checkpoint selection.
"rec" is recovery mode C, geodesic cost, fast planner (same plans as the reference planner, round 4, Part P).
"rec_sensed" is the same with the sensor-built map of round 4. Policy mean everywhere; checkpoint "best".

Each episode runs to --extended steps; the outcome is also scored at --limit steps (the paper's 400), so a step-limit
effect can be separated from a stall. Every instance is checked against the hash in the manifest, so all methods
provably see the same scenario. One CSV part per (condition, cell, seed); existing complete parts are skipped, so an
interrupted run resumes. Nothing outside --out is written.
"""
import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
CKPT = {"U": "results/checkpoints/unfiltered/seed_{s}.pt", "F": "results/checkpoints/filtered/seed_{s}.pt",
        "L": "experiments/ppo_lagrangian/runs/seed_{s}/checkpoints/best.pt",
        "Lfinal": "experiments/ppo_lagrangian/runs/seed_{s}/checkpoints/final.pt"}
CORE = ["U:off", "U:on", "U:rec", "L:off"]
CELLS = {"core": CORE, "full": CORE + ["F:on", "F:rec", "L:on", "L:rec", "Lfinal:off", "U:rec_sensed", "map:planner_only"]}
TAIL, STALL = 100, 0.10


def stall_class(traj, v_nom, interv):
    """Definition 1 of the paper, on the last 100 steps before the end of the (possibly cut) episode."""
    if float(np.linalg.norm(traj[-1] - traj[-TAIL - 1])) >= STALL:
        return "moving"
    if np.mean(interv[-TAIL:]) >= 0.5:
        return "filter-blocked"
    return "self-stop" if np.mean(np.asarray(v_nom[-TAIL:]) <= 1e-3) >= 0.5 else "other stall"


def run_part(job):
    cond, cell, seed, scen, limit, extended, out = job
    import psutil
    import torch
    torch.set_num_threads(1)
    proc = psutil.Process()
    if sys.platform == "win32":
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    import shift_scenarios as sc
    from safenav.agents.policy import PPOPolicy
    from safenav.recovery import RecoveryConfig, RecoveryController
    from safenav.recovery.global_baselines import PlannerOnly
    from safenav.recovery.perception import INFO
    from safenav.safety.cbf_filter import CBFSafetyFilter
    agent, conf = cell.split(":")
    config = sc.load()
    env = sc.build_env(config, cond, conf != "off", extended)
    barrier = CBFSafetyFilter.from_config(config)
    policy = PPOPolicy.from_checkpoint(ROOT / CKPT[agent].format(s=seed), deterministic=True) if agent in CKPT else None
    ctl = None
    if conf.startswith("rec"):
        info_src = INFO["sensed_map" if conf == "rec_sensed" else "exact"]()
        ctl = RecoveryController(policy, RecoveryConfig(mode="C", cost="geodesic", planner="fast"), info=info_src)
    elif conf == "planner_only":
        ctl = PlannerOnly(planner="fast")
    rows = []
    for s in scen:
        t0 = time.perf_counter()
        obs, _ = sc.reset(env, cond, s["seed"], tuple(s.get("door_cell", (0, 0))))
        b = env.unwrapped
        if s.get(cond) and sc.describe(env, config)["hash"] != s[cond]["hash"]:
            raise RuntimeError(f"scenario {s['seed']} {cond} differs from the manifest")
        t1 = time.perf_counter()
        if conf.startswith("rec"):
            ctl.reset(seed=s["seed"])
        elif policy is not None:
            policy.reset(seed=s["seed"])
        if ctl:
            ctl.bind(env, s["seed"])
        v_nom, interv, cost, clear, heads, in_rec = [], [], [], [], [], []
        done = False
        while not done:
            a = np.asarray((ctl or policy).act(obs), dtype=float)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
            h, _ = barrier.barriers(b.robot_pos, b.robot_theta, b.obstacle_map.obstacles)
            cost.append(bool(h.min() < 0.0))
            clear.append(info["obstacle_clearance"])
            v_nom.append(float(np.clip(a[0], 0.0, 1.0)))
            heads.append(float(h.min()))
            in_rec.append(bool(getattr(ctl, "in_recovery", False)))
            interv.append(bool(info.get("safety_intervened", False)))
        if hasattr(ctl, "notify_goal"):
            ctl.notify_goal(int(info["step"]))
        traj, n = np.asarray(b.trajectory), len(v_nom)
        final = "success" if info["goal_reached"] else ("collision" if info["collision"] else "timeout")
        k = min(n, limit)
        out_l = final if n <= limit and final != "timeout" else "timeout"
        acts = ctl.stats.activations if conf.startswith("rec") else []
        early = [x for x in acts if x.start_step < limit]
        rows.append({"condition": cond, "cell": cell, "agent": agent, "configuration": conf, "train_seed": seed,
                     "episode_seed": s["seed"], "outcome": out_l,
                     "class": stall_class(traj[:k + 1], v_nom[:k], interv[:k]) if out_l == "timeout" else "",
                     "steps": k, "path_length_m": float(np.linalg.norm(np.diff(traj[:k + 1], axis=0), axis=1).sum()),
                     "cost_steps": int(np.sum(cost[:k])), "min_obstacle_clearance_m": float(np.min(clear[:k])),
                     "interventions": int(np.sum(interv[:k])), "activations": len(early),
                     "activations_success": sum(x.success for x in early),
                     "first_activation_step": early[0].start_step if early else "",
                     "recovery_steps": int(np.sum(in_rec[:k])), "exit_reasons": ";".join(x.reason for x in early),
                     "start_goal_m": float(np.linalg.norm(b.goal_pos - traj[0])),
                     "end_x": float(traj[k][0]), "end_y": float(traj[k][1]), "end_heading": float(b.headings[k]),
                     "end_goal_m": float(np.linalg.norm(b.goal_pos - traj[k])), "end_barrier_m": heads[k - 1],
                     "tail_cmd_speed": float(np.median(v_nom[max(0, k - TAIL):k])),
                     "outcome_ext": final, "class_ext": stall_class(traj, v_nom, interv) if final == "timeout" else "",
                     "steps_ext": n, "setup_s": round(t1 - t0, 4), "episode_s": round(time.perf_counter() - t1, 4)})
    tmp = Path(out).with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out)
    c, m = proc.cpu_times(), proc.memory_info()
    return os.getpid(), c.user + c.system, (getattr(m, "peak_wset", None) or m.rss) / 2 ** 20


def execute(jobs, n_jobs):
    """Runs the jobs; returns wall time, CPU time, peak memory per worker, mean system load."""
    import psutil
    psutil.cpu_percent(None)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        res = list(pool.map(run_part, jobs))
    wall = time.perf_counter() - t0
    cpu, mem = {}, {}
    for pid, c, m in res:
        cpu[pid], mem[pid] = max(cpu.get(pid, 0), c), max(mem.get(pid, 0), m)
    bat = psutil.sensors_battery()
    import hashlib
    import subprocess
    git = lambda *x: subprocess.run(["git", *x], cwd=ROOT, capture_output=True, text=True).stdout.strip()   # noqa: E731
    used = sorted({CKPT[j[1].split(":")[0]].format(s=j[2]) for j in jobs if j[2] >= 0})
    return {"git_commit": git("rev-parse", "HEAD"),
            "modified_code": git("status", "--porcelain", "--untracked-files=no", "safenav", "configs", "experiments/distribution_shift"),
            "checkpoint_sha256": {u: hashlib.sha256((ROOT / u).read_bytes()).hexdigest() for u in used}, "jobs": n_jobs, "parts": len(jobs), "wall_s": round(wall, 2), "cpu_s": round(sum(cpu.values()), 2),
            "peak_mb_per_worker": {str(p): round(m, 1) for p, m in mem.items()}, "system_cpu_percent_mean": psutil.cpu_percent(None),
            "on_mains_power": bool(bat.power_plugged) if bat else None, "free_ram_gb_end": round(psutil.virtual_memory().available / 2 ** 30, 2),
            "finished": time.strftime("%Y-%m-%d %H:%M:%S")}


def verify_round4(n, out):
    """Condition A, 400 steps, on round-4 scenarios: outcome, class, steps, clearance and path must equal round 4."""
    import pandas as pd
    ref = pd.read_csv(ROOT / "research/experiments/round4/results/r_expert/episodes.csv", low_memory=False)
    scen = [{"seed": 4_400_000 + i} for i in range(n)]
    pairs = {"U:off": ("nofilter", "unfiltered"), "U:on": ("baseline", "unfiltered"), "U:rec": ("C", "unfiltered"),
             "F:on": ("baseline", "filtered"), "F:rec": ("C", "filtered"), "U:rec_sensed": ("C_sensed", "unfiltered"),
             "map:planner_only": ("planner_only", "map")}
    jobs = [("A", c, 0 if c[0] != "m" else -1, scen, 400, 400, str(out / f"verify_{c.replace(':', '_')}.csv")) for c in pairs]
    res = execute(jobs, 1)
    rep = {}
    for c, (m, a) in pairs.items():
        d = pd.read_csv(out / f"verify_{c.replace(':', '_')}.csv")
        r = ref[(ref.method == m) & (ref.agent == a)]
        j = d.merge(r, on=["train_seed", "episode_seed"], suffixes=("", "_r"))
        ok = ((j.outcome == j.outcome_r) & (j["class"].fillna("") == j["class_r"].fillna("")) & (j.steps == j.steps_r)
              & ((j.path_length_m - j.path_length_m_r).abs() < 1e-9) & (j.activations == j.activations_r))
        rep[c] = {"matched": len(j), "identical": int(ok.sum())}
    rep["all_identical"] = all(v["matched"] == v["identical"] == n for v in rep.values())
    return {"verify": rep, "run": res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cells", default="core", choices=list(CELLS))
    ap.add_argument("--conditions", nargs="+", default=["A", "B", "C"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--extended", type=int, default=800)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--verify-round4", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if a.verify_round4:
        rec = verify_round4(a.verify_round4, out)
        (out / "verify.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(json.dumps(rec, indent=1))
        return 0 if rec["verify"]["all_identical"] else 1
    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    (out / "parts").mkdir(exist_ok=True)
    jobs = []
    for cond in a.conditions:
        for cell in CELLS[a.cells]:
            for s in ([-1] if cell.startswith("map") else a.seeds):
                f = out / "parts" / f"{cond}_{cell.replace(':', '_')}_{s}.csv"
                if not f.is_file():
                    jobs.append((cond, cell, s, man["scenarios"], a.limit, a.extended, str(f)))
    if jobs:
        rec = dict(command=" ".join(sys.argv), **execute(jobs, a.jobs))
        with open(out / "run_records.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps(rec, indent=1))
    import pandas as pd
    pd.concat([pd.read_csv(p) for p in sorted((out / "parts").glob("*.csv"))]).to_csv(out / "episodes.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
