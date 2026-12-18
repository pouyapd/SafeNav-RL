"""
train.py — train one corrected PPO-Lagrangian agent (v2; no safety filter in training).

    python experiments/ppo_lagrangian_v2/train.py --seed 0 --run-dir experiments/ppo_lagrangian_v2/runs/seed_0
    python experiments/ppo_lagrangian_v2/train.py --seed 0 --run-dir ... --timesteps 100000   # pilot
    python experiments/ppo_lagrangian_v2/train.py --seed 0 --run-dir ... --resume              # continue

Everything not listed here comes from configs/default_config.yaml, exactly as for the committed PPO agents
(trained with `python -m safenav train --seed k [--no-safety-filter]`, 10^6 steps, curriculum, validation every
50k steps on 60 episodes, best checkpoint by validation success). A run record with the command, the git
commit, the software versions and the power state is written next to the logs.
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def power_online():
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance -ClassName BatteryStatus -Namespace root/wmi).PowerOnline"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return out or None
    except Exception:
        return None


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--timesteps", type=int, default=None, help="default: ppo.total_timesteps (10^6)")
    p.add_argument("--config", default=str(ROOT / "configs" / "default_config.yaml"))
    import yaml
    lag_cfg = yaml.safe_load((Path(__file__).resolve().parent / "config.yaml").read_text(encoding="utf-8"))
    p.add_argument("--cost-limit", type=float, default=float(lag_cfg["cost"]["cost_limit_per_episode"]),
                   help="cost budget d per episode (default from config.yaml: 0)")
    p.add_argument("--lambda-init", type=float, default=float(lag_cfg["lagrangian"]["lagrangian_multiplier_init"]))
    p.add_argument("--lambda-lr", type=float, default=float(lag_cfg["lagrangian"]["lambda_lr"]))
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--low-priority", action="store_true", help="run at below-normal OS priority")
    args = p.parse_args()

    import torch
    torch.set_num_threads(args.threads)
    if args.low_priority:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS") else 10)
    from safenav.config import load_config
    from ppo_lagrangian_centered import PPOLagrangianTrainer

    config = load_config(args.config)
    config["training"]["seed"] = args.seed
    if args.timesteps is not None:
        config["ppo"]["total_timesteps"] = args.timesteps
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "safenav", "configs"], capture_output=True,
                                text=True, cwd=ROOT).stdout.strip())
    record = {"command": " ".join(sys.argv), "git_commit": commit, "safenav_or_configs_modified": dirty,
              "python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform(),
              "power_online_at_start": power_online(), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
              "args": vars(args)}
    t0, c0 = time.time(), time.process_time()
    trainer = PPOLagrangianTrainer(config, run_dir=str(run_dir), verbose=not args.quiet, resume=args.resume,
                                   cost_limit=args.cost_limit, lagrangian_multiplier_init=args.lambda_init,
                                   lambda_lr=args.lambda_lr)
    summary = trainer.train()
    try:
        import psutil
        peak = psutil.Process().memory_info().peak_wset / 2**20 if hasattr(psutil.Process().memory_info(), "peak_wset") else None
    except Exception:
        peak = None
    record.update({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "wall_s_this_invocation": round(time.time() - t0, 1),
                   "cpu_s_this_invocation": round(time.process_time() - c0, 1), "peak_memory_mb": peak,
                   "power_online_at_end": power_online(), "summary": summary})
    rec_path = run_dir / "run_record.json"
    records = json.loads(rec_path.read_text()) if rec_path.is_file() else []
    records.append(record)
    rec_path.write_text(json.dumps(records, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
