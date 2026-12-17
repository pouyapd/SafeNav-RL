"""
run_all.py — executes PROTOCOL_AMENDMENT.md (v2) end to end; safe to start again at any time (it resumes).

    python experiments/ppo_lagrangian_v2/run_all.py

1. Training: the five seeds run in parallel (one process each, single-threaded, below-normal priority), ONLY while
   the laptop is on mains power. Power is checked every 60 s; if mains power is lost, the training processes are
   stopped and resumed later from their last resume checkpoint (bit-identical; see test_exact_resume). A finished
   run (train_summary.json) is never retrained. A run that exits with an error is retried at most twice from its
   resume checkpoint, and every attempt is logged (protocol section 6.3).
2. Validity checks (check_validity.py) after the evaluations below; a failure stops before the analysis.
3. Evaluations (evaluate.py): S1 off/on/recovery, S2 off/on and S1 off/on (final) for the new L only;
   join_reference.py adds the stored, unchanged U and F episodes.
4. Analysis (analyze.py).
Logs: logs/orchestrator.csv (events) and logs/power.csv (power state every check).
"""

import csv
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOGS = HERE / "logs"
PY = sys.executable
SEEDS = [0, 1, 2, 3, 4]


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(path, row):
    new = not path.is_file()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def event(what, **kw):
    log(LOGS / "orchestrator.csv", {"time": now(), "event": what, "detail": "; ".join(f"{k}={v}" for k, v in kw.items())})
    print(now(), what, kw, flush=True)


def on_mains():
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance -ClassName BatteryStatus -Namespace root/wmi).PowerOnline"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return out.splitlines()[0].strip() == "True" if out else False
    except Exception:
        return False


def finished(seed):
    return (HERE / "runs" / f"seed_{seed}" / "train_summary.json").is_file()


def start(seed):
    run_dir = HERE / "runs" / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = [PY, str(HERE / "train.py"), "--seed", str(seed), "--run-dir", str(run_dir), "--low-priority", "--quiet"]
    if (run_dir / "checkpoints" / "resume.pt").is_file():
        cmd.append("--resume")
    fh = open(run_dir / "stdout.log", "a", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT)
    event("train_start", seed=seed, pid=proc.pid, resume="--resume" in cmd)
    return proc, fh


def train_all():
    procs, failures = {}, {s: 0 for s in SEEDS}
    while not all(finished(s) for s in SEEDS):
        mains = on_mains()
        log(LOGS / "power.csv", {"time": now(), "power_online": mains, "running": len(procs)})
        if not mains and procs:
            for s, (p, fh) in list(procs.items()):
                p.terminate()
                p.wait(timeout=60)
                fh.close()
                event("train_stopped_power_lost", seed=s)
            procs.clear()
        for s, (p, fh) in list(procs.items()):
            code = p.poll()
            if code is not None:
                fh.close()
                del procs[s]
                if finished(s):
                    event("train_finished", seed=s, code=code)
                else:
                    failures[s] += 1
                    event("train_failed", seed=s, code=code, attempt=failures[s])
                    if failures[s] > 2:
                        event("stop_technical_failure", seed=s)
                        return False
        if mains:
            for s in SEEDS:
                if s not in procs and not finished(s):
                    procs[s] = start(s)
        time.sleep(60)
    event("training_complete")
    return True


def run(cmd, name):
    event("start", step=name)
    t0 = time.time()
    code = subprocess.run([PY] + cmd, cwd=ROOT).returncode
    event("end", step=name, code=code, wall_s=round(time.time() - t0, 1))
    return code


def main() -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    event("run_all_start")
    if not train_all():
        return 1
    ev = str(HERE / "evaluate.py")
    lag = "L=experiments/ppo_lagrangian_v2/runs"
    jobs = ["--jobs", "6"]
    steps = [
        ([ev, "--agent", lag, "--filter", "off", "on", "recovery", "--episodes", "100",
          "--out", str(HERE / "results" / "L_only" / "eval_S1")] + jobs, "eval_S1"),
        ([ev, "--agent", lag, "--filter", "off", "on", "--stages", "expert",
          "--episodes", "500", "--seed-base", "9000000", "--out", str(HERE / "results" / "L_only" / "eval_S2")] + jobs, "eval_S2"),
        ([ev, "--agent", lag, "--which", "final", "--filter", "off", "on", "--episodes", "100",
          "--out", str(HERE / "results" / "L_only" / "eval_S1_final")] + jobs, "eval_S1_final"),
    ]
    for cmd, name in steps:
        if (HERE / "results" / "L_only" / name / "episodes.csv").is_file():
            event("skip_done", step=name)
            continue
        if run(cmd, name) != 0:
            return 1
    if run([str(HERE / "join_reference.py")], "join_reference") != 0:
        return 1
    if run([str(HERE / "check_validity.py")], "validity_checks") != 0:
        event("stop_validity_check_failed")
        return 1
    return run([str(HERE / "analyze.py")], "analysis")


if __name__ == "__main__":
    sys.exit(main())
