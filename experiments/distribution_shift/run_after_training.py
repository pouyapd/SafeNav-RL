"""
run_after_training.py — waits for the version-2 pipeline (training, test-set evaluations, validity checks, analysis), then
runs the rest without a gap: version comparison, the four L cells of the shift experiment, analysis, effect sizes, failure
analysis, figures. Every step that fails stops the chain. Safe to start again: finished shift parts are not repeated.

    python experiments/distribution_shift/run_after_training.py --wait-pid PID
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT, V2 = HERE.parents[1], HERE.parent / "ppo_lagrangian_v2"
sys.path.insert(0, str(V2))
from run_all import on_mains   # noqa: E402


def alive(pid):
    return f'"{pid}"' in subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout


def step(name, *cmd):
    while not on_mains():
        time.sleep(60)
    t = time.time()
    code = subprocess.run([sys.executable, *map(str, cmd)], cwd=ROOT).returncode
    print(time.strftime("%Y-%m-%d %H:%M:%S"), name, "code", code, f"{time.time() - t:.0f} s", flush=True)
    if code:
        sys.exit(code)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-pid", type=int, required=True)
    pid, out = ap.parse_args().wait_pid, HERE / "full_v2"
    while alive(pid):
        time.sleep(20)
    if not (V2 / "results/analysis/primary.json").is_file():
        sys.exit("version-2 analysis missing: nothing started")
    step("compare_versions", V2 / "compare_versions.py")
    step("shift_L_cells", HERE / "run_shift_v2.py", "--jobs", "6")
    step("shift_analysis", HERE / "analyze_shift.py", "--results", out)
    step("shift_effect_sizes", HERE / "effect_sizes_shift.py", out)
    step("shift_failures", HERE / "failures_shift.py", out)
    step("shift_figures", HERE / "make_figures_shift.py", "--results", out)
    print("ALL DONE", flush=True)
