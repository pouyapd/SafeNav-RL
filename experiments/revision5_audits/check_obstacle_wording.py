"""check_obstacle_wording.py — every statement about dense obstacle counts (manuscript, figures, README) against the generator output."""
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R5 = ROOT / "paper_draft/revision_5"
s = pd.read_csv(ROOT / "experiments/revision5_audits/obstacle_counts/summary.csv").set_index("set")
d2, d4, e3, e4 = (s.loc[k] for k in ("E3-dense (round 2, exploratory)", "Robustness, dense (round 4)", "E3, expert (round 2)", "Robustness, expert (round 4)"))
rng = lambda r, sep: f"{int(r.placed_min)}{sep}{int(r.placed_max)}"   # noqa: E731
m = (R5 / "final_manuscript.tex").read_text(encoding="utf-8")
fail = 0


def check(name, ok):
    global fail
    fail += not ok
    print("PASS" if ok else "FAIL", name)


check("E3-dense, design section", f"only {rng(d2, '--')} (mean {d2.placed_mean:.1f}) were placed, against {rng(e3, '--')} (mean {e3.placed_mean:.1f}) in the expert set" in m)
check("E3-dense, results", f"dense variant ({rng(d2, '--')} obstacles placed, mean {d2.placed_mean:.1f})" in m)
check("round-4 dense, text", f"(15--25 obstacles requested, {rng(d4, '--')} placed, mean {d4.placed_mean:.1f} against {e4.placed_mean:.1f} in the expert set)" in m)
check("round-4 dense, table note", f"Dense: {rng(d4, '--')} obstacles placed (15--25 requested)" in m)
check("every '15--25' in the manuscript says 'requested'", all("requested" in m[max(0, x.start() - 60):x.end() + 40] for x in re.finditer("15--25", m)))
for f in ("effects_forest", "r4_robustness"):
    t = subprocess.run(["pdftotext", "-enc", "UTF-8", str(R5 / f"figures/{f}.pdf"), "-"], capture_output=True).stdout.decode("utf-8")
    check(f"figure {f}", rng(d4, "–") in t and "15–25" not in t)
if "--readme" in sys.argv:
    for f in ("README.md", "paper_draft/minimum_experiments.md"):
        t = (ROOT / f).read_text(encoding="utf-8")
        check(f"{f}: no unqualified 15–25", all("requested" in t[max(0, x.start() - 60):x.end() + 40] for x in re.finditer("15–25", t)))
    t = (ROOT / "README.md").read_text(encoding="utf-8")
    check("README numbers", rng(d2, "–") in t and rng(d4, "–") in t and f"{d2.placed_mean:.1f}" in t)
print(fail, "failed")
sys.exit(fail > 0)
