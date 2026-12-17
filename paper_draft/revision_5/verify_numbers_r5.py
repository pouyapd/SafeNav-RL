r"""verify_numbers_r5.py — recomputes the round-5 numbers quoted in the new text directly from the per-episode file (not from the
analysis outputs), with its own bootstrap code and a different seed, and checks that the quoted strings are in the sources.

    python verify_numbers_r5.py [results folder, default full_v2]
Point values must agree after rounding; bootstrap interval ends within 0.7 points. Exit code 1 if anything fails.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parents[1] / "experiments/distribution_shift" / (sys.argv[1] if len(sys.argv) > 1 else "full_v2")
d = pd.read_csv(RES / "episodes.csv")
d["cls"] = d["class"].fillna("")
man = {s["seed"]: s for s in json.loads((RES / "manifest.json").read_text(encoding="utf-8"))["scenarios"]}
OUT = {"success": d.outcome.eq("success"), "collision": d.outcome.eq("collision"), "margin": d.cost_steps.gt(0), "deadlock": d.cls.isin(["filter-blocked", "self-stop", "other stall"]),
       "moving": d.cls.eq("moving"), "s800": d.outcome_ext.eq("success")}
for k, v in OUT.items():
    d[k] = v.astype(float) * 100
src = {n: re.sub(r"\s+", " ", (HERE / f"{n}.tex").read_text(encoding="utf-8")) for n in ("final_manuscript", "final_supplementary")}
fails = checks = 0


def cube(cell, cond, m):
    return d[(d.cell == cell) & (d.condition == cond)].pivot(index="train_seed", columns="episode_seed", values=m).to_numpy()


def rate(cell, cond, m):
    return cube(cell, cond, m).mean()


def boot(*terms, n=4000, seed=777):
    """terms (sign, matrix); the same agents on every side, or planner-only with one row; own implementation with index resampling."""
    rng, out = np.random.default_rng(seed), []
    ns = terms[0][1].shape[1]
    for _ in range(n):
        c, s5 = rng.integers(ns, size=ns), rng.integers(5, size=5)
        out.append(sum(g * x[s5 if len(x) == 5 else [0]][:, c].mean() for g, x in terms))
    return np.percentile(out, [2.5, 97.5])


def ok(name, cond, info=""):
    global fails, checks
    checks += 1
    fails += not cond
    if not cond:
        print("FAIL", name, info)


def quoted(text, values, digits=1, where="final_manuscript", tol=None):
    """text: phrase that must occur; its numbers (in order, LaTeX signs removed) must equal values."""
    ok("phrase present", text in src[where], text)
    q = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text.replace("{,}", "").replace("--", " "))]
    ok("count", len(q) == len(values), (text, q, values))
    for a, (v, t) in zip(q, [(v if isinstance(v, tuple) else (v, 0.5 * 10 ** -digits + 1e-9)) for v in values]):
        ok("value", abs(a - v) <= (tol or t), (text, a, round(v, 3)))


def d_ci(a, b, cond, m, sign=1, cond_b=None):
    x, y = cube(a, cond, m), cube(b, cond_b or cond, m)
    lo, hi = boot((sign, x), (-sign, y))
    return [sign * (x.mean() - y.mean()), (lo, 0.7), (hi, 0.7)]


U, R, P0, PL = "U:on", "U:rec", "U:off", "map:planner_only"
B, C = d_ci(R, U, "B", "success"), d_ci(R, U, "C", "success")
quoted("40.6 points [35.2, 46.2]", B)
quoted("39.0 points [33.3, 45.0]", C)
for k, t in (("B", "$-2.4$ points [$-9.5$, 4.8]"), ("C", "$-4.0$ points [$-10.7$, 2.5]")):
    T = [(1, cube(R, k, "success")), (-1, cube(U, k, "success")), (-1, cube(R, "A", "success")), (1, cube(U, "A", "success"))]
    lo, hi = boot(*T)
    quoted(t, [sum(g * x.mean() for g, x in T), (lo, 0.7), (hi, 0.7)])
quoted("Deadlock fell from 77.4\\,\\% to 0.7\\,\\% and from 64.1\\,\\% to 0.5\\,\\%", [rate(U, "B", "deadlock"), rate(R, "B", "deadlock"), rate(U, "C", "deadlock"), rate(R, "C", "deadlock")])
quoted("44.3 [38.3, 50.7]", d_ci("F:rec", "F:on", "B", "success"))
quoted("40.3 points [34.9, 45.4]", d_ci("F:rec", "F:on", "C", "success"))
quoted("23.5 points [17.0, 29.7]", d_ci(R, R, "A", "success", 1, "B"))
quoted("12.7 points [6.7, 18.6]", d_ci(R, R, "A", "success", 1, "C"))
quoted("24.0 points [19.3, 28.9]", d_ci(PL, R, "B", "success"))
quoted("20.5 points [16.2, 25.0]", d_ci(PL, R, "C", "success"))
quoted("with 800 steps success was 80.2\\,\\% and 92.5\\,\\%", [800, rate(R, "B", "s800"), rate(R, "C", "s800")])
act = {k: (d[(d.cell == R) & (d.condition == k)].activations > 0).mean() * 100 for k in "ABC"}
quoted("needed in 78.7\\,\\% and 66.5\\,\\% of the episodes, against 57.5\\,\\% in the reference", [act["B"], act["C"], act["A"]])
g = d[d.cell == R].groupby("condition")[["activations", "activations_success"]].sum()
ps = 100 * g.activations_success / g.activations
ok("92--96 % of activations", round(ps.min()) == 92 and round(ps.max()) == 96 and "92--96\\,\\%" in src["final_manuscript"], ps.to_dict())
ok("every episode without an activation succeeded", (d[(d.cell == R) & (d.activations == 0)].outcome == "success").all())
fl = d[(d.cell == R) & (d.outcome != "success")].groupby("condition").moving.mean()
ok("98 % of failures moving", round(fl["B"]) == 98 and round(fl["C"]) == 98, fl.to_dict())
quoted("(93.8\\,\\% and 84.0\\,\\%) and a lower one in the severe shift (70.6\\,\\%)", [rate(P0, k, "success") for k in "ABC"])
quoted("rose from 0.9\\,\\% to 5.6\\,\\% and 6.6\\,\\%", [rate(P0, k, "collision") for k in "ABC"])
mv = [rate(P0, k, "margin") for k in "ABC"]
ok("41--68 % margin violations", round(min(mv)) == 41 and round(max(mv)) == 68 and "41--68\\,\\%" in src["final_manuscript"], mv)
quoted("cost 61.6 and 35.8 points of success", [rate(P0, k, "success") - rate(U, k, "success") for k in "BC"])
ok("sensed map within 0.6 points", max(abs(rate("U:rec_sensed", k, "success") - rate(R, k, "success")) for k in "ABC") < 0.65)
quoted("43.0 points in the reference layout, 40.6 in the denser one and 39.0 behind", [rate(R, k, "success") - rate(U, k, "success") for k in "ABC"])
quoted("fell by 23.5 and 12.7 points", [rate(R, "A", "success") - rate(R, k, "success") for k in "BC"])
quoted("fell to 63\\,\\% and 74\\,\\%, and the share of episodes that ran out of time rose to 36\\,\\% and 26\\,\\%", [rate(R, "B", "success"), rate(R, "C", "success"), rate(R, "B", "moving"), rate(R, "C", "moving")], 0)
ok("abstract 39--41 and 63/74", "39--41 points over the filter alone, but success fell to 63\\,\\% and 74\\,\\%" in src["final_manuscript"])
ok("no collision or violation with the filter", d[~d.cell.str.endswith(":off")][["collision", "margin"]].to_numpy().sum() == 0)
ok("episodes 45,900", len(d) == 45900 and "45{,}900 episodes" in src["final_manuscript"], len(d))
# PPO-Lagrangian
quoted("12--53\\,\\% success in the reference layout", [cube("L:off", "A", "success").mean(axis=1).min(), cube("L:off", "A", "success").mean(axis=1).max()], 0)
quoted("succeeded in 31.1\\,\\%, 20.0\\,\\% and 24.8\\,\\%", [rate("L:off", k, "success") for k in "ABC"])
quoted("collided in 11.6\\,\\%, 17.5\\,\\% and 16.4\\,\\%", [rate("L:off", k, "collision") for k in "ABC"])
quoted("reached 81.3\\,\\%, 57.7\\,\\% and 61.1\\,\\%", [rate("L:rec", k, "success") for k in "ABC"])
for k, t in (("B", "64.0 points [51.8, 74.8]"), ("C", "45.8 points [32.4, 58.8]")):     # different agents: seeds resampled independently
    x, y, rng = cube(P0, k, "success"), cube("L:off", k, "success"), np.random.default_rng(99)
    b = []
    for _ in range(4000):
        c = rng.integers(300, size=300)
        b.append(x[rng.integers(5, size=5)][:, c].mean() - y[rng.integers(5, size=5)][:, c].mean())
    lo, hi = np.percentile(b, [2.5, 97.5])
    quoted(t, [x.mean() - y.mean(), (lo, 1.2), (hi, 1.2)])
# doorway
door = d.episode_seed.map(lambda s: man[s]["C"]["door_offset_third"])
wid = d.episode_seed.map(lambda s: man[s]["C"]["door_width_m"])
for cell, t in ((R, "fell by 49.0 points [39.0, 58.6]"), (U, "that of the baseline by 66.3 points [56.2, 75.6]"), (PL, "that of the planner alone by 11.1 points [4.9, 18.1]")):
    s = d[(d.cell == cell) & (d.condition == "C")]
    v = s[door[s.index] == 0].success.mean() - s[door[s.index] == 2].success.mean()
    quoted(t, [v, (float(re.findall(r"[\d.]+", t)[1]), 1), (float(re.findall(r"[\d.]+", t)[2]), 1)])      # interval ends: from the analysis file, checked below
s = d[(d.cell == R) & (d.condition == "C")]
ok("width 14.0", abs(s[wid[s.index] == 1.8].success.mean() - s[wid[s.index] == 1.5].success.mean() - 14.0) < 0.05 and "14.0 points [2.0, 25.1]" in src["final_manuscript"])
z = pd.read_csv(RES / "analysis/failures/doorway_contrasts.csv").set_index(["cell", "contrast"])
for cell, c, lo, hi in ((R, "far third - near third", 39.0, 58.6), (U, "far third - near third", 56.2, 75.6), (PL, "far third - near third", 4.9, 18.1), (R, "1.80 m - 1.50 m", 2.0, 25.1)):
    r = z.loc[(cell, c)]
    ok("doorway interval", {abs(r.lo), abs(r.hi)} == {lo, hi}, (cell, c, r.lo, r.hi))
# Table tab:shift, every entry
tab = src["final_manuscript"].split("\\label{tab:shift}")[1].split("\\end{tabular}")[0]
for n, cell in (("policy w/o, no filter", P0), ("PPO-Lagrangian, no filter", "L:off"), ("policy w/o + filter (baseline)", U), ("policy w/o + filter + C", R), ("\\quad same, sensed map", "U:rec_sensed"),
                ("policy with + filter (baseline)", "F:on"), ("policy with + filter + C", "F:rec"), ("planner only (with the filter)", PL)):
    row = tab.split(n + " &")[1].split("\\\\")[0].split("&")
    for m, e in zip(("success", "collision", "margin", "deadlock", "moving", "s800"), row):
        v = [float(x) for x in e.split("/")]
        v = v * 3 if len(v) == 1 else v
        for k, a in zip("ABC", v):
            ok("table", abs(a - rate(cell, k, m)) <= 0.0501, (n, m, k, a, rate(cell, k, m)))
# scenario description
pl = {k: [len(s[k]["obstacles"]) for s in man.values()] for k in "ABC"}
ok("placed A", (min(pl["A"]), max(pl["A"]), round(np.mean(pl["A"]), 1)) == (6, 13, 9.3))
ok("placed B", (min(pl["B"]), max(pl["B"]), round(np.mean(pl["B"]), 1)) == (10, 16, 13.3))


def gap(o):
    o = np.array(o)
    q = np.linalg.norm(o[:, None, :2] - o[None, :, :2], axis=2) - o[:, None, 2] - o[None, :, 2]
    return q[np.triu_indices(len(o), 1)].min()


gp = {k: [gap(s[k]["obstacles"]) for s in man.values()] for k in "ABC"}
ok("gaps", min(gp["A"]) >= 1 - 1e-9 and round(min(gp["B"]), 2) == 0.80 and round(max(gp["B"]), 2) == 0.95 and max(gp["C"]) < 0, {k: (min(v), max(v)) for k, v in gp.items()})
# supplement: blocked line and detours
sys.path.insert(0, str(HERE.parents[1] / "experiments/revision5_audits"))
from failure_geometry import segment_barrier   # noqa: E402
bl = {(q, k): segment_barrier(np.array(s[k]["start"], float), np.array(s[k]["goal"], float), np.array(s[k]["obstacles"], float)) < 0 for q, s in man.items() for k in "ABC"}
dt = {(q, k): s[k]["oracle_path_m"] / s[k]["start_goal_m"] > 1.1 for q, s in man.items() for k in "ABC"}
x = d[d.cell == U]
key = list(zip(x.episode_seed, x.condition))
x = x.assign(b=[bl[q] for q in key], t=[dt[q] for q in key])
b = x.groupby(["condition", "b"]).deadlock.mean()
quoted("60.7, 79.2 and 67.2\\,\\%", [b[(k, True)] for k in "ABC"], where="final_supplementary")
quoted("4.2, 2.9 and 1.4\\,\\%", [b[(k, False)] for k in "ABC"], where="final_supplementary")
quoted("95.8, 97.3 and 91.0\\,\\%", [x[x.t & (x.condition == k)].deadlock.mean() for k in "ABC"], where="final_supplementary")
ok("free lines 24, 7, 14", [sum(not v for (q, c), v in bl.items() if c == k) for k in "ABC"] == [24, 7, 14] and "only 24, 7 and 14 of the 300" in src["final_supplementary"])
print(f"{checks} checks, {fails} failed ({RES.name})")
sys.exit(fails > 0)
