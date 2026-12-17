"""verify_lagrangian_r5.py — recomputes the PPO-Lagrangian numbers quoted in the manuscript and the supplement from the per-episode files
and training logs, with its own bootstrap (different seed), and checks that the quoted strings are in the sources. Exit code 1 on failure.
Point values must agree after rounding; bootstrap interval ends within 0.9 points.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1] / "experiments"
src = {n: re.sub(r"\s+", " ", (HERE / f"{n}.tex").read_text(encoding="utf-8")) for n in ("final_manuscript", "final_supplementary")}
MS, SU = "final_manuscript", "final_supplementary"
fails = checks = 0


def load(v, s):
    d = pd.read_csv(EXP / v / "results" / s / "episodes.csv")
    c = d["class"].fillna("") if "class" in d else d["stall_class"].fillna("")
    for k, x in {"success": d.outcome.eq("success"), "collision": d.outcome.eq("collision"), "margin": d.cost_steps.gt(0), "blocked": c.eq("filter-blocked"), "self": c.eq("self-stop"),
                 "dead": c.isin(["filter-blocked", "self-stop", "other stall"]), "moving": c.str.startswith("moving")}.items():
        d[k] = 100.0 * x
    return d


D = {(v, s): load(f"ppo_lagrangian{'_v2' if v == 2 else ''}", s) for v in (1, 2) for s in ("eval_S1", "eval_S2", "eval_S1_final")}


def mat(s, agent, filt, m, v=2):
    d = D[(v, s)]
    d = d[(d.agent == agent) & (d["filter"] == filt) & (d.stage == "expert")]
    return d.pivot(index="train_seed", columns="episode_seed", values=m).to_numpy()


def ci(x, y, n=6000, seed=4242):
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        c = rng.integers(x.shape[1], size=x.shape[1])
        out.append(x[rng.integers(5, size=5)][:, c].mean() - y[rng.integers(5, size=5)][:, c].mean())
    lo, hi = np.percentile(out, [2.5, 97.5])
    return [x.mean() - y.mean(), (lo, 0.9), (hi, 0.9)]


def ok(name, cond, info=""):
    global fails, checks
    checks += 1
    fails += not cond
    if not cond:
        print("FAIL", name, info)


def quoted(text, values, where=MS, digits=1):
    ok("phrase present", text in src[where], text)
    q = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text.replace("{,}", "").replace("--", " "))]
    ok("count", len(q) == len(values), (text, q, values))
    for a, v in zip(q, values):
        v, t = v if isinstance(v, tuple) else (v, 0.5 * 10 ** -digits + 1e-9)
        ok("value", abs(a - v) <= t, (text, a, round(v, 3)))


T, F_ = "eval_S1", "eval_S2"
m = lambda s, a, f, k, v=2: mat(s, a, f, k, v).mean()   # noqa: E731
quoted("from 30.8\\,\\% to 15.2\\,\\% of the episodes", [m(T, "U", "off", "margin"), m(T, "L", "off", "margin")])
quoted("$-15.6$ points [$-26.4$, $-4.8$]", ci(mat(T, "L", "off", "margin"), mat(T, "U", "off", "margin")))
quoted("from 94.6\\,\\% to 55.4\\,\\%", [m(T, "U", "off", "success"), m(T, "L", "off", "success")])
quoted("$-39.2$ points [$-49.2$, $-29.6$]", ci(mat(T, "L", "off", "success"), mat(T, "U", "off", "success")))
quoted("$+4.6$ points [$-0.2$, 11.2]", ci(mat(T, "L", "off", "collision"), mat(T, "U", "off", "collision")))
quoted("$-36.9$ points [$-45.0$, $-28.7$]", ci(mat(F_, "L", "off", "success"), mat(F_, "U", "off", "success")))
quoted("$+6.6$ points [2.4, 11.3]", ci(mat(F_, "L", "off", "collision"), mat(F_, "U", "off", "collision")))
quoted("$-8.7$ points [$-19.5$, 1.3]", ci(mat(F_, "L", "off", "margin"), mat(F_, "U", "off", "margin")))
ok("deadlock 52.4", round(m(T, "L", "on", "dead"), 1) == 52.4 and "Deadlock was 52.4\\,\\%" in src[MS])
quoted("17.4 points [10.8, 24.6]", ci(mat(T, "L", "on", "dead"), mat(T, "U", "on", "dead")))
quoted("14.6 points [7.6, 22.2]", ci(mat(T, "L", "on", "dead"), mat(T, "F", "on", "dead")))
quoted("self-stops (38.2\\,\\%)", [m(T, "L", "on", "self")])
quoted("without any filter (36.8\\,\\%)", [m(T, "L", "off", "self")])
quoted("from 46.2\\,\\% to 88.8\\,\\%", [m(T, "L", "on", "success"), m(T, "L", "recovery", "success")])
ok("C removed all deadlock", m(T, "L", "recovery", "dead") == 0)
q = D[(2, "eval_S1_final")]
q = q[(q.stage == "expert") & (q["filter"] == "off")]
quoted("only 33.4\\,\\% success, with 66.6\\,\\% self-stops", [q.success.mean(), q.self.mean()])
ok("last checkpoints", q.collision.sum() == 0 and round(q.margin.mean(), 1) == 0.2)
quoted("37\\,\\% and 30\\,\\% of their episodes on the test and the fresh set ended in a self-stop, against 24\\,\\% and 22\\,\\%", [m(T, "L", "off", "self"), m(F_, "L", "off", "self"), m(T, "F", "off", "self"), m(F_, "F", "off", "self")], digits=0)
a, b = (ci(mat(s, "L", "off", "self"), mat(s, "F", "off", "self")) for s in (T, F_))
ok("self-stop intervals exclude zero on the test set only", a[1][0] > 0 and b[1][0] < 0, (a, b))
quoted("entered the margin in 15\\,\\% of the test episodes and stopped on their own in 37\\,\\%", [m(T, "L", "off", "margin"), m(T, "L", "off", "self")], digits=0)
ok("no collision or violation with the filter", all(D[(2, s)][D[(2, s)]["filter"] != "off"][["collision", "margin"]].to_numpy().sum() == 0 for s in (T, F_, "eval_S1_final")))
for s, t in ((T, "$-4.4$ points [$-15.8$, 7.2]"), (F_, "$-1.5$ points [$-12.9$, 10.4]")):
    quoted(t, ci(mat(s, "L", "off", "success"), mat(s, "L", "off", "success", 1)), SU)
# training logs
R = EXP / "ppo_lagrangian_v2/runs"
lam = [pd.read_csv(R / f"seed_{s}/lagrangian.csv") for s in range(5)]
val = [pd.read_csv(R / f"seed_{s}/validation.csv") for s in range(5)]
last = [x.lagrange_multiplier.iloc[-1] for x in lam]
ok("lambda", all((x.lagrange_multiplier.diff().dropna() >= 0).all() for x in lam) and (round(min(last), 1), round(max(last), 1)) == (6.9, 8.3) and "between 6.9 and 8.3" in src[MS], last)
c = [x.ep_cost_mean[x.timestep > 750_000].mean() for x in lam]
ok("cost 0.7-1.1", (round(min(c), 1), round(max(c), 1)) == (0.7, 1.1) and "0.7--1.1 steps" in src[MS], c)
v = np.mean([x.success_rate for x in val], axis=0) * 100
quoted("from 68\\,\\% at 51k steps to 50\\,\\% at the end", [v[0], 51, v[-1]], digits=0)
sel = []
for x in val:
    k = list(zip(x.success_rate, -x.collision_rate, x.mean_return))
    sel.append(int(x.timestep[k.index(max(k))]))
ok("selected steps", sorted(sel) == [51200] * 4 + [151552] and "51k steps in four seeds, 152k in one" in src[MS], sel)
cap = [pd.read_csv(R / f"seed_{s}/progress.csv").query("entropy > 4.8378").timestep.min() for s in range(5)]
ok("noise cap", [round(x / 1000) for x in cap if x == x] == [784, 791, 924] and "784k, 791k and 924k" in src[SU], cap)
# tables
tab = src[MS].split("\\label{tab:lag}")[1].split("\\end{tabular}")[0]
rows = [r for r in tab.split("\\midrule")[1].replace("\\addlinespace", "").split("\\\\") if r.count("&") == 7]
for i, (f, ag) in enumerate((f, ag) for f in ("off", "on", "recovery") for ag in "LUF"):
    for k, e in zip(("success", "collision", "margin", "blocked", "self", "moving"), rows[i].split("&")[2:]):
        ok("table lag", abs((0 if "--" in e else float(e)) - m(T, ag, f, k)) <= 0.0501, (f, ag, k, e))
tab = src[SU].split("\\label{tab:lagout}")[1].split("\\end{tabular}")[0]
rows = [r for r in tab.split("\\midrule")[1].replace("\\addlinespace", "").split("\\\\") if r.count("&") == 7]
conf = [(s, f, ag, v) for s, f in ((T, "off"), (T, "on"), (T, "recovery"), (F_, "off"), (F_, "on")) for ag, v in (("L", 2), ("L", 1), ("U", 2), ("F", 2))]
ok("rows of table lagout", len(rows) == len(conf), len(rows))
for r, (s, f, ag, v_) in zip(rows, conf):
    for k, e in zip(("success", "collision", "margin", "blocked", "self", "moving"), r.split("&")[2:]):
        ok("table lagout", abs(float(e) - m(s, ag, f, k, v_)) <= 0.0501, (s, f, ag, v_, k, e))
print(f"{checks} checks, {fails} failed (PPO-Lagrangian)")
sys.exit(fails > 0)
