"""
precision_estimate.py — expected 95 % interval half-widths for the distribution-shift study, from existing results only.

Inputs (read only): experiments/ppo_lagrangian/results/eval_S2 (500 expert scenarios, 5 seeds) and
research/experiments/round4/results/{r_expert,r_dense} (200 scenarios each, the same agents).
For each contrast it repeatedly draws n scenarios (without replacement) and computes the standard error of the
hierarchical bootstrap (scenarios paired, training seeds resampled) analytically from the two-way table:
  Var = s_seed^2/S + s_scen^2/n + s_res^2/(S n)   (components from a seeds x scenarios ANOVA of the paired differences)
Two contrasts across conditions are included: the change of one method between conditions with different scenarios.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
NS = (20, 50, 100, 200, 300, 500)
DEAD = ("filter-blocked", "self-stop", "other stall")


def comp(x):
    """x: seeds x scenarios. Variance components (seed, scenario, residual), truncated at 0."""
    s, n = x.shape
    g, r, c = x.mean(), x.mean(1), x.mean(0)
    ms_s = n * ((r - g) ** 2).sum() / (s - 1)
    ms_c = s * ((c - g) ** 2).sum() / (n - 1)
    ms_e = ((x - r[:, None] - c[None] + g) ** 2).sum() / ((s - 1) * (n - 1))
    return max((ms_s - ms_e) / n, 0), max((ms_c - ms_e) / s, 0), ms_e


def half(v, n, s=5):
    return 1.96 * 100 * np.sqrt(v[0] / s + v[1] / n + v[2] / (s * n))


def tab(d, sel, val):
    g = d.query(sel)
    return g.assign(v=val(g).astype(float)).pivot_table(index="train_seed", columns="episode_seed", values="v").to_numpy()


suc = lambda g: g.outcome == "success"
col = lambda g: g.outcome == "collision"
cost = lambda g: g.cost_steps > 0
dead = lambda g: g["class"].isin(DEAD)
s2 = pd.read_csv(ROOT / "experiments/ppo_lagrangian/results/eval_S2/episodes.csv").rename(columns={"filter": "flt"})
re = pd.read_csv(ROOT / "research/experiments/round4/results/r_expert/episodes.csv", low_memory=False)
rd = pd.read_csv(ROOT / "research/experiments/round4/results/r_dense/episodes.csv", low_memory=False)
rows = []


def add(name, *vs):
    """vs: variance component tuples; several = independent parts that add up."""
    f = np.sqrt(sum(half(v, 10 ** 12) ** 2 for v in vs))
    rows.append([name] + [np.sqrt(sum(half(v, n) ** 2 for v in vs)) for n in NS] + [f])


U = lambda f, m: tab(s2, f"agent=='U' and flt=='{f}'", m)
L = lambda f, m: tab(s2, f"agent=='L' and flt=='{f}'", m)


def unpaired_seeds(a, b):
    """Different agents on the same scenarios: seed and residual variances add; scenarios are paired."""
    va, vb, sc = comp(a), comp(b), a.mean(0) - b.mean(0)
    noise = va[2] / a.shape[0] + vb[2] / b.shape[0]
    return (va[0] + vb[0], max(sc.var(ddof=1) - noise, 0), va[2] + vb[2])


add("success: U filter on - U filter off (same agents)", comp(U("on", suc) - U("off", suc)))
add("success: L off - U off", unpaired_seeds(L("off", suc), U("off", suc)))
add("collision: L off - U off", unpaired_seeds(L("off", col), U("off", col)))
add("margin violation: L off - U off", unpaired_seeds(L("off", cost), U("off", cost)))
for a in ("unfiltered", "filtered"):
    C, B = (tab(re, f"agent=='{a}' and method=='{m}'", suc) for m in ("C", "baseline"))
    add(f"success: recovery - filter, {a} (same agents)", comp(C - B))
    Cd, Bd = (tab(rd, f"agent=='{a}' and method=='{m}'", suc) for m in ("C", "baseline"))
    add(f"shift effect on success, recovery, {a} (unpaired scenarios)", comp(C), comp(Cd))
    add(f"difference of shift effects, recovery vs filter, {a}", comp(C - B), comp(Cd - Bd))
t = pd.DataFrame(rows, columns=["contrast"] + [f"n={n}" for n in NS] + ["n=inf"]).round(1)
print(t.to_string(index=False))
print("\nSingle rate, one agent type, 5 seeds (success):")
for nm, x in (("U off", U("off", suc)), ("U on", U("on", suc)), ("L off", L("off", suc))):
    print(nm, round(100 * x.mean(), 1), [round(half(comp(x), n), 1) for n in NS], "inf", round(half(comp(x), 1e12), 1))
print("\nRule of three, 0 events, upper 95 % bound per scenario count (scenarios, worst case all seeds agree):", {n: round(300 / n, 2) for n in NS})
