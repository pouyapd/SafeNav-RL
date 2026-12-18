"""
analyze_shift.py — the analysis of PROTOCOL.md section 5 (fixed before the full run).

    python experiments/distribution_shift/analyze_shift.py [--results experiments/distribution_shift/full]

Statistic: paired hierarchical bootstrap, 10,000 replicates, seed 12345. Scenario i has the same start, heading and goal
in A, B and C, so scenarios are resampled jointly over methods AND conditions. Training seeds are resampled too: jointly
when both sides use the same agents, independently when they use different agents. Planner-only has no training seeds.
p = 2 (1 + smaller tail count) / (replicates + 1), at most 1. Holm adjustment within each family.
Seed-level check: 95 % t-interval over the five per-seed differences (Welch when the agents differ).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
N_BOOT, BOOT_SEED = 10_000, 12345
DEADLOCK = ("filter-blocked", "self-stop", "other stall")
RATES = {"success": lambda d: d.outcome == "success", "collision": lambda d: d.outcome == "collision",
         "margin_violation": lambda d: d.cost_steps > 0, "deadlock": lambda d: d["class"].isin(DEADLOCK),
         "filter_blocked": lambda d: d["class"] == "filter-blocked", "self_stop": lambda d: d["class"] == "self-stop",
         "other_stall": lambda d: d["class"] == "other stall", "moving_timeout": lambda d: d["class"] == "moving",
         "success_800": lambda d: d.outcome_ext == "success", "deadlock_800": lambda d: d.class_ext.isin(DEADLOCK)}
NAMES = {"U:off": "PPO", "U:on": "PPO + filter", "U:rec": "SafeNav-RL", "L:off": "PPO-Lagrangian", "map:planner_only": "Planner only",
         "F:on": "PPO(F) + filter", "F:rec": "SafeNav-RL(F)", "L:on": "PPO-Lag. + filter", "L:rec": "PPO-Lag. + filter + recovery",
         "Lfinal:off": "PPO-Lag., final checkpoint", "U:rec_sensed": "SafeNav-RL, sensed map"}
P, PF, S, LG, PL = "U:off", "U:on", "U:rec", "L:off", "map:planner_only"


def contrast(terms, n=N_BOOT, seed=BOOT_SEED):
    """terms: [(sign, matrix seeds x scenarios (0/1), agent group)]. Same group = same resampled training seeds."""
    groups, m = {}, terms[0][1].shape[1]
    for sign, x, g in terms:
        assert x.shape[1] == m and not np.isnan(x).any()
        groups[g] = groups.get(g, 0) + sign * x
    rng = np.random.default_rng(seed)
    w_sc = rng.multinomial(m, np.full(m, 1 / m), size=n) / m
    reps, est, per_seed = np.zeros(n), 0.0, []
    for g, x in groups.items():
        k = x.shape[0]
        w = rng.multinomial(k, np.full(k, 1 / k), size=n) / k
        reps += ((w @ x) * w_sc).sum(axis=1)
        est += x.mean()
        per_seed.append(x.mean(axis=1))
    eps = 1e-12
    tail = min((reps <= eps).sum(), (reps >= -eps).sum())
    lo, hi = np.percentile(reps, [2.5, 97.5])
    out = {"difference": 100 * float(est), "ci95": [100 * float(lo), 100 * float(hi)], "p": float(min(1.0, 2 * (1 + tail) / (n + 1)))}
    learned = [q for q in per_seed if len(q) > 1]
    const = sum(float(q[0]) for q in per_seed if len(q) == 1)
    if len(learned) == 1:
        q = learned[0]
        se, df = q.std(ddof=1) / np.sqrt(len(q)), len(q) - 1
    elif len(learned) == 2:
        v = [q.var(ddof=1) / len(q) for q in learned]
        se = np.sqrt(sum(v))
        df = sum(v) ** 2 / sum(a ** 2 / (len(q) - 1) for a, q in zip(v, learned)) if sum(v) > 0 else 4
    else:
        return dict(out, seed_t_ci95=None)
    c, h = sum(q.mean() for q in learned) + const, stats.t.ppf(0.975, df) * se
    return dict(out, seed_t_ci95=[100 * float(c - h), 100 * float(c + h)], per_seed=[[round(100 * float(v), 3) for v in q] for q in learned])


def holm(p):
    p = np.asarray(p, float)
    o, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


class Data:
    def __init__(self, path):
        d = pd.read_csv(path)
        for c in ("class", "class_ext"):
            d[c] = d[c].fillna("")
        for k, f in RATES.items():
            d["r_" + k] = f(d).astype(float)
        self.d, self.by = d, {k: g for k, g in d.groupby(["cell", "condition"])}

    def m(self, cell, cond, metric, col=None):
        g = self.by[(cell, cond)]
        return g.pivot_table(index="train_seed", columns="episode_seed", values=col or "r_" + metric).sort_index(axis=1).to_numpy(float)

    def diff(self, a, b, cond, metric):
        return contrast([(1, self.m(a, cond, metric), a.split(":")[0]), (-1, self.m(b, cond, metric), b.split(":")[0])])

    def shift(self, cell, cond, metric):
        g = cell.split(":")[0]
        return contrast([(1, self.m(cell, cond, metric), g), (-1, self.m(cell, "A", metric), g)])

    def gain_change(self, a, b, cond, metric):
        ga, gb = a.split(":")[0], b.split(":")[0]
        return contrast([(1, self.m(a, cond, metric), ga), (-1, self.m(b, cond, metric), gb),
                         (-1, self.m(a, "A", metric), ga), (1, self.m(b, "A", metric), gb)])


def families(x):
    """Family 1 (primary) and family 2 (key secondary), exactly as listed in the protocol."""
    f1, f2 = {}, {}
    for k in "BC":
        f1[f"H1_{k}: success, SafeNav-RL - PPO+filter, {k}"] = x.diff(S, PF, k, "success")
        f1[f"H2_{k}: change of that gain, {k} vs A"] = x.gain_change(S, PF, k, "success")
    for k in "BC":
        for a, b, metrics in ((S, PF, ("deadlock",)), (PF, P, ("success", "collision", "margin_violation", "deadlock")),
                              (LG, P, ("success", "collision", "margin_violation", "deadlock")), (S, PL, ("success", "deadlock"))):
            for q in metrics:
                f2[f"{q}, {NAMES[a]} - {NAMES[b]}, {k}"] = x.diff(a, b, k, q)
        for c in (P, PF, S, LG, PL):
            for q in ("success", "deadlock") + (("collision", "margin_violation") if c in (P, LG) else ()):
                f2[f"{q}, {NAMES[c]}, {k} - A"] = x.shift(c, k, q)
    for f in (f1, f2):
        for v, a in zip(f.values(), holm([v["p"] for v in f.values()])):
            v["p_holm"] = float(a)
            s = v["seed_t_ci95"]
            seed_ok = s is None or s[0] > 0 or s[1] < 0
            v["claim"] = "resolved" if a < 0.05 and seed_ok else ("resolved by bootstrap only" if a < 0.05 else "not resolved")
    return f1, f2


def ratio_ci(num, den, n=N_BOOT, seed=BOOT_SEED):
    """Ratio of sums over a seeds x scenarios table, hierarchical bootstrap interval."""
    rng = np.random.default_rng(seed)
    k, m = num.shape
    ws, wc = rng.multinomial(k, np.full(k, 1 / k), size=n), rng.multinomial(m, np.full(m, 1 / m), size=n)
    a, b = ((ws @ num) * wc).sum(1), ((ws @ den) * wc).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = a / b
    return {"value": float(num.sum() / den.sum()) if den.sum() else None, "ci95": [float(v) for v in np.nanpercentile(r, [2.5, 97.5])] if den.sum() else None}


def rate_rows(x):
    rows = []
    for (cell, cond), g in x.by.items():
        row = {"cell": cell, "method": NAMES[cell], "condition": cond, "episodes": len(g), "training_seeds": g.train_seed.nunique(), "scenarios": g.episode_seed.nunique()}
        for k in RATES:
            mat = x.m(cell, cond, k)
            c = contrast([(1, mat, "g")])
            row.update({k: c["difference"], k + "_lo": c["ci95"][0], k + "_hi": c["ci95"][1]})
        s = g[g.outcome == "success"]
        row.update(path_m_success=s.path_length_m.mean(), path_over_oracle_success=(s.path_length_m / s.oracle_path_m).median() if len(s) else np.nan,
                   time_s_success=0.1 * s.steps.mean(), cost_steps_mean=g.cost_steps.mean(), min_clearance_m=g.min_obstacle_clearance_m.min(),
                   activations_per_episode=g.activations.mean(), episodes_with_activation=100 * (g.activations > 0).mean(),
                   recovery_success=100 * g.activations_success.sum() / g.activations.sum() if g.activations.sum() else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def common_success(x, a, b, cond):
    """Path length and time of a and b on the (agent, scenario) pairs that both solve; different agents: not computed."""
    k = ["train_seed", "episode_seed"]
    j = x.by[(a, cond)].merge(x.by[(b, cond)], on=k, suffixes=("_a", "_b"))
    j = j[(j.outcome_a == "success") & (j.outcome_b == "success")]
    return {"pairs": len(j), "path_difference_m": float((j.path_length_m_a - j.path_length_m_b).mean()),
            "time_difference_s": float(0.1 * (j.steps_a - j.steps_b).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "full"))
    a = ap.parse_args()
    res = Path(a.results)
    out = res / "analysis"
    out.mkdir(exist_ok=True)
    man = json.loads((res / "manifest.json").read_text(encoding="utf-8"))
    x = Data(res / "episodes.csv")
    geo = pd.DataFrame([{"episode_seed": s["seed"], "condition": c, "oracle_path_m": s[c]["oracle_path_m"], "hash": s[c]["hash"]}
                        for s in man["scenarios"] for c in "ABC"])
    x.d = x.d.merge(geo, on=["episode_seed", "condition"])
    x.by = {k: g for k, g in x.d.groupby(["cell", "condition"])}

    # validity (protocol section 6): complete table, no duplicates, the filter's guarantee
    n = len(man["scenarios"])
    expect = {c: (1 if c.startswith("map") else 5) * n for c in NAMES}
    filt = x.d[~x.d.configuration.eq("off")]
    val = {"episodes": len(x.d), "expected": 3 * sum(expect.values()),
           "complete": all(len(x.by.get((c, k), ())) == expect[c] for c in NAMES for k in "ABC"),
           "duplicates": int(x.d.duplicated(["cell", "condition", "train_seed", "episode_seed"]).sum()),
           "filter_collisions": int((filt.outcome_ext == "collision").sum()), "filter_margin_violations": int((filt.cost_steps > 0).sum()),
           "filter_min_clearance_m": float(filt.min_obstacle_clearance_m.min())}
    val["pass"] = bool(val["complete"] and val["duplicates"] == 0 and val["filter_collisions"] == 0 and val["filter_margin_violations"] == 0)
    (out / "validity.json").write_text(json.dumps(val, indent=1), encoding="utf-8")
    print(json.dumps(val))
    if not val["pass"]:
        raise SystemExit("validity checks failed: analysis stopped")

    f1, f2 = families(x)
    (out / "primary_family.json").write_text(json.dumps(f1, indent=1), encoding="utf-8")
    (out / "key_secondary_family.json").write_text(json.dumps(f2, indent=1), encoding="utf-8")
    rate_rows(x).to_csv(out / "rates.csv", index=False)
    x.d.groupby(["cell", "condition", "train_seed"])[["r_" + k for k in RATES] + ["cost_steps", "activations"]].mean().reset_index().to_csv(out / "per_seed.csv", index=False)
    x.d.groupby(["cell", "condition", "episode_seed"])[["r_" + k for k in RATES]].mean().reset_index().to_csv(out / "per_scenario.csv", index=False)

    ex = {}   # exploratory: unadjusted
    for k in "ABC":
        for p, q, ms in ((S, PF, ("success", "deadlock", "moving_timeout", "success_800")), (S, PL, ("success", "deadlock", "success_800")),
                         ("F:rec", "F:on", ("success", "deadlock")), ("L:rec", "L:on", ("success", "deadlock")), ("L:rec", S, ("success", "deadlock")),
                         ("U:rec_sensed", S, ("success", "deadlock")), ("U:rec_sensed", PF, ("success", "deadlock")), ("L:on", PF, ("success", "deadlock")),
                         ("F:on", PF, ("success", "deadlock")), ("Lfinal:off", LG, ("success", "collision", "margin_violation", "deadlock")),
                         (PF, P, ("success", "collision", "margin_violation", "deadlock")), (LG, P, ("success", "collision", "margin_violation", "deadlock"))):
            for q_ in ms:
                ex[f"{q_}, {NAMES[p]} - {NAMES[q]}, {k}"] = x.diff(p, q, k, q_)
        ex[f"common successes, SafeNav-RL - PPO+filter, {k}"] = common_success(x, S, PF, k)
        for c in (S, "F:rec", "L:rec", "U:rec_sensed"):
            ex[f"recovery success, {NAMES[c]}, {k}"] = ratio_ci(x.m(c, k, None, "activations_success"), x.m(c, k, None, "activations"))
    for k in "BC":
        ex[f"change of recovery gain (F agents), {k} vs A"] = x.gain_change("F:rec", "F:on", k, "success")
        ex[f"change of recovery gain at 800 steps, {k} vs A"] = x.gain_change(S, PF, k, "success_800")
        ex[f"change of SafeNav-RL minus planner only, {k} vs A"] = x.gain_change(S, PL, k, "success")
    (out / "exploratory.json").write_text(json.dumps(ex, indent=1), encoding="utf-8")
    for nm, f in (("PRIMARY", f1), ("KEY SECONDARY", f2)):
        print(nm)
        for k, v in f.items():
            t = v["seed_t_ci95"]
            print(f"  {k:70s} {v['difference']:+7.1f} [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}] pH={v['p_holm']:.4f} seed-t "
                  f"{'-' if t is None else f'[{t[0]:+.1f}, {t[1]:+.1f}]'} {v['claim']}")


if __name__ == "__main__":
    main()
