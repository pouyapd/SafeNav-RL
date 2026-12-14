"""
analyze.py — the pre-specified analysis of PROTOCOL.md section 5 (do not change after the full results are seen).

    python experiments/ppo_lagrangian/analyze.py

Inputs (written by run_all.py / evaluate.py):
  results/eval_S1/episodes.csv        L, U, F on S1 with configurations off / on / recovery (best checkpoints)
  results/eval_S2/episodes.csv        L, U, F on S2 with off / on
  results/eval_S1_final/episodes.csv  L final checkpoints on S1, off / on
  runs/seed_<k>/                      training logs of L
Outputs: results/analysis/ (primary.json, secondary.json, rates.csv, per_seed.csv, figures).

Statistic: paired hierarchical bootstrap, 10,000 replicates, seed 12345; scenarios resampled jointly for both
agents, training seeds resampled within each agent group; 95 % percentile intervals; two-sided p = 2*min(tail).
Primary family P1-P5 Holm-adjusted; everything else unadjusted and labelled secondary.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = RES / "analysis"
RUNS = HERE / "runs"
N_BOOT, BOOT_SEED = 10_000, 12345
DEADLOCK = ("filter-blocked", "self-stop", "other stall")

METRICS = {   # per-episode value; rates in percentage points
    "success": lambda g: 100.0 * (g.outcome == "success"),
    "collision": lambda g: 100.0 * (g.outcome == "collision"),
    "timeout": lambda g: 100.0 * (g.outcome == "timeout"),
    "episode_has_cost": lambda g: 100.0 * (g.cost_steps > 0),
    "cost_steps": lambda g: g.cost_steps.astype(float),
    "deadlock": lambda g: 100.0 * g["class"].isin(DEADLOCK),
    "filter_blocked": lambda g: 100.0 * (g["class"] == "filter-blocked"),
    "self_stop": lambda g: 100.0 * (g["class"] == "self-stop"),
    "other_stall": lambda g: 100.0 * (g["class"] == "other stall"),
    "moving_timeout": lambda g: 100.0 * (g["class"] == "moving"),
    "duration_steps": lambda g: g.steps.astype(float),
    "path_length_m": lambda g: g.path_length_m.astype(float),
    "return": lambda g: g["return"].astype(float),
    "intervention_rate": lambda g: 100.0 * g.interventions / g.steps,
}

PRIMARY = [  # (id, configuration, metric, candidate, reference)
    ("P1", "off", "collision", "L", "U"),
    ("P2", "off", "episode_has_cost", "L", "U"),
    ("P3", "off", "success", "L", "U"),
    ("P4", "on", "deadlock", "L", "U"),
    ("P5", "on", "deadlock", "L", "F"),
]


def load(name):
    df = pd.read_csv(RES / name / "episodes.csv")
    df["class"] = df["class"].fillna("")
    return df


def matrix(df, agent, filt, stage, metric):
    g = df[(df.agent == agent) & (df["filter"] == filt) & (df.stage == stage)].copy()
    if g.empty:
        return None
    g["v"] = METRICS[metric](g).to_numpy(dtype=float)
    return g.pivot_table(index="train_seed", columns="episode_seed", values="v").sort_index(axis=1)


def boot_diff(a, b, n=N_BOOT, seed=BOOT_SEED):
    cols = a.columns.intersection(b.columns)
    A, B = a[cols].to_numpy(), b[cols].to_numpy()
    rng = np.random.default_rng(seed)
    m = len(cols)
    reps = np.empty(n)
    for i in range(n):
        sc = rng.integers(0, m, m)
        sa = rng.integers(0, A.shape[0], A.shape[0])
        sb = rng.integers(0, B.shape[0], B.shape[0])
        reps[i] = A[np.ix_(sa, sc)].mean() - B[np.ix_(sb, sc)].mean()
    lo, hi = np.percentile(reps, [2.5, 97.5])
    p = min(1.0, 2 * min((reps <= 0).mean(), (reps >= 0).mean()))
    return {"difference": float(A.mean() - B.mean()), "ci95": [float(lo), float(hi)], "p": float(p),
            "p_reported": "<1e-4" if p == 0 else f"{p:.4f}", "scenarios": int(m),
            "seeds": [int(A.shape[0]), int(B.shape[0])], "mean_candidate": float(A.mean()), "mean_reference": float(B.mean())}


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def rates_table(df, scenario_set):
    rows = []
    for (agent, filt, stage), g in df.groupby(["agent", "filter", "stage"]):
        row = {"set": scenario_set, "agent": agent, "filter": filt, "stage": stage, "episodes": len(g),
               "seeds": g.train_seed.nunique()}
        for k, f in METRICS.items():
            row[k] = float(np.mean(f(g)))
        s = g[g.outcome == "success"]
        row["duration_steps_success"] = float(s.steps.mean()) if len(s) else np.nan
        row["path_length_m_success"] = float(s.path_length_m.mean()) if len(s) else np.nan
        row["min_clearance_m"] = float(g.min_obstacle_clearance_m.min())
        rows.append(row)
    return rows


def per_seed_table(df, scenario_set):
    rows = []
    for (agent, filt, stage, seed), g in df.groupby(["agent", "filter", "stage", "train_seed"]):
        t = g[g.outcome == "timeout"]["class"]
        rows.append({"set": scenario_set, "agent": agent, "filter": filt, "stage": stage, "train_seed": seed,
                     "episodes": len(g), "success": 100 * (g.outcome == "success").mean(),
                     "collision": 100 * (g.outcome == "collision").mean(),
                     "episode_has_cost": 100 * (g.cost_steps > 0).mean(), "cost_steps_mean": g.cost_steps.mean(),
                     "filter_blocked": int((t == "filter-blocked").sum()), "self_stop": int((t == "self-stop").sum()),
                     "other_stall": int((t == "other stall").sum()), "moving": int((t == "moving").sum()),
                     "duration_steps": g.steps.mean(), "path_length_m": g.path_length_m.mean()})
    return rows


def main() -> int:
    import argparse
    global RES, OUT, RUNS
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(RES))
    ap.add_argument("--runs", default=str(RUNS))
    a = ap.parse_args()
    RES, RUNS = Path(a.results), Path(a.runs)
    OUT = RES / "analysis"
    OUT.mkdir(parents=True, exist_ok=True)
    s1, s2, s1f = load("eval_S1"), load("eval_S2"), load("eval_S1_final")

    # primary family
    prim = {}
    for pid, filt, metric, cand, ref in PRIMARY:
        prim[pid] = dict(configuration=filt, metric=metric, contrast=f"{cand} - {ref}", set="S1", stage="expert",
                         **boot_diff(matrix(s1, cand, filt, "expert", metric), matrix(s1, ref, filt, "expert", metric)))
    adj = holm(np.array([prim[k]["p"] for k in prim]))
    for (k, v), a in zip(prim.items(), adj):
        v["p_holm"] = float(a)
        v["resolved"] = bool(a < 0.05)
    (OUT / "primary.json").write_text(json.dumps(prim, indent=1), encoding="utf-8")

    # secondary contrasts (unadjusted)
    sec = {}
    for set_name, df in (("S1", s1), ("S2", s2)):
        for filt in sorted(df["filter"].unique()):
            for stage in sorted(df.stage.unique()):
                for ref in ("U", "F"):
                    for metric in METRICS:
                        a, b = matrix(df, "L", filt, stage, metric), matrix(df, ref, filt, stage, metric)
                        if a is None or b is None:
                            continue
                        sec[f"{set_name}|{filt}|{stage}|{metric}|L-{ref}"] = boot_diff(a, b)
    for filt in ("off", "on"):   # final versus best checkpoints of L (seeds resampled independently: conservative)
        for stage in sorted(s1f.stage.unique()):
            for metric in ("success", "collision", "episode_has_cost", "deadlock"):
                a, b = matrix(s1f, "L", filt, stage, metric), matrix(s1, "L", filt, stage, metric)
                if a is not None and b is not None:
                    sec[f"S1|{filt}|{stage}|{metric}|Lfinal-Lbest"] = boot_diff(a, b)
    (OUT / "secondary.json").write_text(json.dumps(sec, indent=1), encoding="utf-8")

    rates = rates_table(s1, "S1") + rates_table(s2, "S2") + [dict(r, agent="L_final") for r in rates_table(s1f, "S1")]
    pd.DataFrame(rates).to_csv(OUT / "rates.csv", index=False)
    per_seed = per_seed_table(s1, "S1") + per_seed_table(s2, "S2") + [dict(r, agent="L_final") for r in per_seed_table(s1f, "S1")]
    pd.DataFrame(per_seed).to_csv(OUT / "per_seed.csv", index=False)

    figures(s1)
    training_figures()
    print(json.dumps(prim, indent=1))
    return 0


def figures(s1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"success": "#2a78d6", "collision": "#d62a2a", "filter-blocked": "#eb6834", "self-stop": "#1baf7a",
              "other stall": "#9a9a9a", "moving": "#eda100"}
    stages = ["beginner", "intermediate", "expert"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    combos = [(a, f) for f in ("off", "on", "recovery") for a in ("L", "U", "F")]
    for ax, stage in zip(axes, stages):
        y = np.arange(len(combos))[::-1]
        left = np.zeros(len(combos))
        for k, col in colors.items():
            w = []
            for a, f in combos:
                g = s1[(s1.agent == a) & (s1["filter"] == f) & (s1.stage == stage)]
                if k in ("success", "collision"):
                    w.append((g.outcome == k).mean() if len(g) else 0)
                else:
                    w.append(((g.outcome == "timeout") & (g["class"] == k)).mean() if len(g) else 0)
            w = np.array(w)
            ax.barh(y, w, left=left, color=col, height=0.62, label=k)
            for yi, li, wi in zip(y, left, w):
                if wi >= 0.08:
                    ax.text(li + wi / 2, yi, f"{100 * wi:.0f}", ha="center", va="center", fontsize=6.5, color="white")
            left += w
        ax.set_yticks(y, [f"{a}, {f}" for a, f in combos], fontsize=7.5)
        ax.set_xlim(0, 1)
        ax.set_title(f"S1, {stage}", fontsize=9)
    axes[-1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "outcomes_S1.pdf")
    fig.savefig(OUT / "outcomes_S1.png", dpi=150)
    plt.close(fig)

    prim = json.loads((OUT / "primary.json").read_text())
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    keys = list(prim)
    for i, k in enumerate(keys[::-1]):
        v = prim[k]
        ax.plot(v["ci95"], [i, i], color="#2a78d6", lw=2)
        ax.plot(v["difference"], i, "o", color="black", ms=4)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_yticks(range(len(keys)), [f"{k}: {prim[k]['metric']} ({prim[k]['configuration']}), {prim[k]['contrast']}"
                                     for k in keys[::-1]], fontsize=7.5)
    ax.set_xlabel("difference (percentage points), 95 % paired hierarchical bootstrap interval", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "primary_contrasts.pdf")
    fig.savefig(OUT / "primary_contrasts.png", dpi=150)
    plt.close(fig)


def training_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(15, 3))
    final = {}
    for s in range(5):
        run = RUNS / f"seed_{s}"
        if not (run / "lagrangian.csv").is_file():
            continue
        lag = list(csv.DictReader(open(run / "lagrangian.csv")))
        pro = list(csv.DictReader(open(run / "progress.csv")))
        val = list(csv.DictReader(open(run / "validation.csv")))
        t = [int(r["timestep"]) / 1e3 for r in lag]
        axes[0].plot(t, [float(r["lagrange_multiplier"]) for r in lag], label=f"seed {s}")
        jc = pd.Series([float(r["ep_cost_mean"]) for r in lag]).rolling(10, min_periods=1).mean()
        axes[1].plot(t, jc)
        tp = [int(float(r["timestep"])) / 1e3 for r in pro]
        axes[2].plot(tp, [float(r["collision_rate_100"]) for r in pro])
        axes[3].plot([int(float(r["timestep"])) / 1e3 for r in val], [float(r["success_rate"]) for r in val], marker=".")
        final[s] = {"lambda_final": float(lag[-1]["lagrange_multiplier"]), "updates": len(lag),
                    "ep_cost_last10_mean": float(np.nanmean([float(r["ep_cost_mean"]) for r in lag[-10:]]))}
    titles = ["Lagrange multiplier λ", "episode cost J_c (rolling mean of 10 rollouts)",
              "training collision rate (last 100 episodes)", "validation success (60 episodes, filter off)"]
    for ax, ttl in zip(axes, titles):
        ax.set_title(ttl, fontsize=8.5)
        ax.set_xlabel("training steps (k)", fontsize=8)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "training_curves.pdf")
    fig.savefig(OUT / "training_curves.png", dpi=150)
    plt.close(fig)
    (OUT / "training_final.json").write_text(json.dumps(final, indent=1), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
