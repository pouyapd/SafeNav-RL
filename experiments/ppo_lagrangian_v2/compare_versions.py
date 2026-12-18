"""
compare_versions.py — before/after comparison of PPO-Lagrangian version 1 (superseded) and version 2 (corrected).
Written before any version-2 result existed. Descriptive: unadjusted intervals. Reads stored files only.

Version 2 - version 1 uses the bootstrap of analyze.py (scenarios resampled jointly, training seeds independently: the two
versions are different agents, even for the same seed number). Effect sizes for L - U and L - F: Hedges' g over the five
training seeds (with its approximate 95 % interval) and Cohen's h for rates.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze import METRICS, boot_diff, matrix   # noqa: E402

V1, V2, OUT = HERE.parent / "ppo_lagrangian", HERE, HERE / "results/comparison_v1_v2"
OUT.mkdir(parents=True, exist_ok=True)


def load(root, name):
    d = pd.read_csv(root / "results" / name / "episodes.csv")
    return d.assign(**{"class": d["class"].fillna("")})


def hedges(a, b):
    n, m = len(a), len(b)
    s = np.sqrt(((n - 1) * np.var(a, ddof=1) + (m - 1) * np.var(b, ddof=1)) / (n + m - 2))
    if s == 0:
        return None
    g = (np.mean(a) - np.mean(b)) / s * (1 - 3 / (4 * (n + m) - 9))
    se = np.sqrt((n + m) / (n * m) + g * g / (2 * (n + m)))
    return [g, g - 1.96 * se, g + 1.96 * se]


def main():
    # 1. evaluations
    rows = []
    for name, confs in (("eval_S1", ("off", "on", "recovery")), ("eval_S2", ("off", "on")), ("eval_S1_final", ("off", "on"))):
        a, b = load(V1, name), load(V2, name)
        for conf in confs:
            for m in ("success", "collision", "episode_has_cost", "cost_steps", "deadlock", "filter_blocked", "self_stop", "moving_timeout", "path_length_m"):
                r = boot_diff(matrix(b, "L", conf, "expert", m), matrix(a, "L", conf, "expert", m))
                rows.append({"set": name[5:], "configuration": conf, "metric": m, "version_1": r["mean_reference"], "version_2": r["mean_candidate"],
                             "difference": r["difference"], "lo": r["ci95"][0], "hi": r["ci95"][1], "p_unadjusted": r["p"]})
    ev = pd.DataFrame(rows).round(3)
    ev.to_csv(OUT / "evaluations.csv", index=False)
    # 2. primary tests side by side
    p1, p2 = (json.loads((r / "results/analysis/primary.json").read_text()) for r in (V1, V2))
    pr = pd.DataFrame([{"test": k, "metric": p2[k]["metric"], "configuration": p2[k]["configuration"], "contrast": p2[k]["contrast"],
                        **{f"{q}_{v}": x for v, p in (("v1", p1[k]), ("v2", p2[k])) for q, x in (("difference", p["difference"]), ("lo", p["ci95"][0]), ("hi", p["ci95"][1]), ("p_holm", p["p_holm"]), ("resolved", p["resolved"]))}}
                       for k in p2])
    pr.round(4).to_csv(OUT / "primary_tests.csv", index=False)
    # 3. effect sizes of the corrected comparison
    s1, eff = load(V2, "eval_S1"), []
    for k, v in p2.items():
        c, r = v["contrast"].split(" - ")
        x, y = (matrix(s1, g, v["configuration"], "expert", v["metric"]).mean(axis=1).to_numpy() for g in (c, r))
        h = 2 * np.arcsin(np.sqrt(x.mean() / 100)) - 2 * np.arcsin(np.sqrt(y.mean() / 100))
        eff.append({"test": k, "contrast": v["contrast"], "metric": v["metric"], "configuration": v["configuration"], "hedges_g": hedges(x, y), "cohens_h": h,
                    "per_seed_" + c: x.tolist(), "per_seed_" + r: y.tolist()})
    (OUT / "effect_sizes_v2.json").write_text(json.dumps(eff, indent=1), encoding="utf-8")
    # 4. checkpoints and training
    rows, curves = [], {}
    for ver, root in (("version 1", V1), ("version 2", V2)):
        for s in range(5):
            d = root / f"runs/seed_{s}"
            val, lag, pro, epi = (pd.read_csv(d / f"{f}.csv") for f in ("validation", "lagrangian", "progress", "episodes"))
            key = list(zip(val.success_rate, -val.collision_rate, val.mean_return))
            i = max(range(len(key)), key=lambda j: key[j])
            rows.append({"version": ver, "seed": s, "selected_step": int(val.timestep[i]), "expert_stage_from": int(pro[pro.stage == "expert"].timestep.min()) if (pro.stage == "expert").any() else None,
                         "val_success_selected": val.success_rate[i], "val_success_last": val.success_rate.iloc[-1], "lambda_selected": lag.lagrange_multiplier[(lag.timestep - val.timestep[i]).abs().idxmin()],
                         "lambda_last": lag.lagrange_multiplier.iloc[-1], "ep_cost_last_quarter": lag.ep_cost_mean[lag.timestep > 750_000].mean(),
                         "zero_cost_rollouts_last_quarter": (lag.ep_cost_mean[lag.timestep > 750_000] == 0).mean(), "entropy_last": pro.entropy.iloc[-1],
                         "training_episodes": len(epi), "training_collisions": int(epi.collision.sum())})
            curves[(ver, s)] = (val, lag)
    t = pd.DataFrame(rows).round(4)
    t.to_csv(OUT / "training.csv", index=False)
    # 5. training curves
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    for ver, col in (("version 1", "#9a9994"), ("version 2", "#2a78d6")):
        for ax, get, lab in ((axes[0], lambda v, l: (v.timestep, 100 * v.success_rate), "validation success (%)"), (axes[1], lambda v, l: (l.timestep, l.ep_cost_mean.rolling(20, min_periods=1).mean()), "violating steps per episode"),
                             (axes[2], lambda v, l: (l.timestep, l.lagrange_multiplier), "multiplier λ")):
            xy = [get(*curves[(ver, s)]) for s in range(5)]
            for x, y in xy:
                ax.plot(x / 1e3, y, color=col, linewidth=0.6, alpha=0.45)
            ax.plot(xy[0][0] / 1e3, np.mean([y for _, y in xy], axis=0), color=col, linewidth=1.8, label=ver.replace("version 1", "version 1 (superseded)").replace("version 2", "version 2 (corrected)"))
            ax.set_ylabel(lab, fontsize=8)
            ax.set_xlabel("training steps (thousands)", fontsize=8)
            ax.tick_params(labelsize=7.5)
            ax.spines[["top", "right"]].set_visible(False)
    for ax in axes:
        ax.set_ylim(bottom=0)          # after both versions are drawn, so that no curve is cut off
    hd, lb = axes[0].get_legend_handles_labels()
    fig.legend(hd, lb, loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    plt.rcParams["pdf.fonttype"] = 42
    fig.savefig(OUT / "training_curves_v1_v2.pdf", bbox_inches="tight")
    fig.savefig(OUT / "training_curves_v1_v2.png", dpi=160, bbox_inches="tight")
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(t.to_string(), "\n", ev.to_string(), "\n", pr.round(3).to_string())


if __name__ == "__main__":
    main()
