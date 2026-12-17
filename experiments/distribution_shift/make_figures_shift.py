"""
make_figures_shift.py — figures of the shift experiment, in the style of the paper's other figures. Reads stored results;
the trajectory figure replays stored checkpoints on one scenario chosen by a rule and checks the replay against the results.

    python experiments/distribution_shift/make_figures_shift.py --out paper_draft/revision_5/figures
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]
C = {"success": "#2a78d6", "filter-blocked": "#eb6834", "stop": "#1baf7a", "moving": "#eda100", "collision": "#2b2b2b"}
LAB = {"success": "success", "filter-blocked": "filter-blocked", "stop": "self-stop / other stall", "moving": "moving timeout", "collision": "collision"}
INK, MUTED, GRID, WHITE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.7, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
COND = {"A": "(a) reference", "B": "(b) moderate: denser", "C": "(c) severe: wall with a doorway"}


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def bars(ax, d, cells, labels):
    y = -np.arange(len(cells), dtype=float)
    left = np.zeros(len(cells))
    for k in C:
        w = []
        for c in cells:
            g = d[d.cell == c]
            w.append({"success": (g.outcome == "success").mean(), "collision": (g.outcome == "collision").mean(), "filter-blocked": (g["class"] == "filter-blocked").mean(),
                      "stop": g["class"].isin(["self-stop", "other stall"]).mean(), "moving": (g["class"] == "moving").mean()}[k])
        w = np.array(w)
        ax.barh(y, w, left=left, color=C[k], edgecolor=WHITE, linewidth=0.8, height=0.72, label=LAB[k], hatch="////" if k == "filter-blocked" else None)
        for yi, li, wi in zip(y, left, w):
            if wi >= 0.07:
                ax.text(li + wi / 2, yi, f"{100 * wi:.0f}", ha="center", va="center", fontsize=7.5, color=WHITE if k == "collision" else INK)
        left += w
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, .5, 1], ["0", "50", "100 %"])


def fig_outcomes(d, out, name, cells, labels, h):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, h), sharey=True)
    for ax, k in zip(axes, "ABC"):
        bars(ax, d[d.condition == k], cells, labels)
        ax.set_title(COND[k], loc="left")
    hd, lb = axes[0].get_legend_handles_labels()
    fig.legend(hd, lb, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.03), columnspacing=1.2, handlelength=1.5)
    fig.tight_layout(rect=(0, 0.35 / h, 1, 1))
    save(fig, out, name)


def fig_seeds(d, out):
    cells = [("U:off", "PPO", "#52514e", "o"), ("U:on", "PPO + filter", "#eb6834", "s"), ("U:rec", "PPO + filter + C", "#2a78d6", "D"), ("map:planner_only", "planner only", "#0b0b0b", "^")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for ax, (m, f) in zip(axes, (("success (%)", lambda g: g.outcome == "success"), ("deadlock (%)", lambda g: g["class"].isin(["filter-blocked", "self-stop", "other stall"])))):
        for i, (c, lab, col, mk) in enumerate(cells):
            g = d[d.cell == c]
            p = 100 * f(g).groupby([g.condition, g.train_seed]).mean().unstack()
            x = np.arange(3) + 0.11 * (i - 1.5)
            for s in p.columns:
                ax.plot(x, p[s], mk, color=col, markersize=3, alpha=0.45, markeredgewidth=0)
            ax.plot(x, p.mean(axis=1), "-", color=col, linewidth=1.2)
            ax.plot(x, p.mean(axis=1), mk, color=col, markersize=5.5, markeredgecolor=WHITE, markeredgewidth=0.7, label=lab)
        ax.set_xticks(range(3), ["reference", "moderate", "severe"])
        ax.set_ylabel(m)
        ax.set_ylim(-3, 103)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    hd, lb = axes[0].get_legend_handles_labels()
    fig.legend(hd, lb, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, out, "shift_seeds")


def fig_doorway(d, man, out):
    door = {s["seed"]: (s["C"]["door_width_m"], s["C"]["door_offset_third"]) for s in man["scenarios"]}
    g = d[d.condition == "C"].copy()
    g["w"], g["t"] = g.episode_seed.map(lambda s: door[s][0]), g.episode_seed.map(lambda s: door[s][1])
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.2), sharey=True)
    for ax, (c, lab) in zip(axes, (("U:off", "PPO"), ("U:on", "PPO + filter"), ("U:rec", "PPO + filter + C"), ("map:planner_only", "planner only"))):
        p = 100 * (g[g.cell == c].outcome == "success").groupby([g.w, g.t]).mean().unstack()
        ax.imshow(p, cmap="Blues", vmin=0, vmax=130, aspect="auto")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{p.iloc[i, j]:.0f}", ha="center", va="center", fontsize=8.5, color=INK)
        ax.set_xticks(range(3), ["near", "mid", "far"])
        ax.set_yticks(range(3), [f"{v:.2f} m" for v in p.index])
        ax.tick_params(length=0)
        ax.set_title(lab, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("doorway width")
    fig.supxlabel("distance of the doorway from the straight line to the goal", fontsize=8.5, color=INK)
    fig.tight_layout()
    save(fig, out, "shift_doorway")


def fig_scenarios(d, man, out):
    """Rule: the lowest-index scenario in which PPO + filter (training seed 0) deadlocks in all three conditions."""
    import shift_scenarios as sc
    from safenav.agents.policy import PPOPolicy
    from safenav.recovery import RecoveryConfig, RecoveryController
    dead = d[(d.cell == "U:on") & (d.train_seed == 0) & d["class"].isin(["filter-blocked", "self-stop", "other stall"])]
    n = dead.groupby("episode_seed").condition.nunique()
    s = next(x for x in man["scenarios"] if n.get(x["seed"], 0) == 3)
    cfg, pol = sc.load(), PPOPolicy.from_checkpoint(ROOT / "results/checkpoints/unfiltered/seed_0.pt", deterministic=True)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.75))
    for ax, k in zip(axes, "ABC"):
        for x, y, r in s[k]["obstacles"]:
            ax.add_patch(plt.Circle((x, y), r, color="#c9c8c3", linewidth=0))
            ax.add_patch(plt.Circle((x, y), r + 0.6, fill=False, color=MUTED, linewidth=0.4, linestyle=":"))
        for cell, col, lab in (("U:on", C["filter-blocked"], "PPO + filter"), ("U:rec", C["success"], "PPO + filter + C")):
            env = sc.build_env(cfg, k, True, 400)
            obs, _ = sc.reset(env, k, s["seed"], tuple(s["door_cell"]))
            ctl = RecoveryController(pol, RecoveryConfig(mode="C", cost="geodesic", planner="fast")) if cell == "U:rec" else pol
            ctl.reset(seed=s["seed"])
            if cell == "U:rec":
                ctl.bind(env, s["seed"])
            done = False
            while not done:
                obs, _, a, b, info = env.step(np.asarray(ctl.act(obs), dtype=float))
                done = a or b
            t = np.asarray(env.unwrapped.trajectory)
            r = d[(d.cell == cell) & (d.train_seed == 0) & (d.condition == k) & (d.episode_seed == s["seed"])].iloc[0]
            assert np.allclose(t[-1], [r.end_x, r.end_y]) and len(t) - 1 == r.steps
            ax.plot(t[:, 0], t[:, 1], color=col, linewidth=1.5, label=lab, zorder=3 if cell == "U:on" else 2)
            ax.plot(*t[-1], "X" if r.outcome != "success" else "o", color=col, markersize=6, markeredgecolor=WHITE, markeredgewidth=0.6, zorder=4)
        ax.plot(*s[k]["start"], "o", color=INK, markersize=4.5, zorder=5)
        ax.add_patch(plt.Circle(s[k]["goal"], 0.5, color=C["stop"], alpha=0.45, linewidth=0))
        ax.set(xlim=(0, 10), ylim=(0, 10), aspect="equal", xticks=[], yticks=[])
        for sp in ax.spines.values():
            sp.set_visible(True)
        ax.set_title(COND[k], loc="left", fontsize=8.5)
    hd = [plt.Line2D([], [], color=C["filter-blocked"], linewidth=1.5), plt.Line2D([], [], color=C["success"], linewidth=1.5), plt.Line2D([], [], marker="o", color=INK, linestyle="none", markersize=4.5),
          plt.Line2D([], [], marker="o", color=C["stop"], alpha=0.45, linestyle="none", markersize=8), plt.Line2D([], [], marker="X", color=MUTED, linestyle="none", markersize=6)]
    fig.legend(hd, ["PPO + filter", "PPO + filter + C", "start", "goal region", "timeout"], loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, out, "shift_scenarios")
    print("scenario figure: index", s["index"], "seed", s["seed"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "paper_draft/revision_5/figures"))
    ap.add_argument("--results", default=str(HERE / "full_v2"))
    a = ap.parse_args()
    out, res = Path(a.out), Path(a.results)
    d = pd.read_csv(res / "episodes.csv")
    d["class"] = d["class"].fillna("")
    man = json.loads((res / "manifest.json").read_text(encoding="utf-8"))
    fig_outcomes(d, out, "shift_outcomes", ["U:off", "U:on", "U:rec", "U:rec_sensed", "map:planner_only"], ["PPO", "PPO + filter", "PPO + filter + C", "PPO + filter + C,\nsensed map", "planner only"], 2.6)
    fig_outcomes(d, out, "shift_outcomes_other", ["F:on", "F:rec", "L:off", "L:on", "L:rec", "Lfinal:off"],
                 ["F + filter", "F + filter + recovery", "L", "L + filter", "L + filter + recovery", "L, last checkpoint"], 2.9)
    fig_seeds(d, out)
    fig_doorway(d, man, out)
    fig_scenarios(d, man, out)
