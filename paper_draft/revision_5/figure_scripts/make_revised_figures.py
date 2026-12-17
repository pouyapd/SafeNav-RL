"""
make_revised_figures.py — revision 2: more readable versions of Figure 13 (effects) and Figure 14 (robustness);
final audit (2026-11-18): Figures 5 and 6 redrawn with axis labels that no longer run past the PDF edge.

    python make_revised_figures.py

Reads committed results only. Uses the style of ../make_final_figures.py and writes to ./figures/
(the previous package in ../figures/ is not touched). Other figures are unchanged copies.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("mf", HERE / "make_final_figures.py")
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)
mf.OUT = HERE.parent / "figures"
plt, C, INK, MUTED, GRID, WHITE = mf.plt, mf.C, mf.INK, mf.MUTED, mf.GRID, mf.WHITE
R3, R4 = mf.R3, mf.R4
MF_RC = {k: plt.rcParams[k] for k in ("font.size", "axes.titlesize", "axes.labelsize", "xtick.labelsize",
                                       "ytick.labelsize", "legend.fontsize")}   # style of make_final_figures.py
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8})


def fig_effects():
    s3 = json.loads((R3 / "summary.json").read_text())["primary"]
    s4 = json.loads((R4 / "summary.json").read_text())["R"]["primary"]
    rows = [("expert, exact map", lambda m, t: s3[f"C_minus_baseline_{m}_{t}"], "Round 3 (500 scenarios)")]
    for k, lab in (("intermediate", "intermediate stage"), ("dense", "dense, 8–13 obstacles"),
                   ("heading", "random initial heading"), ("localisation_error", "position noise"),
                   ("sensed_map", "sensor-built map"), ("map_error", "wrong map")):
        rows.append((lab, (lambda kk: (lambda m, t: s4[f"{kk}|{m}|{t}"]))(k), "Round 4 (200 scenarios each)"))
    # vertical layout: round 3 row on top, a gap, then the six round-4 rows
    ypos, y = [], 0.0
    for i, r in enumerate(rows):
        if i == 1:
            y -= 0.6
        ypos.append(y)
        y -= 1.0
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.9), sharey=True)
    for ax, (metric, title, col, xlim) in zip(axes, (
            ("deadlock", "(a) total deadlock, C − baseline", C["type1"], (-75, 2)),
            ("success", "(b) success, C − baseline", C["success"], (-2, 60)))):
        for k, yi in enumerate(ypos):
            if k % 2 == 0:
                ax.axhspan(yi - 0.5, yi + 0.5, color="#f4f3f0", zorder=0, linewidth=0)
        for (lab, get, _), yi in zip(rows, ypos):
            for off, tname, mk in ((0.17, "with_filter", "o"), (-0.17, "without_filter", "s")):
                r = get(metric, tname)
                d, lo, hi = 100 * r["difference"], 100 * r["ci95"][0], 100 * r["ci95"][1]
                ax.plot([lo, hi], [yi + off] * 2, color=col, linewidth=2.6, solid_capstyle="round", alpha=0.9, zorder=2)
                ax.plot(d, yi + off, mk, color=INK, markersize=4.2, markeredgecolor=WHITE, markeredgewidth=0.7, zorder=3)
        ax.axvline(0, color=MUTED, linewidth=0.9)
        ax.set_xlim(*xlim)
        ax.set_title(title, loc="left")
        ax.set_xlabel("percentage points (95 % interval)")
        mf.grid(ax)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(ypos[-1] - 0.7, ypos[0] + 0.7)
    axes[0].set_yticks(ypos, [r[0] for r in rows])
    axes[0].text(-0.02, ypos[0] + 0.62, "round 3", transform=axes[0].get_yaxis_transform(), ha="right", va="bottom",
                 fontsize=8, color=MUTED, style="italic")
    axes[0].text(-0.02, ypos[1] + 0.62, "round 4", transform=axes[0].get_yaxis_transform(), ha="right", va="bottom",
                 fontsize=8, color=MUTED, style="italic")
    fig.legend([plt.Line2D([], [], marker="o", color=INK, linestyle="none", markersize=4.2),
                plt.Line2D([], [], marker="s", color=INK, linestyle="none", markersize=4.2)],
               ["agents trained with the filter", "agents trained without the filter"], frameon=False,
               loc="lower center", ncol=2, bbox_to_anchor=(0.58, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    mf.save(fig, "effects_forest")


def comp4(g):
    n, c = len(g), g["class"].fillna("")
    return {"success": (g.outcome == "success").mean(), "type1": (c == "filter-blocked").sum() / n,
            "type2": c.isin(["self-stop", "other stall"]).sum() / n,
            "other": ((c == "moving") & (g.outcome != "collision")).sum() / n, "collision": (g.outcome == "collision").sum() / n}


def fig_robustness():
    d = {k: pd.read_csv(R4 / k / "episodes.csv") for k in ("r_expert", "r_intermediate", "r_dense", "r_heading")}
    groups = [("expert set", [("baseline", "r_expert", "baseline"), ("C, exact map", "r_expert", "C"),
                              ("C, position noise", "r_expert", "C_loc"), ("C, sensor-built map", "r_expert", "C_sensed"),
                              ("C, wrong map", "r_expert", "C_map")]),
              ("intermediate stage", [("baseline", "r_intermediate", "baseline"), ("C", "r_intermediate", "C")]),
              ("dense (8–13 obst.)", [("baseline", "r_dense", "baseline"), ("C", "r_dense", "C")]),
              ("random heading", [("baseline", "r_heading", "baseline"), ("C", "r_heading", "C")])]
    ypos, labels, members, gl, y = [], [], [], [], 0.0
    for gname, items in groups:
        gl.append((gname, y))
        for lab, tag, meth in items:
            ypos.append(y)
            labels.append(lab)
            members.append((tag, meth))
            y -= 1.0
        y -= 0.7
    names = {"success": "success", "type1": "filter-blocked", "type2": "self-stop / other stall",
             "other": "moving timeout", "collision": "collision"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.6), sharey=True)
    check = {}
    for ax, (agent, title) in zip(axes, (("filtered", "(a) agents trained with the filter"),
                                        ("unfiltered", "(b) agents trained without the filter"))):
        comps = []
        for tag, meth in members:
            g = d[tag]
            comps.append(comp4(g[(g.method == meth) & (g.agent == agent)]))
        left = np.zeros(len(members))
        for k in ("success", "type1", "type2", "other", "collision"):
            w = np.array([c[k] for c in comps])
            if not w.any():
                continue
            ax.barh(ypos, w, left=left, color=C[k], edgecolor=WHITE, linewidth=0.8, height=0.72, label=names[k],
                    hatch="////" if k == "type1" else None)
            for yi, li, wi in zip(ypos, left, w):
                if wi >= 0.07:
                    ax.text(li + wi / 2, yi, f"{wi * 100:.0f}", ha="center", va="center", fontsize=7.5, color=INK)
            left += w
        check[agent] = [round(c["success"] * 100, 1) for c in comps]
        ax.set_xlim(0, 1)
        ax.set_xticks([0, .25, .5, .75, 1], ["0", "25", "50", "75", "100 %"])
        ax.set_title(title, loc="left")
        ax.tick_params(axis="y", length=0)
        for gname, gy in gl:
            ax.axhline(gy + 0.62, color=GRID, linewidth=0.8)
    axes[0].set_yticks(ypos, labels)
    for gname, gy in gl:
        axes[0].text(-0.02, gy + 0.68, gname, transform=axes[0].get_yaxis_transform(), ha="right", va="bottom",
                     fontsize=8, color=MUTED, style="italic")
    axes[0].set_ylim(ypos[-1] - 0.7, gl[0][1] + 1.3)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.55, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    mf.save(fig, "r4_robustness")
    return check


def fig_paired():
    """Figure 6 (final audit, 2026-11-18): identical to make_final_figures.fig_paired, except that the x-axis label,
    which was cut off at the right edge of the PDF, is shorter. Same data (paper_draft/generated/stats.json)."""
    with plt.rc_context(MF_RC):
        s = json.loads((mf.ROOT / "paper_draft" / "generated" / "stats.json").read_text())
        items = [("success: " + r["comparison (expert, success rate)"], r["difference"], r["ci95_low"], r["ci95_high"],
                  C["success"]) for r in s["success_contrasts_expert"]]
        items += [("stall rate: " + r["comparison"], r["difference"], r["ci95_low"], r["ci95_high"],
                   C["type1"] if r["comparison"].startswith("Type I ") else C["type2"])
                  for r in s["stall_contrasts"] if r["stage"] == "expert"]
        fig, ax = plt.subplots(figsize=(7.0, 3.0))
        y = np.arange(len(items))[::-1]
        for yi, (lab, d, lo, hi, col) in zip(y, items):
            ax.plot([lo * 100, hi * 100], [yi, yi], color=col, linewidth=2.2, solid_capstyle="round", alpha=0.85)
            ax.plot(d * 100, yi, "o", markersize=5, color=INK, markeredgecolor=WHITE, markeredgewidth=1.0, zorder=3)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_yticks(y, [i[0] for i in items], fontsize=6.5)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("paired difference (percentage points; 95 % bootstrap interval)")
        mf.grid(ax)
        fig.tight_layout()
        mf.save(fig, "paired_differences")


def fig_geometry():
    """Figure 5 (final audit, 2026-11-18): identical to the stall_geometry part of
    make_final_figures.fig_taxonomy_and_geometry, except that the x-axis label of panel (b), whose end ran past the
    right edge of the PDF, is shorter and names the plotted quantity (the obstacle barrier)."""
    with plt.rc_context(MF_RC):
        tax = pd.read_csv(mf.ROOT / "research" / "audit_outputs" / "stall_taxonomy_all.csv")
        blocked = tax[(tax["class"] == "filter-blocked") & (tax.policy == "ppo")]
        selfstop = tax[(tax["class"] == "self-stop") & (tax.policy == "ppo") & (tax.actions == "mean")]
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2))
        ax = axes[0]
        ax.hist(blocked.end_heading_to_obstacle_deg, bins=np.arange(0, 181, 7.5), color=C["type1"], edgecolor=WHITE,
                linewidth=0.6, hatch="////")
        ax.axvline(90, color=MUTED, linestyle="--", linewidth=0.8)
        ax.text(93, ax.get_ylim()[1] * 0.85, "90°: tangent", fontsize=6.5, color=MUTED)
        ax.set_xlabel("angle between heading and obstacle direction (deg)")
        ax.set_ylabel("filter-blocked stalls")
        ax.set_title(f"(a) filter-blocked, all PPO conditions (n = {len(blocked)})", loc="left")
        ax = axes[1]
        ax.hist(selfstop.end_obstacle_barrier_m, bins=np.arange(0, 1.45, 0.05), color=C["type2"], edgecolor=WHITE,
                linewidth=0.6)
        ax.set_xlabel("obstacle barrier $h$ at the stop (m)")
        ax.set_ylabel("self-stops")
        ax.set_title(f"(b) self-stops, PPO, mean actions (n = {len(selfstop)})", loc="left")
        for a in axes:
            mf.grid(a, "y")
        fig.tight_layout()
        mf.save(fig, "stall_geometry")


if __name__ == "__main__":
    fig_effects()
    print("robustness success (%):", fig_robustness())
    fig_paired()
    fig_geometry()
    sys.exit(0)
