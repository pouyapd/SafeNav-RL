"""
make_final_figures.py — every data figure of the final manuscript, in one consistent style.

    python paper_draft/final_submission/make_final_figures.py

Reads committed results only (no training; the stall-mechanism panel replays two committed baseline
episodes deterministically from their seeds, chosen by a fixed rule). Writes PDF figures to
paper_draft/final_submission/figures/. Unchanged figures are copied from paper_draft/figures/.

Palette (colour-blind safe, used in every figure):
  success  #2a78d6 (blue)    filter-blocked  #eb6834 (orange, hatched)
  self-stop #1baf7a (green)  moving timeout  #eda100 (amber)    collision  #2b2b2b
"""

import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
OUT = HERE.parent / "figures"
SRC_FIG = ROOT / "paper_draft" / "figures"
R2 = ROOT / "research" / "experiments" / "round2" / "results"
R3 = ROOT / "research" / "experiments" / "round3" / "results" / "main"
R4 = ROOT / "research" / "experiments" / "round4" / "results"

C = {"success": "#2a78d6", "type1": "#eb6834", "type2": "#1baf7a", "other": "#eda100", "collision": "#2b2b2b"}
INK, MUTED, GRID, WHITE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "figure.facecolor": WHITE, "axes.facecolor": WHITE, "savefig.facecolor": WHITE,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
LOG = {}


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ CBF geometry (new)
def fig_cbf_geometry():
    from safenav.env.obstacle_map import Obstacle
    from safenav.safety.cbf_filter import CBFSafetyFilter
    f = CBFSafetyFilter(dt=0.1, robot_radius=0.3, safe_distance=0.3, gamma=0.5, workspace_size=None, wall_margin=0.1)
    obs = [Obstacle(0.0, 0.0, 0.6)]
    keep = 0.6 + 0.3 + 0.3
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1.0, 1.25]})
    ax = axes[0]
    ax.add_patch(plt.Circle((0, 0), 0.6, color="#c9c8c3", zorder=1))
    ax.add_patch(plt.Circle((0, 0), 0.9, fill=False, color=MUTED, linewidth=0.8, linestyle="--", zorder=2))
    ax.add_patch(plt.Circle((0, 0), keep, fill=False, color=C["type1"], linewidth=1.2, zorder=2))
    eps = 0.05
    p = np.array([-(keep + eps), 0.0])
    ax.add_patch(plt.Circle(p, 0.3, fill=False, color=INK, linewidth=0.8, zorder=3))
    cmap = plt.get_cmap("viridis")
    for th in np.deg2rad(np.arange(0, 360, 15)):
        v = f.speed_limit(p, th, obs)
        L = 0.15 + 0.75 * v
        ax.annotate("", xy=p + L * np.array([np.cos(th), np.sin(th)]), xytext=p,
                    arrowprops=dict(arrowstyle="-|>", color=cmap(v), linewidth=1.1, mutation_scale=7), zorder=4)
    ax.plot(*p, "o", color=INK, markersize=2.5, zorder=5)
    ax.text(0, 0, "obstacle", ha="center", va="center", fontsize=6.5, color=INK)
    ax.text(0.95, -0.55, "body contact", fontsize=6, color=MUTED, ha="left")
    ax.text(0.45, 1.2, "keep-out boundary $h=0$\n(margin $d$ = 0.3 m)", fontsize=6, color=C["type1"], ha="left")
    ax.set_title(f"(a) robot at $h$ = {eps:.2f} m; arrows: headings,\nlength and colour = speed limit $\\bar v$", loc="left", fontsize=7)
    ax.set_xlim(-2.6, 2.2)
    ax.set_ylim(-1.7, 1.7)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.05, pad=0.02, aspect=30)
    cb.set_label("speed limit $\\bar v$ (m/s)", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    ax = axes[1]
    phis = np.linspace(0, 180, 721)
    hs = [0.01, 0.05, 0.2, 0.5, 1.0]
    cols = [cmap(x) for x in np.linspace(0.05, 0.85, len(hs))]
    for h, col in zip(hs, cols):
        q = np.array([-(keep + h), 0.0])          # obstacle in direction 0 deg from q
        v = [f.speed_limit(q, np.deg2rad(ph), obs) for ph in phis]
        ax.plot(phis, v, color=col, linewidth=1.3, label=f"$h$ = {h:g} m")
    ax.axvline(90, color=MUTED, linestyle="--", linewidth=0.8)
    ax.text(92, 0.06, "tangent (90°)", fontsize=6.5, color=MUTED)
    ax.set_xlim(0, 180)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
    ax.set_xlabel("angle between heading and obstacle direction (deg)")
    ax.set_ylabel("speed limit $\\bar v$ (m/s)")
    ax.set_title("(b) $\\bar v=\\min\\{1,\\gamma h/\\cos\\varphi\\}$ for headings that close in ($\\gamma$ = 0.5 s$^{-1}$)",
                 loc="left", fontsize=7)
    ax.legend(frameon=False, loc="center right", fontsize=6.5)
    grid(ax, "both")
    fig.tight_layout()
    save(fig, "cbf_geometry")
    # numerical cross-check of the filter against the closed form used in the caption
    q = np.array([-(keep + 0.2), 0.0])
    LOG["cbf_check"] = abs(f.speed_limit(q, np.deg2rad(30), obs) - min(1, 0.5 * 0.2 / np.cos(np.deg2rad(30))))


# ------------------------------------------------------------------ stall taxonomy and geometry (restyled)
def fig_taxonomy_and_geometry():
    tax = pd.read_csv(ROOT / "research" / "audit_outputs" / "stall_taxonomy_all.csv")
    conds = [
        ("PPO trained w/o filter, mean", (tax.policy == "ppo") & (tax.variant == "unfiltered") & (tax.actions == "mean")),
        ("PPO trained w/o filter, sampled", (tax.policy == "ppo") & (tax.variant == "unfiltered") & (tax.actions == "sampled")),
        ("PPO trained with filter, mean", (tax.policy == "ppo") & (tax.variant == "filtered") & (tax.actions == "mean")),
        ("PPO trained with filter, sampled", (tax.policy == "ppo") & (tax.variant == "filtered") & (tax.actions == "sampled")),
        ("Go-to-goal", tax.policy == "gotogoal"),
        ("Potential field", tax.policy == "potential_field")]
    cls = [("filter-blocked", "type1", "filter-blocked (Type I)"), ("self-stop", "type2", "self-stop (Type II)"),
           ("moving", "other", "moving timeout")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    counts = {}
    for ax, stage in zip(axes, ("intermediate", "expert")):
        y = np.arange(len(conds))[::-1]
        for yi, (lab, sel) in zip(y, conds):
            g = tax[sel & (tax.stage == stage)]
            left = 0.0
            for c, key, _ in cls:
                k = int((g["class"] == c).sum())
                rate = 100 * k / len(g)
                counts[(stage, lab, c)] = k
                if k:
                    ax.barh(yi, rate, left=left, height=0.62, color=C[key], edgecolor=WHITE, linewidth=0.8,
                            hatch="////" if key == "type1" else None)
                    if rate >= 4:
                        ax.text(left + rate / 2, yi, f"{rate:.0f}", ha="center", va="center", fontsize=6.5, color=INK)
                left += rate
        ax.set_yticks(y, [c[0] for c in conds])
        ax.set_xlim(0, 60)
        ax.set_xlabel("timeouts per 100 episodes (filter on)")
        ax.set_title(f"{stage} stage, 100 test scenarios", loc="left")
        ax.tick_params(axis="y", length=0)
        grid(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=C[k], edgecolor=WHITE, hatch="////" if k == "type1" else None)
               for _, k, _ in cls]
    fig.legend(handles, [n for *_, n in cls], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.6, -0.04))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "stall_taxonomy")
    LOG["taxonomy_expert_unfiltered_mean_type1"] = counts[("expert", "PPO trained w/o filter, mean", "filter-blocked")]
    LOG["taxonomy_expert_filtered_mean_type2"] = counts[("expert", "PPO trained with filter, mean", "self-stop")]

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
    ax.hist(selfstop.end_obstacle_barrier_m, bins=np.arange(0, 1.45, 0.05), color=C["type2"], edgecolor=WHITE, linewidth=0.6)
    ax.set_xlabel("barrier value $h$ at the stop (m; 0 = keep-out boundary)")
    ax.set_ylabel("self-stops")
    ax.set_title(f"(b) self-stops, PPO, mean actions (n = {len(selfstop)})", loc="left")
    for a in axes:
        grid(a, "y")
    fig.tight_layout()
    save(fig, "stall_geometry")
    LOG["geometry_n"] = (len(blocked), len(selfstop))


# ------------------------------------------------------------------ paired differences (restyled)
def fig_paired():
    s = json.loads((ROOT / "paper_draft" / "generated" / "stats.json").read_text())
    items = [("success: " + r["comparison (expert, success rate)"], r["difference"], r["ci95_low"], r["ci95_high"], C["success"])
             for r in s["success_contrasts_expert"]]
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
    ax.set_xlabel("paired difference (percentage points, expert stage) with 95 % hierarchical bootstrap interval")
    grid(ax)
    fig.tight_layout()
    save(fig, "paired_differences")


# ------------------------------------------------------------------ DWA (restyled: one row)
def comp2(df):
    n = len(df)
    t = df[df.outcome == "timeout"]["class"]
    return {"success": (df.outcome == "success").sum() / n, "type1": (t == "filter-blocked").sum() / n,
            "type2": (t == "self-stop").sum() / n, "other": t.isin(["moving", "other stall"]).sum() / n,
            "collision": (df.outcome == "collision").sum() / n}


def stacked(ax, labels, comps, title, keys=("success", "type1", "type2", "other", "collision"), ylabels=True):
    names = {"success": "success", "type1": "filter-blocked (Type I)", "type2": "self-stop (Type II)",
             "other": "moving timeout / other", "collision": "collision"}
    y = np.arange(len(labels))[::-1]
    left = np.zeros(len(labels))
    for k in keys:
        w = np.array([c.get(k, 0.0) for c in comps])
        if not w.any():
            continue
        ax.barh(y, w, left=left, color=C[k], edgecolor=WHITE, linewidth=0.8, height=0.62, label=names[k],
                hatch="////" if k == "type1" else None)
        for yi, li, wi in zip(y, left, w):
            if wi >= 0.08:
                ax.text(li + wi / 2, yi, f"{wi * 100:.0f}", ha="center", va="center", fontsize=6.5,
                        color=WHITE if k == "collision" else INK)
        left += w
    ax.set_yticks(y, labels if ylabels else [""] * len(labels))
    ax.set_xlim(0, 1)
    ax.set_xticks([0, .25, .5, .75, 1], ["0", "25", "50", "75", "100 %"])
    ax.set_title(title, loc="left")
    ax.tick_params(axis="y", length=0)


def fig_dwa():
    tags = [("dwa_test_off", "frozen, filter off"), ("dwa_test_on", "frozen, filter on"),
            ("dwa_margin_0p35_test_on", "margin 0.35 m, filter on"), ("dwa_margin_0p45_test_on", "margin 0.45 m, filter on")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.75), sharey=True)
    for i, (ax, stage) in enumerate(zip(axes, ("beginner", "intermediate", "expert"))):
        comps = [comp2(pd.read_csv(R2 / t / "episodes.csv").query("stage == @stage")) for t, _ in tags]
        stacked(ax, [lab for _, lab in tags], comps, f"{stage}", ylabels=(i == 0))
    h, lab = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, bbox_to_anchor=(0.55, -0.1))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "dwa_filter")


# ------------------------------------------------------------------ stall mechanisms from replays (new)
def replay_baseline(agent_dir, seed, ep_seed):
    from safenav.agents.policy import PPOPolicy
    from safenav.config import get_stage, load_config
    from safenav.factory import make_env
    config = load_config(ROOT / "configs" / "default_config.yaml", overrides={"env.goal_sampling": "rejection"})
    env = make_env(config, task=get_stage(config, "expert"), safety_filter=True)
    policy = PPOPolicy.from_checkpoint(ROOT / "results" / "checkpoints" / agent_dir / f"seed_{seed}.pt", deterministic=True)
    obs, info = env.reset(seed=ep_seed)
    rows, term, trunc = [], False, False
    while not (term or trunc):
        a = policy.act(obs)
        obs, _, term, trunc, info = env.step(a)
        rows.append((float(info["nominal_action"][0]), float(info["speed_limit"]), float(info["safe_action"][0])))
    base = env.unwrapped
    traj = np.asarray(base.trajectory)
    obst = base.obstacle_map.obstacles
    h = np.array([min(np.hypot(p[0] - o.x, p[1] - o.y) - o.radius - 0.6 for o in obst) for p in traj])
    return traj, np.asarray(rows), obst, base.goal_pos.copy(), h, info


def fig_stall_mechanisms():
    df = pd.read_csv(R3 / "episodes.csv")
    b = df[(df.method == "baseline") & (df.train_seed == 0)]
    pick = []
    for agent, cl in (("unfiltered", "filter-blocked"), ("filtered", "self-stop")):
        g = b[(b.agent == agent) & (b["class"] == cl)].sort_values("episode_seed")
        r = g.iloc[0]
        pick.append((agent, cl, int(r.episode_seed), int(r.steps)))
    fig = plt.figure(figsize=(7.0, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.45, 1.0], hspace=0.28, wspace=0.18)
    titles = {"filter-blocked": "(a) filter-blocked stall\n(agent trained without the filter)",
              "self-stop": "(b) self-stop\n(agent trained with the filter)"}
    base_seed = int(df.episode_seed.min())
    for col, (agent, cl, ep, steps) in enumerate(pick):
        traj, rows, obst, goal, h, info = replay_baseline(agent, 0, ep)
        assert len(rows) == steps, ("replay length differs from the committed episode", agent, ep, len(rows), steps)
        ax = fig.add_subplot(gs[0, col])
        for o in obst:
            ax.add_patch(plt.Circle((o.x, o.y), o.radius, color="#c9c8c3", zorder=1))
            ax.add_patch(plt.Circle((o.x, o.y), o.radius + 0.6, fill=False, linestyle=":", linewidth=0.6, color=MUTED))
        ax.plot(traj[:, 0], traj[:, 1], color=INK, linewidth=1.0)
        ax.plot(*traj[0], "o", color=INK, markersize=3)
        ax.plot(*traj[-1], "x", color=C["type1"] if cl == "filter-blocked" else C["type2"], markersize=6, markeredgewidth=1.6, zorder=5)
        ax.add_patch(plt.Circle(goal, 0.5, fill=False, color=C["success"], linewidth=1.2))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(titles[cl] + f"; final $h$ = {h[-1]:.3f} m", loc="left", fontsize=7)
        if col == 1:
            ax.legend([plt.Line2D([], [], color=C["success"], linewidth=1.2), plt.Line2D([], [], color=MUTED, linestyle=":"),
                       plt.Line2D([], [], color=INK, marker="o", linestyle="none", markersize=3),
                       plt.Line2D([], [], color=INK, marker="x", linestyle="none", markersize=5)],
                      ["goal region", "keep-out boundary", "start", "end (timeout)"], loc="center left", frameon=False,
                      fontsize=6.5, bbox_to_anchor=(1.0, 0.5))
        ax2 = fig.add_subplot(gs[1, col])
        t = np.arange(1, len(rows) + 1) * 0.1
        ax2.plot(t, np.clip(rows[:, 0], 0, 1), color=MUTED, linewidth=1.0, label="policy command $v$")
        ax2.plot(t, rows[:, 1], color=C["type1"], linewidth=1.0, linestyle="--", label="filter limit $\\bar v$")
        ax2.plot(t, rows[:, 2], color=C["success"], linewidth=1.2, label="executed speed")
        ax2.set_ylim(-0.03, 1.08)
        ax2.set_xlim(0, t[-1])
        ax2.set_xlabel("time (s)")
        if col == 0:
            ax2.set_ylabel("speed (m/s)")
            ax2.legend(frameon=False, fontsize=6.5, loc="center right")
        grid(ax2, "y")
        last = slice(-100, None)
        LOG[f"mech_{cl}"] = {"agent": agent, "episode_seed": ep, "steps": steps, "final_h": float(h[-1]),
                             "median_cmd_last100": float(np.median(np.clip(rows[last, 0], 0, 1))),
                             "median_limit_last100": float(np.median(rows[last, 1])),
                             "median_exec_last100": float(np.median(rows[last, 2]))}
    save(fig, "stall_mechanisms")


# ------------------------------------------------------------------ effects with CIs (new)
def fig_effects():
    s3 = json.loads((R3 / "summary.json").read_text())["primary"]
    s4 = json.loads((R4 / "summary.json").read_text())["R"]["primary"]
    rows = [("round 3: expert, exact map (500 sc.)",
             lambda m, t: s3[f"C_minus_baseline_{m}_{t}"])]
    names = [("intermediate", "round 4: intermediate stage"), ("dense", "round 4: dense (15–25 obstacles)"),
             ("heading", "round 4: random initial heading"), ("localisation_error", "round 4: position noise"),
             ("sensed_map", "round 4: sensor-built map"), ("map_error", "round 4: wrong map")]
    rows += [(lab, (lambda k: (lambda m, t: s4[f"{k}|{m}|{t}"]))(k)) for k, lab in names]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, (metric, title, col) in zip(axes, (("deadlock", "(a) total deadlock: C − baseline", C["type1"]),
                                               ("success", "(b) success: C − baseline", C["success"]))):
        for yi, (lab, get) in zip(y, rows):
            for off, t, mk in ((0.14, "with_filter", "o"), (-0.14, "without_filter", "s")):
                r = get(metric, t)
                d, (lo, hi) = 100 * r["difference"], (100 * r["ci95"][0], 100 * r["ci95"][1])
                ax.plot([lo, hi], [yi + off, yi + off], color=col, linewidth=2.0, solid_capstyle="round", alpha=0.85)
                ax.plot(d, yi + off, mk, color=INK, markersize=3.6, markeredgecolor=WHITE, markeredgewidth=0.6, zorder=3)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_title(title, loc="left")
        ax.set_xlabel("difference (percentage points)")
        grid(ax)
        ax.tick_params(axis="y", length=0)
    axes[0].set_xlim(-75, 5)
    axes[1].set_xlim(-5, 60)
    axes[0].set_yticks(y, [r[0] for r in rows])
    fig.legend([plt.Line2D([], [], marker="o", color=INK, linestyle="none", markersize=3.6),
                plt.Line2D([], [], marker="s", color=INK, linestyle="none", markersize=3.6)],
               ["agents trained with the filter", "agents trained without the filter"], frameon=False,
               loc="lower center", ncol=2, fontsize=6.5, bbox_to_anchor=(0.6, -0.03))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "effects_forest")


# ------------------------------------------------------------------ latency, wall vs CPU (new)
def fig_latency():
    c = pd.read_csv(R4 / "latency" / "calls.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    stats = {}
    for ax, col, title in zip(axes, ("wall_ms", "cpu_ms"), ("(a) wall-clock time per planner call", "(b) thread CPU time per planner call")):
        for pl, color, ls in (("reference", C["type1"], "--"), ("fast", C["success"], "-")):
            x = np.sort(c[c.planner == pl][col].to_numpy())
            yv = 1 - np.arange(1, len(x) + 1) / len(x)
            p50, p99, mx = np.percentile(x, 50), np.percentile(x, 99), x.max()
            stats[(pl, col)] = (p50, p99, mx)
            ax.step(x, yv, where="post", color=color, linewidth=1.3, linestyle=ls,
                    label=f"{pl}: P50 {p50:.1f}, P99 {p99:.1f}, max {mx:.0f} ms")
            ax.plot([p99], [0.01], "o", color=color, markersize=3.5, zorder=4)
        ax.axvline(100, color=MUTED, linestyle=":", linewidth=0.9)
        ax.text(108, 0.25, "100 ms\ntarget", fontsize=6.5, color=MUTED)
        ax.axhline(0.01, color=GRID, linewidth=0.8)
        ax.text(1.05, 0.0125, "1 %", fontsize=6, color=MUTED)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1, 600)
        ax.set_ylim(2e-5, 1.2)
        ax.set_xlabel("latency (ms, log scale)")
        ax.set_title(title, loc="left")
        ax.legend(frameon=False, loc="lower left", fontsize=6.3)
        grid(ax, "both")
    axes[0].set_ylabel("share of calls slower (log scale)")
    fig.tight_layout()
    save(fig, "latency")
    LOG["latency"] = {f"{k[0]}|{k[1]}": [round(v, 2) for v in vals] for k, vals in stats.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("e3_outcomes", "e1a_seeds", "e4_seeds", "r3_outcomes", "r3_trajectories", "r4_robustness",
                 "r4_fairness", "r4_timeouts"):
        shutil.copy2(SRC_FIG / f"{name}.pdf", OUT / f"{name}.pdf")
    fig_cbf_geometry()
    fig_taxonomy_and_geometry()
    fig_paired()
    fig_dwa()
    fig_effects()
    fig_latency()
    fig_stall_mechanisms()
    (HERE / "figures" / "figure_log.json").write_text(json.dumps(LOG, indent=1, default=str))
    print(json.dumps(LOG, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
