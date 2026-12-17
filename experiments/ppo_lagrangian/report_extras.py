"""
report_extras.py — descriptive additions for the results report, written AFTER the pre-specified analysis was seen.
Not part of PROTOCOL.md; no tests. Reads only existing files.

  results/post_hoc/training_exposure.csv   per run: episodes, collisions during training, selected checkpoint step, validation
  results/post_hoc/outcomes_S1_clear.*     the outcomes figure of analyze.py with the legend outside the bars
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "results" / "post_hoc"
OUT.mkdir(parents=True, exist_ok=True)

rows = []
for agent, logs, ck in [
        ("L", lambda s: HERE / "runs" / f"seed_{s}", lambda s: HERE / "runs" / f"seed_{s}" / "checkpoints" / "best.pt"),
        ("U", lambda s: ROOT / "results/training_logs/unfiltered" / f"seed_{s}", lambda s: ROOT / f"results/checkpoints/unfiltered/seed_{s}.pt"),
        ("F", lambda s: ROOT / "results/training_logs/filtered" / f"seed_{s}", lambda s: ROOT / f"results/checkpoints/filtered/seed_{s}.pt")]:
    for s in range(5):
        d = logs(s)
        v = pd.read_csv(d / "validation.csv")
        row = {"agent": agent, "seed": s, "selected_step": torch.load(ck(s), map_location="cpu", weights_only=False)["timestep"],
               "val_success_max": v.success_rate.max(), "val_success_last": v.success_rate.iloc[-1],
               "val_collision_last": v.collision_rate.iloc[-1] if "collision_rate" in v else np.nan}
        if (d / "episodes.csv").is_file():
            e = pd.read_csv(d / "episodes.csv")
            col = next((c for c in ("collision", "collided") if c in e), None)
            row["episodes"] = len(e)
            row["training_collisions"] = int(e[col].astype(float).sum()) if col else int((e.outcome == "collision").sum())
        rows.append(row)
t = pd.DataFrame(rows)
t.to_csv(OUT / "training_exposure.csv", index=False)
print(t.round(3).to_string())

s1 = pd.read_csv(HERE / "results/eval_S1/episodes.csv")
s1["class"] = s1["class"].fillna("")
colors = {"success": "#2a78d6", "collision": "#d62a2a", "filter-blocked": "#eb6834", "self-stop": "#1baf7a",
          "other stall": "#9a9a9a", "moving": "#eda100"}
combos = [(a, f) for f in ("off", "on", "recovery") for a in ("L", "U", "F")]
fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), sharey=True)
for ax, stage in zip(axes, ["beginner", "intermediate", "expert"]):
    y, left = np.arange(len(combos))[::-1], np.zeros(len(combos))
    for k, col in colors.items():
        w = np.array([((g.outcome == k) if k in ("success", "collision") else (g.outcome == "timeout") & (g["class"] == k)).mean()
                      for g in (s1[(s1.agent == a) & (s1["filter"] == f) & (s1.stage == stage)] for a, f in combos)])
        ax.barh(y, w, left=left, color=col, height=0.62, label=k if k in ("success", "collision") else f"timeout: {k}")
        for yi, li, wi in zip(y, left, w):
            if wi >= 0.05:
                ax.text(li + wi / 2, yi, f"{100 * wi:.0f}", ha="center", va="center", fontsize=7, color="white")
        left += w
    ax.set_yticks(y, [f"{a}, {f}" for a, f in combos], fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_title(f"S1, {stage}", fontsize=9)
    ax.set_xlabel("share of episodes", fontsize=8)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=6, fontsize=8, loc="lower center", frameon=False)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT / "outcomes_S1_clear.pdf")
fig.savefig(OUT / "outcomes_S1_clear.png", dpi=150)
