"""
effect_sizes_shift.py — effect sizes for the primary and key secondary contrasts of the shift experiment. Descriptive.

    python experiments/distribution_shift/effect_sizes_shift.py [results directory, default full_v2]

Cohen's h for the two pooled rates (not defined for a difference of differences), and a standardised difference over the
five TRAINING SEEDS, never over episodes: d_z (mean / SD of the per-seed differences) when both sides use the same agents
or one side has no seeds, Hedges' g when the agents differ. With five seeds that agree closely these values become very
large; they say how consistent the seeds are, not how big the effect is in practice. The differences in points say that.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze_shift import NAMES, Data   # noqa: E402

CELL = {v: k for k, v in NAMES.items()}


def h(p, q):
    return 2 * np.arcsin(np.sqrt(p)) - 2 * np.arcsin(np.sqrt(q))


def main():
    res = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "full_v2"
    x, rows = Data(res / "episodes.csv"), []
    for fam in ("primary", "key_secondary"):
        for name, v in json.loads((res / f"analysis/{fam}_family.json").read_text(encoding="utf-8")).items():
            ps = [np.array(q) for q in v.get("per_seed", [])]
            g = dz = ch = None
            if len(ps) == 1:
                q = ps[0] + (v["difference"] - ps[0].mean())          # adds the constant of the side without seeds
                dz = q.mean() / q.std(ddof=1) if q.std(ddof=1) > 0 else None
            elif len(ps) == 2:
                a, b = ps[0], -ps[1]
                s = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
                g = (a.mean() - b.mean()) / s * (1 - 3 / (4 * (len(a) + len(b)) - 9)) if s > 0 else None
            if not name.startswith("H2"):
                if name.startswith("H1"):
                    m, a, b, ca, cb = "success", "SafeNav-RL", "PPO + filter", name[3], name[3]
                elif name.endswith(" - A"):
                    m, a, t = name.split(", ")
                    b, ca, cb = a, t[0], "A"
                else:
                    m, t, ca = name.split(", ")
                    a, b = t.split(" - ")
                    cb = ca
                pa, pb = x.m(CELL[a], ca, m).mean(), x.m(CELL[b], cb, m).mean()
                assert abs(100 * (pa - pb) - v["difference"]) < 1e-6, name
                ch = h(pa, pb)
            rows.append({"family": fam, "contrast": name, "difference": v["difference"], "lo": v["ci95"][0], "hi": v["ci95"][1], "p": v["p"], "p_holm": v["p_holm"], "claim": v["claim"],
                         "cohens_h": ch, "seed_dz": dz, "seed_hedges_g": g})
    t = pd.DataFrame(rows).round(4)
    t.to_csv(res / "analysis/effect_sizes.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 75)
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
