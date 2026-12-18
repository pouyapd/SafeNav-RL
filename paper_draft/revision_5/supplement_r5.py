r"""New supplementary sections of revision 5, generated from stored results: S11 obstacle counts, S12 PPO-Lagrangian, S13 layout shifts."""
import json
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parents[2] / "experiments"
SHIFT_NAMES = [("U:off", "policy w/o, no filter"), ("L:off", "PPO-Lagrangian, no filter"), ("U:on", "policy w/o + filter"), ("U:rec", "policy w/o + filter + C"), ("U:rec_sensed", "\\quad same, sensed map"),
               ("F:on", "policy with + filter"), ("F:rec", "policy with + filter + C"), ("L:on", "PPO-Lagrangian + filter"), ("L:rec", "PPO-Lagrangian + filter + C"), ("Lfinal:off", "PPO-Lagrangian, last checkpoint")]


def num(x, d=1):
    s = f"{x:+.{d}f}"
    return "0.0" if float(s) == 0 else ("$" + s + "$" if s[0] == "-" else "$+$" + s[1:])


def ci(lo, hi, d=1):
    f = lambda v: f"${v:.{d}f}$" if round(v, d) < 0 else f"{abs(v):.{d}f}"   # noqa: E731
    return f"[{f(lo)}, {f(hi)}]"


def pv(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def obstacles():
    t = pd.read_csv(EXP / "revision5_audits/obstacle_counts/summary.csv")
    keep = t[t["set"].str.contains("expert|dense|heading")]
    rows = "\n".join(f"{r.set.replace('E3-dense (round 2, exploratory)', 'E3 dense (round 2, exploratory)')} & {r.scenarios} & {r.requested_min}--{r.requested_max} ({r.requested_mean:.1f}) & {r.placed_min}--{r.placed_max} ({r.placed_mean:.1f}) \\\\" for r in keep.itertuples())
    man = json.loads((EXP / "distribution_shift/full/manifest.json").read_text(encoding="utf-8"))["scenarios"]
    for k, n in (("A", "Round 5, reference"), ("B", "Round 5, moderate shift"), ("C", "Round 5, severe shift (wall discs included)")):
        c = [len(s[k]["obstacles"]) for s in man]
        rows += f"\n{n} & {len(c)} & {dict(A='8--15', B='14--18', C='wall + 3--6')[k]} & {min(c)}--{max(c)} ({sum(c) / len(c):.1f}) \\\\"
    return r"""
%=====================================================================
\section{Obstacle counts: requested and placed}
%=====================================================================
The generator skips an obstacle when 200 random positions do not satisfy its distance rules (1.0\,m to other obstacles and to the walls, 1.5\,m to start and goal). The number of obstacles placed is therefore lower than the number requested. An earlier version of this manuscript described the dense sets by the requested number, 15--25. Table~\ref{tab:obst} gives both numbers; every scenario was rebuilt from its seed for this count, and the rebuilt scenarios agree with the stored episode data. The results are unaffected, but ``dense'' means about one obstacle more than in the expert set. One scenario of the dense set of round 4 (seed 4420198) has no margin-keeping path; its 20 episodes are timeouts for both methods and remain in the data.

\begin{table}[H]
\centering\small
\caption{Obstacles requested and placed: range (mean) per scenario set. Source: \texttt{experiments/revision5\_audits/obstacle\_counts/}.}
\label{tab:obst}
\begin{tabular}{@{}lccc@{}}
\toprule
Scenario set & Scenarios & Requested & Placed \\
\midrule
""" + rows + r"""
\bottomrule
\end{tabular}
\end{table}
"""


def lagrangian(v2):
    """Tables of S12; v2: folder of the corrected version."""
    v1 = EXP / "ppo_lagrangian"
    out = {}
    p = {k: json.loads((r / "results/analysis/primary.json").read_text()) for k, r in (("v1", v1), ("v2", v2))}
    lab = {"P1": "collision, no filter", "P2": "margin violation, no filter", "P3": "success, no filter", "P4": "deadlock, with filter", "P5": "deadlock, with filter"}
    ref = {"L - U": "PPO w/o filter in training", "L - F": "PPO with filter in training"}
    rows = []
    for k in lab:
        a, b = p["v2"][k], p["v1"][k]
        rows.append(f"{lab[k]} & {ref[a['contrast']]} & {a['mean_candidate']:.1f} & {a['mean_reference']:.1f} & {num(a['difference'])} {ci(*a['ci95'])} & {pv(a['p_holm'])} & {num(b['difference'])} {ci(*b['ci95'])} \\\\")
    out["primary"] = "\n".join(rows)
    rows = []
    r = {k: pd.read_csv(q / "results/analysis/rates.csv") for k, q in (("v1", v1), ("v2", v2))}
    for st, sn, fi, fn in (("S1", "Test set", "off", "no filter"), ("S1", "Test set", "on", "filter"), ("S1", "Test set", "recovery", "filter + C"), ("S2", "Fresh set", "off", "no filter"), ("S2", "Fresh set", "on", "filter")):
        for k, ag, n in (("v2", "L", "PPO-Lagrangian"), ("v1", "L", "\\quad superseded version"), ("v2", "U", "PPO w/o"), ("v2", "F", "PPO with")):
            q = r[k]
            q = q[(q.set == st) & (q.agent == ag) & (q["filter"] == fi) & (q.stage == "expert")].iloc[0]
            rows.append(f"{sn}, {fn} & {n} & {q.success:.1f} & {q.collision:.1f} & {q.episode_has_cost:.1f} & {q.filter_blocked:.1f} & {q.self_stop:.1f} & {q.moving_timeout:.1f} \\\\")
        rows.append("\\addlinespace")
    out["outcomes"] = "\n".join(rows[:-1])
    f = v2 / "results/comparison_v1_v2/training.csv"
    if f.is_file():
        t = pd.read_csv(f)
        out["training"] = "\n".join(f"{'corrected' if r_.version == 'version 2' else 'superseded'} & {r_.seed} & {r_.selected_step:,} & {100 * r_.val_success_selected:.0f} & {100 * r_.val_success_last:.0f} & {r_.lambda_selected:.2f} & {r_.lambda_last:.2f} & {r_.ep_cost_last_quarter:.2f} \\\\".replace(",", "{,}", 1)
                                    for r_ in t.sort_values("version", ascending=False).itertuples())
    return out


def shift_tables(res):
    a = res / "analysis"
    s = pd.read_csv(a / "per_seed.csv").set_index(["cell", "condition", "train_seed"])
    rows = []
    for c, n in SHIFT_NAMES:
        for m, mn in (("r_success", "success"), ("r_deadlock", "deadlock")):
            rows.append(f"{n if mn == 'success' else ''} & {mn} & " + " & ".join(" / ".join(f"{100 * s.loc[(c, k, i), m]:.0f}" for i in range(5)) for k in "ABC") + " \\\\")
    tests = []
    e = pd.read_csv(a / "effect_sizes.csv")
    short = {"SafeNav-RL": "C", "PPO + filter": "baseline", "PPO+filter": "baseline", "Planner only": "planner only"}
    for r in e.itertuples():
        n = r.contrast
        if n.startswith("H1"):
            n = f"success, C $-$ baseline, {'moderate' if n[3] == 'B' else 'severe'}"
        elif n.startswith("H2"):
            n = f"change of that gain, {'moderate' if n[3] == 'B' else 'severe'} $-$ reference"
        else:
            for k, v in short.items():
                n = n.replace(k, v)
            n = n.replace("margin_violation", "margin violation")
            n = n.replace(", B - A", ", moderate $-$ reference").replace(", C - A", ", severe $-$ reference").replace(" - ", " $-$ ")
            n = n[:-3] + {", B": ", moderate", ", C": ", severe"}[n[-3:]] if n[-3:] in (", B", ", C") else n
        h = "" if pd.isna(r.cohens_h) else num(r.cohens_h, 2)
        claim = {"resolved": "yes", "not resolved": "no", "resolved by bootstrap only": "bootstrap only"}[r.claim]
        if r.Index == 4:
            tests.append("\\midrule\n\\multicolumn{5}{@{}l}{\\emph{Key secondary family (50 tests)}} \\\\")
        tests.append(f"{n} & {num(r.difference)} {ci(r.lo, r.hi)} & {h} & {pv(r.p_holm)} & {claim} \\\\")
    f = pd.read_csv(a / "failures/remaining_failures_with_recovery.csv").set_index(["cell", "condition"])
    g = pd.read_csv(a / "failures/recovery.csv").set_index(["cell", "condition"])
    rec = []
    for c, n in (("U:rec", "policy w/o + filter + C"), ("U:rec_sensed", "\\quad same, sensed map"), ("F:rec", "policy with + filter + C"), ("L:rec", "PPO-Lagrangian + filter + C")):
        tri = lambda q, col, k=100: " / ".join(f"{k * q.loc[(c, z), col]:.1f}" for z in "ABC")   # noqa: E731
        act = " / ".join(f"{g.loc[(c, z), 'activations'] / g.loc[(c, z), 'episodes']:.2f}" for z in "ABC")
        rec.append(f"{n} & {tri(g, 'with_activation')} & {act} & {tri(g, 'recovery_success')} & {tri(g, 'success_if_active')} & {tri(f, 'moving')} & {tri(f, 'success_by_800')} \\\\")
    return {"seeds": "\n".join(rows), "tests": "\n".join(tests), "recovery": "\n".join(rec)}


def shift(res):
    t = shift_tables(res)
    return r"""
%=====================================================================
\section{Layout shifts (round 5): tests, seeds and failures}\label{sec:s13}
%=====================================================================
This section completes Section~7.14 of the main text. Protocol and manifest: \path{experiments/distribution_shift/}. The scenarios, methods, tests and code were fixed before the run. One amendment followed, written before any outcome was seen: the PPO-Lagrangian cells were repeated with the corrected agents of Section~S12. The primary family contains no PPO-Lagrangian agent and is the same in both analyses.

\begin{table}[H]
\centering\small
\caption{Success and deadlock for training seeds 0 / 1 / 2 / 3 / 4, in \% of 300 scenarios each. ``w/o'' and ``with'': trained without or with the filter. Source: \texttt{full\_v2/analysis/per\_seed.csv}.}
\label{tab:shiftseeds}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}llccc@{}}
\toprule
Method & Outcome & Reference & Moderate & Severe \\
\midrule
""" + t["seeds"] + r"""
\bottomrule
\end{tabular}}
\end{table}

{\small\setlength{\LTcapwidth}{\linewidth}
\begin{longtable}{@{}p{6.6cm}cccc@{}}
\caption{All pre-specified tests of round 5. Differences in percentage points with 95\,\% paired hierarchical bootstrap intervals; Holm-adjusted $p$ within each family; $h$: Cohen's $h$ for the two rates (not defined for a difference of differences). Resolved: Holm $p<0.05$ and the 95\,\% $t$-interval over the five training seeds excludes zero. ``Baseline'' is policy plus filter, C adds recovery; both use the agents trained without the filter. Source: \texttt{full\_v2/analysis/effect\_sizes.csv}, which also gives seed-level effect sizes.}\label{tab:shifttests}\\
\toprule
Contrast & Difference [95\,\% CI] & $h$ & Holm $p$ & Resolved \\
\midrule
\endfirsthead
\toprule
Contrast & Difference [95\,\% CI] & $h$ & Holm $p$ & Resolved \\
\midrule
\endhead
\bottomrule
\endfoot
\multicolumn{5}{@{}l}{\emph{Primary family (4 tests)}} \\
""" + t["tests"] + r"""
\end{longtable}}

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{shift_seeds.pdf}
\caption{Success and deadlock in the three layouts. Small markers: training seeds; large markers: their mean; planner only: one run per scenario. Source: \texttt{full\_v2/episodes.csv}.}
\label{fig:shiftseeds}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{shift_outcomes_other.pdf}
\caption{Outcome composition of the exploratory cells of round 5 (F: agents trained with the filter; L: PPO-Lagrangian). Source: \texttt{full\_v2/episodes.csv}.}
\label{fig:shiftother}
\end{figure}

\begin{table}[H]
\centering\small
\caption{Activity of the recovery layer and the failures that remain (exploratory), for reference / moderate / severe. Progress: activations that lowered the true remaining path by at least 1\,m. The last two columns refer to failed episodes. Source: \texttt{full\_v2/analysis/failures/}.}
\label{tab:shiftrec}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lcccccc@{}}
\toprule
 & Episodes with & Activations & Activations with & Success if & Failures still & Failures solved \\
Method & activation (\%) & per episode & progress (\%) & activated (\%) & moving (\%) & by step 800 (\%) \\
\midrule
""" + t["recovery"] + r"""
\bottomrule
\end{tabular}}
\end{table}

\paragraph{Where the robot stops without recovery (exploratory).} Behind the filter, agents trained without it deadlocked in 60.7, 79.2 and 67.2\,\% of the episodes in which the straight line from start to goal is blocked, and in 4.2, 2.9 and 1.4\,\% of those in which it is free (reference, moderate, severe; only 24, 7 and 14 of the 300 scenarios have a free line). When the shortest margin-keeping path was more than 10\,\% longer than the straight line, deadlock was 95.8, 97.3 and 91.0\,\%. In the severe shift, 4\,\% of the filter-blocked robots had passed the wall.

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{shift_doorway.pdf}
\caption{Severe shift: success (\%) by doorway width and by the distance of the doorway from the straight line to the goal (thirds of the possible range); 33 or 34 scenarios per cell. Agents trained without the filter, five seeds. Exploratory. Source: \texttt{full\_v2/analysis/failures/doorway.csv}.}
\label{fig:shiftdoor}
\end{figure}
"""


if __name__ == "__main__":
    import sys
    print(obstacles()[-1600:])
    print(shift(EXP / "distribution_shift" / sys.argv[1])[:9000])
    for k, v in lagrangian(EXP / sys.argv[2]).items():
        print(k, "\n", v)
