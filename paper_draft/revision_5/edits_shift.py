r"""Edits of revision 5 that describe the layout-shift experiment. Applied by build_revision5.py after edits_static.py."""
from edits_static import M, S, apply

E = [
 # ---------------------------------------------------------------- abstract, introduction
 (M, "abstract", "but the robot may then stall before reaching its goal. We study", "but the robot may stall. We study"),
 (M, "abstract", "about 14\\,\\% of episodes still timed out while moving.", "about 14\\,\\% of episodes timed out while moving."),
 (M, "abstract", "in scenarios that a geometric oracle confirmed solvable, reveals", "in scenarios confirmed solvable by a geometric oracle, reveals"),
 (M, "abstract", "The result held on new scenarios, with position noise and a sensor-built map; a wrong map restored about 20\\,\\% deadlock, and the planner alone, given the exact map, was more successful (95\\,\\% against 85--86\\,\\%). All results are from simulation.",
     "The result held with position noise and a sensor-built map; a wrong map restored about 20\\,\\% deadlock. In two layout types outside the training distribution, recovery added 39--41 points over the filter alone, but success fell to 63\\,\\% and 74\\,\\%. The planner alone, given the exact map, was more successful throughout. All results are from simulation."),
 (M, "introduction", "We test such a layer in two pre-specified rounds, and we compare it",
     "We test such a layer in three pre-specified rounds, the last of them in layouts that the training generator cannot produce, and we compare it"),
 (M, "contributions", "(Sections~\\ref{sec:method}, \\ref{sec:recovery} and \\ref{sec:r4}). With the filter unchanged, supplying multi-step manoeuvres at stalls removed almost all deadlock in two pre-specified rounds, without collisions.",
     "(Sections~\\ref{sec:method}, \\ref{sec:recovery}, \\ref{sec:r4} and \\ref{sec:shift}). With the filter unchanged, supplying multi-step manoeuvres at stalls removed almost all deadlock in three pre-specified rounds, without collisions. The gain over the filter alone stayed large in two layout types outside the training distribution, although success itself fell."),
 # ---------------------------------------------------------------- design
 (M, "design", "The study ran in four rounds (Table~\\ref{tab:design}).", "The study ran in five rounds (Table~\\ref{tab:design})."),
 (M, "design", "the round-1 protocol was pushed only together with its results.",
     "the round-1 protocol was pushed only together with its results. The protocol of round 5 was committed on the author's computer before the run, but it was not public before its results existed."),
 (M, "design table", "4 & Timeout analysis of round 3 & 700 replays & exploratory & \\ref{sec:r4} \\\\\n",
     "4 & Timeout analysis of round 3 & 700 replays & exploratory & \\ref{sec:r4} \\\\\n5 & Two layout shifts outside the training distribution & 300 per condition ($1.1\\cdot10^7$) & confirmatory & \\ref{sec:shift} \\\\\n"),
 (M, "design", "\\paragraph{Heading escape.} As a test-time intervention,",
     "\\paragraph{Layout shifts.} Round 5 uses 300 base scenarios (seeds from $1.1\\cdot10^7$). Each has one start, heading and goal, and three obstacle layouts:\n"
     "\\begin{itemize}\n"
     "  \\item \\emph{Reference}: the corrected generator, expert stage; 6--13 obstacles placed (mean 9.3), at least 1.0\\,m apart.\n"
     "  \\item \\emph{Moderate shift}: the same generator with more obstacles requested and a required gap of 0.8\\,m; 10--16 placed (mean 13.3), with a smallest gap of 0.80--0.95\\,m.\n"
     "  \\item \\emph{Severe shift}: a wall of overlapping discs across the workspace, perpendicular to the start--goal line, with one doorway, plus 3--6 requested free obstacles. The doorway is 1.50, 1.65 or 1.80\\,m wide, and its distance from the straight line falls in the lower, middle or upper third of the possible range: nine balanced combinations.\n"
     "\\end{itemize}\n"
     "The training generator rejects any obstacle closer than 1.0\\,m to another one, so it cannot produce a layout of either shift. A base scenario was accepted only if the grid oracle found a margin-keeping path in all three layouts; 300 of 485 seeds were accepted. No policy took part in this selection, and all scenarios were stored with their hashes before the run. No agent was trained or tuned, and no checkpoint was selected, on them.\n\n"
     "\\paragraph{Heading escape.} As a test-time intervention,"),
 (M, "statistics", "or jointly when the same agents run under both conditions (rounds 3 and 4). Intervals are 95\\,\\% percentile",
     "or jointly when the same agents run under both conditions (rounds 3--5). In round 5 scenarios are resampled jointly over methods and layouts. Intervals are 95\\,\\% percentile"),
 (M, "statistics", "E1a (2 tests), E4 (2), round 3 (4) and round 4 (24). Secondary and exploratory contrasts are unadjusted and labelled;",
     "E1a (2 tests), E4 (2), round 3 (4), round 4 (24) and round 5 (4). Round 5 also has a pre-specified family of 50 secondary tests with its own Holm adjustment. All other secondary and exploratory contrasts are unadjusted and labelled;"),
 (M, "statistics", "  \\item \\textbf{Deterministic baselines} use Wilson intervals",
     "  \\item \\textbf{Reading rule of round 5.} A contrast is called resolved only if its Holm-adjusted $p$ is below 0.05 and the 95\\,\\% $t$-interval over the five training seeds also excludes zero. ``Not resolved'' is never read as ``equal''.\n"
     "  \\item \\textbf{Deterministic baselines} use Wilson intervals"),
 # ---------------------------------------------------------------- results
 (M, "results", "%=====================================================================\n\\section{Discussion}\\label{sec:discussion}", "@@SHIFT_SECTION@@\n%=====================================================================\n\\section{Discussion}\\label{sec:discussion}"),
 # ---------------------------------------------------------------- discussion, limitations, conclusion
 (M, "discussion", "\\paragraph{Implications for remedy design.}",
     "\\paragraph{What the layout shifts add.} The gain of recovery over the filter alone did not depend on layouts like those seen in training: it was 43.0 points in the reference layout, 40.6 in the denser one and 39.0 behind a wall with a doorway. We could not resolve a change of this gain, which is not evidence that it is constant. What did change was the level. Success of policy, filter and recovery fell by 23.5 and 12.7 points, and nearly all its failures were episodes that were still moving at the time limit. In the doorway layouts, success depended mainly on how far the doorway lies from the straight line to the goal, that is, on the length of the detour. This fits the diagnosis above: the policy supplies no detour, so every metre of it has to come from recovery manoeuvres, and these take time. The planner on its own, which plans the detour from the first step, lost less.\n\n"
     "\\paragraph{Implications for remedy design.}"),
 (M, "limitation", "  \\item \\textbf{Test-set reuse.}",
     "  \\item \\textbf{Layout shifts.} Round 5 covers two static layout types in the same workspace, with the same robot, sensors and circular obstacles. It is evidence for these two shifts, not for generalisation in general. Its scenarios had to be solvable in all three layouts, so the results do not apply to unsolvable or blocked scenes. The success rates are tied to the 400-step limit; with 800 steps they are higher (Table~\\ref{tab:shift}). Moving obstacles were left out on purpose, because neither the simulator nor the filter's guarantee covers them.\n"
     "  \\item \\textbf{Test-set reuse.}"),
 (M, "limitation", "The planner on its own, with the full map, was more successful than C (Section~\\ref{sec:r4}), so",
     "The planner on its own, with the full map, was more successful than C (Sections~\\ref{sec:r4} and~\\ref{sec:shift}), so"),
 (M, "limitation", "it is not a real-time guarantee. The classical path follower was not tuned beyond one margin.",
     "it is not a real-time guarantee. The classical path follower was not tuned beyond one margin. The planner on its own was never run with the sensed map, so we cannot say how much of its advantage comes from the exact map. Recovery without the filter was not tested: the planner's rollouts assume that the filter limits the speed."),
 (M, "conclusion", "removed almost all deadlock in two pre-specified rounds without a collision.", "removed almost all deadlock in three pre-specified rounds without a collision."),
 (M, "conclusion", "About 14\\,\\% of episodes still ran out of time, mostly because the filtered robot moved slowly.",
     "About 14\\,\\% of episodes still ran out of time, mostly because the filtered robot moved slowly. In two layout types that the training generator cannot produce, the gain over the filter alone remained at 39--41 points, but success fell to 63\\,\\% and 74\\,\\%, and the share of episodes that ran out of time rose to 36\\,\\% and 26\\,\\%."),
 # ---------------------------------------------------------------- obstacle table number
 (M, "obstacle count", "(Supplementary Table~S11)", "(Supplementary Table~S9)"),
]

SHIFT = r"""\subsection{Layouts outside the training distribution}\label{sec:shift}
The scenarios of round 4 can all be produced by the training generator. Round 5 tested two static layout shifts that cannot (Section~\ref{sec:setup}, Figure~\ref{fig:shiftscen}): a moderate one with closer obstacles and a severe one with a wall and a single doorway. The pre-specified primary question was whether the gain of C over the baseline holds there, for the agents trained without the filter. The run has 45{,}900 episodes, but the independent units are 300 scenarios and five training seeds. Table~\ref{tab:shift} and Figure~\ref{fig:shiftout} show the outcomes.

\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{shift_scenarios.pdf}
\caption{One base scenario of round 5 in its three layouts, with the baseline and C (training seed 0, agents trained without the filter). Chosen by rule: the lowest-index scenario in which the baseline deadlocks in all three layouts. Dotted circles: keep-out boundary. C times out in (a) and (b) and succeeds in (c). Source: replays of \texttt{experiments/distribution\_shift/full\_v2/episodes.csv}.}
\label{fig:shiftscen}
\end{figure}

\begin{table}[!htbp]
\centering\small
\caption{Layout shifts (round 5): rates in \% for reference / moderate / severe, 400-step limit (last column: 800 steps). 300 scenarios per layout; learned agents: five seeds, policy mean, 1{,}500 episodes per entry; planner only: 300 episodes. Margin violation: episodes with at least one step outside the filter's safe set. Source: \texttt{experiments/distribution\_shift/full\_v2/analysis/rates.csv}.}
\label{tab:shift}
\resizebox{\linewidth}{!}{%
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
Method & Success & Collision & Margin violation & Deadlock & Moving timeout & Success, 800 steps \\
\midrule
@@ROWS@@
\bottomrule
\end{tabular}}

\par\smallskip\raggedright\footnotesize ``with''/``w/o'': agents trained with/without the filter. The filter excludes collisions and margin violations under the model assumptions; none occurred in any episode with the filter.
\end{table}

\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{shift_outcomes.pdf}
\caption{Outcome composition in the three layouts of round 5 (agents trained without the filter, five seeds pooled; planner only: one run per scenario). ``PPO'': the policy alone; ``PPO + filter'': the baseline. Numbers are percentages of episodes. Source: \texttt{experiments/distribution\_shift/full\_v2/episodes.csv}.}
\label{fig:shiftout}
\end{figure}

\paragraph{Primary results.} C raised success over the baseline by 40.6 points [35.2, 46.2] in the moderate shift and by 39.0 points [33.3, 45.0] in the severe one (both Holm $p<0.001$, all five seeds with the same sign). The change of this gain relative to the reference layout was $-2.4$ points [$-9.5$, 4.8] and $-4.0$ points [$-10.7$, 2.5]; neither is resolved. Deadlock fell from 77.4\,\% to 0.7\,\% and from 64.1\,\% to 0.5\,\%. The agents trained with the filter, an exploratory comparison here, gained 44.3 [38.3, 50.7] and 40.3 points [34.9, 45.4].

\paragraph{Success fell nevertheless.} Compared with the reference layout, success of C dropped by 23.5 points [17.0, 29.7] in the moderate and by 12.7 points [6.7, 18.6] in the severe shift. In both, 98\,\% of its failures were still moving at the limit, and with 800 steps success was 80.2\,\% and 92.5\,\%. Recovery was needed in 78.7\,\% and 66.5\,\% of the episodes, against 57.5\,\% in the reference, and 92--96\,\% of its activations lowered the remaining path by at least 1\,m. Every episode without an activation succeeded.

\paragraph{Comparison with the other methods.} \emph{The planner on its own was again more successful than C}, by 24.0 points [19.3, 28.9] and 20.5 points [16.2, 25.0]; it uses the exact map at every step. With the sensed map instead of the exact one, the success of C changed by at most 0.6 points in any layout (not resolved). The policy without the filter had a higher success rate than C in the reference and in the moderate shift (93.8\,\% and 84.0\,\%) and a lower one in the severe shift (70.6\,\%). It violated the safety margin in 41--68\,\% of its episodes, and its collisions rose from 0.9\,\% to 5.6\,\% and 6.6\,\%. These comparisons with C have no pre-specified test. Adding the filter removed the collisions and cost 61.6 and 35.8 points of success.

\paragraph{What makes a doorway hard (exploratory).} Behind the wall, the position of the doorway mattered more than its width. From the lower to the upper third of its distance from the straight line, success of C fell by 49.0 points [39.0, 58.6], that of the baseline by 66.3 points [56.2, 75.6] and that of the planner alone by 11.1 points [4.9, 18.1]. A doorway of 1.80\,m instead of 1.50\,m raised success of C by 14.0 points [2.0, 25.1]. Supplementary Section~S13 gives all tests, the rates per seed and the failure analysis.
"""


def rows(name):
    from pathlib import Path
    import pandas as pd
    res = Path(__file__).resolve().parents[2] / "experiments/distribution_shift" / name
    d = pd.read_csv(res / "analysis/rates.csv").set_index(["cell", "condition"])
    out = []
    for c, n in (("U:off", "policy w/o, no filter"), ("L:off", "PPO-Lagrangian, no filter"), ("U:on", "policy w/o + filter (baseline)"), ("U:rec", "policy w/o + filter + C"),
                 ("U:rec_sensed", "\\quad same, sensed map"), ("F:on", "policy with + filter (baseline)"), ("F:rec", "policy with + filter + C"), ("map:planner_only", "planner only (with the filter)")):
        f = c.split(":")[1] != "off"
        cells = []
        for m in ("success", "collision", "margin_violation", "deadlock", "moving_timeout", "success_800"):
            v = [d.loc[(c, k), m] for k in "ABC"]
            cells.append("0" if f and m in ("collision", "margin_violation") and max(v) == 0 else " / ".join(f"{x:.1f}" for x in v))
        out.append(f"{n} & " + " & ".join(cells) + " \\\\")
    return "\n".join(out)
