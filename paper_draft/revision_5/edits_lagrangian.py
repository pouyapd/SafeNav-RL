r"""Edits of revision 5 that describe the corrected PPO-Lagrangian baseline, and supplementary section S12. Applied after the other edits."""
from edits_static import M, S
import supplement_r5 as sup

V2 = sup.EXP / "ppo_lagrangian_v2"

TABLE = r"""\begin{table}[!htbp]
\centering\small
\caption{PPO-Lagrangian against the PPO agents of this study: expert stage of the test set, 100 scenarios, five seeds (500 episodes per row), rates in \%. Margin violation: episodes with at least one step outside the filter's safe set. Source: \texttt{experiments/ppo\_lagrangian\_v2/results/analysis/rates.csv}.}
\label{tab:lag}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}llcccccc@{}}
\toprule
Test time & Agent & Success & Collision & Margin violation & Filter-blocked & Self-stop & Moving timeout \\
\midrule
@@ROWS@@
\bottomrule
\end{tabular}}
\end{table}
"""

SEC = r"""\subsection{A constrained policy instead of a filter: PPO-Lagrangian}\label{sec:lag}
A filter is one way to impose the margin; a constraint during training is another. We compared the PPO-Lagrangian agents of Section~\ref{sec:setup}, which never saw the filter, with the ten PPO agents (Table~\ref{tab:lag}).

""" + TABLE + r"""
\paragraph{Without the filter.} The constraint reduced margin violations, from 30.8\,\% to 15.2\,\% of the episodes ($-15.6$ points [$-26.4$, $-4.8$], Holm $p=0.008$), but did not remove them, and success fell from 94.6\,\% to 55.4\,\% ($-39.2$ points [$-49.2$, $-29.6$], $p<0.001$). The difference in collisions, $+4.6$ points [$-0.2$, 11.2], is not resolved. On the 500 fresh scenarios (secondary, unadjusted), success was again lower ($-36.9$ points [$-45.0$, $-28.7$]), collisions were more frequent than for PPO ($+6.6$ points [2.4, 11.3]), and the reduction in margin violations was not resolved ($-8.7$ points [$-19.5$, 1.3]).

\paragraph{Behind the filter and with recovery.} Deadlock was 52.4\,\%, which is 17.4 points [10.8, 24.6] more than for the agents trained without the filter and 14.6 points [7.6, 22.2] more than for those trained with it (both $p<0.001$). Most of it was self-stops (38.2\,\%), and these agents also stopped on their own without any filter (36.8\,\%). Recovery layer C removed all deadlock and raised success from 46.2\,\% to 88.8\,\%.

\paragraph{Training.} The multiplier never fell and ended between 6.9 and 8.3. The zero budget was not met: in the last quarter of training, the mean cost was still 0.7--1.1 steps per episode, with sampled actions. Mean validation success fell from 68\,\% at 51k steps to 50\,\% at the end. The checkpoint rule, which is the same for all agents, therefore selected early checkpoints (51k steps in four seeds, 152k in one; the PPO agents trained without the filter: 901k--1{,}001k). The last checkpoints had no collision and 0.2\,\% margin violations without the filter, but only 33.4\,\% success, with 66.6\,\% self-stops.

\paragraph{Scope.} These results hold for one formulation: a zero budget, an indicator cost and default multiplier settings without tuning. They do not show that PPO-Lagrangian fails in general. They are not blind either: a first version had an error in the scaling of the cost advantage and is superseded. Correcting it did not change the outcome of any of the five primary tests (Supplementary Section~S12).

"""

E = [
 (M, "PPO-Lagrangian: scope", "no physical robot was used, and neither a standard PPO-Lagrangian agent nor an optimisation-based MPC was evaluated (Section~\\ref{sec:limitations}).",
     "no physical robot was used, and no optimisation-based MPC was evaluated (Section~\\ref{sec:limitations})."),
 (M, "PPO-Lagrangian: design", "A standard PPO-Lagrangian agent~\\cite{stooke2020pid} and MPC with a DT-CBF~\\cite{zeng2021mpcdcbf} were not evaluated. We trained a Lagrangian variant, but an audit found that its cost advantages were scaled differently from the reference implementations, so it is reported only in Supplementary Section~S12 and not used as evidence about PPO-Lagrangian (Section~\\ref{sec:limitations}).",
     "PPO-Lagrangian is described in the next paragraph. MPC with a DT-CBF~\\cite{zeng2021mpcdcbf} was not evaluated (Section~\\ref{sec:limitations}).\n\n"
     "\\paragraph{PPO-Lagrangian.} As a constrained-RL baseline~\\cite{ray2019benchmarking,stooke2020pid}, we trained five agents (seeds 0--4, $10^6$ steps) without the filter, with the environment, network, curriculum, PPO settings and checkpoint rule of the PPO agents. The cost of a step is 1 if the next position lies outside the filter's margin set $\\mathcal S$, and 0 otherwise, and the budget is zero, because the filter guarantees zero. A second critic estimates the cost advantage $A^c$, and the policy update uses $(A^r-\\lambda A^c)/(1+\\lambda)$, with $A^r$ normalised and $A^c$ centred. The multiplier $\\lambda\\ge0$ follows the mean episode cost with the default settings of OmniSafe~\\cite{ji2024omnisafe} (initial value 0.001, Adam, learning rate 0.035) and was not tuned. The agents were evaluated on the test set and the fresh scenarios without the filter, with it, and (test set) with recovery layer C. Five primary tests were fixed before the first training run: collisions, margin violations and success without the filter against PPO trained without it, and deadlock behind the filter against both PPO variants. That first version contained a scaling error; the results reported here come from the corrected version, which was trained after the results of the first were known (Supplementary Section~S12)."),
 (M, "PPO-Lagrangian: assumptions", "DWA-style planner, planner alone, path followers & ", "DWA-style planner, PPO-Lagrangian (one budget, not tuned), planner alone, path followers & "),
 (M, "PPO-Lagrangian: assumptions", "No standard PPO-Lagrangian and no MPC with a DT-CBF; a non-standard Lagrangian variant is reported in Supplementary Section~S12 \\\\",
     "No MPC with a DT-CBF; no tuned constrained-RL method \\\\"),
 (M, "PPO-Lagrangian: limitation", "A valid PPO-Lagrangian baseline is missing: the variant we trained (zero cost budget, five seeds) divides the cost advantage by its standard deviation, whereas the reference implementations only subtract the mean, which inflates the cost term when violations are rare. Its results are in Supplementary Section~S12 and support no conclusion about PPO-Lagrangian. An MPC with DT-CBF constraints is also missing.",
     "PPO-Lagrangian was tested with one cost, a zero budget, default multiplier settings and no tuning. It keeps the entropy bonus of our PPO agents, which the reference implementation sets differently, and in three seeds the exploration noise reached its upper limit late in training. A positive budget, a tuned multiplier or another constrained-RL method may do better. An MPC with DT-CBF constraints is missing."),
 (M, "PPO-Lagrangian: AI use", "The commits of round 5 and of the Lagrangian variant do not; their protocol files state the assistance instead.",
     "The commits of round 5 and of the PPO-Lagrangian baseline do not; their protocol files state the assistance instead."),
 (M, "PPO-Lagrangian: AI use", "The scaling error in the Lagrangian variant was made in AI-assisted code and was found in a later audit in the same workflow.",
     "The scaling error in the first version of the PPO-Lagrangian baseline was made in AI-assisted code and was found in a later audit in the same workflow."),
 (M, "PPO-Lagrangian: design table", "5 & Two layout shifts outside the training distribution & 300 per condition ($1.1\\cdot10^7$) & confirmatory & \\ref{sec:shift} \\\\\n",
     "5 & Two layout shifts outside the training distribution & 300 per condition ($1.1\\cdot10^7$) & confirmatory & \\ref{sec:shift} \\\\\n"
     "-- & PPO-Lagrangian baseline (5 seeds $\\times$ $10^6$ steps) & test set and fresh set of round 1 & not blind$^{b}$ & \\ref{sec:lag} \\\\\n"),
 (M, "PPO-Lagrangian: design table", "added after the pilot and is exploratory.\n\\end{table}",
     "added after the pilot and is exploratory. $^{b}$\\,Tests fixed before the first version was trained; the corrected version was trained after the results of the first were known.\n\\end{table}"),
 (M, "PPO-Lagrangian: design table", "all scenario sets are disjoint.", "the scenario sets of the five rounds are disjoint."),
 (M, "PPO-Lagrangian: statistics", "round 4 (24) and round 5 (4). Round 5 also has", "round 4 (24), round 5 (4) and the PPO-Lagrangian baseline (5). Round 5 also has"),
 (M, "PPO-Lagrangian: results", "\\subsection{Layouts outside the training distribution}\\label{sec:shift}", SEC.replace("@@ROWS@@", "@@LAGROWS@@") + "\\subsection{Layouts outside the training distribution}\\label{sec:shift}"),
 (M, "PPO-Lagrangian: shift results", "@@NOTHING@@", ""),
 (M, "PPO-Lagrangian: shift results", "\\paragraph{What makes a doorway hard (exploratory).}",
     "\\paragraph{PPO-Lagrangian.} Without the filter, these agents succeeded in 31.1\\,\\%, 20.0\\,\\% and 24.8\\,\\% of the episodes, which is 64.0 points [51.8, 74.8] less than PPO in the moderate and 45.8 points [32.4, 58.8] less in the severe shift (both resolved). They collided in 11.6\\,\\%, 17.5\\,\\% and 16.4\\,\\%; the differences to PPO in collisions are not resolved. The spread over training seeds is large: 12--53\\,\\% success in the reference layout. With filter and recovery they reached 81.3\\,\\%, 57.7\\,\\% and 61.1\\,\\% (exploratory).\n\n"
     "\\paragraph{What makes a doorway hard (exploratory).}"),
 (M, "PPO-Lagrangian: discussion", "\\paragraph{Implications for remedy design.}",
     "\\paragraph{Constraint in training instead of a filter.} The PPO-Lagrangian agents fit the same picture. They were trained to stay outside the margin and never met the filter, yet without it 37\\,\\% and 30\\,\\% of their episodes on the test and the fresh set ended in a self-stop, against 24\\,\\% and 22\\,\\% for the agents trained with the filter (unadjusted intervals exclude zero on the test set only). Self-stops therefore do not require a filter in training: a penalty on entering the margin was accompanied by the same behaviour. This comparison does not identify the cause, because the two training objectives differ in more than one respect. Recovery again removed the deadlock. For the practical choice between the two approaches, the constraint alone gave neither the guarantee of the filter nor the success of unconstrained PPO in this setting.\n\n"
     "\\paragraph{Implications for remedy design.}"),
 (M, "PPO-Lagrangian: conclusion", "filter-blocked stalls took their place and total deadlock changed by at most about 5 points.",
     "filter-blocked stalls took their place and total deadlock changed by at most about 5 points. Training with a zero-budget Lagrangian constraint instead of a filter did not avoid the problem: these agents still entered the margin in 15\\,\\% of the test episodes and stopped on their own in 37\\,\\%."),
 (M, "PPO-Lagrangian: availability", "\\path{research/experiments/round4/}. The repository is public under the MIT licence. The five final ($10^6$-step) checkpoints used in one secondary analysis are not public; their SHA-256 hashes are recorded in the repository.",
     "\\path{research/experiments/round4/}; layout shifts (protocol, scenarios, per-episode results, analysis): \\path{experiments/distribution_shift/}; PPO-Lagrangian baseline (amended protocol, training logs, selected checkpoints, per-episode results): \\path{experiments/ppo_lagrangian_v2/}, and its superseded first version: \\path{experiments/ppo_lagrangian/}; failure analysis and obstacle counts: \\path{experiments/revision5_audits/}. The repository is public under the MIT licence. The final ($10^6$-step) checkpoints of the five filter-trained and the five PPO-Lagrangian agents, each used in one secondary analysis, are not public; their SHA-256 hashes are recorded in the repository."),
 (M, "PPO-Lagrangian: availability", "The final checkpoints used for the checkpoint-selection analysis are not yet in the public repository.",
     "The final checkpoints used for the checkpoint-selection analysis and those of the PPO-Lagrangian agents are not in the public repository."),
 ("cover_letter.tex", "PPO-Lagrangian", "but the stalls moved to the filter boundary and total deadlock barely changed.",
     "but the stalls moved to the filter boundary and total deadlock barely changed. A zero-budget PPO-Lagrangian baseline did not avoid self-stops."),
 ("cover_letter.tex", "availability", "Five checkpoints of one secondary analysis are not public (their SHA-256 hashes are recorded).",
     "The final checkpoints used in two secondary analyses are not public (their SHA-256 hashes are recorded)."),
 ("references.bib", "PPO-Lagrangian: references", "@inproceedings{stooke2020pid,",
     "@misc{ray2019benchmarking,\n  author = {Ray, Alex and Achiam, Joshua and Amodei, Dario},\n  title  = {Benchmarking Safe Exploration in Deep Reinforcement Learning},\n  howpublished = {OpenAI},\n  year   = {2019}\n}\n"
     "@article{ji2024omnisafe,\n  author  = {Ji, Jiaming and Zhou, Jiayi and Zhang, Borong and Dai, Juntao and Pan, Xuehai and Sun, Ruiyang and Huang, Weidong and Geng, Yiran and Liu, Mickel and Yang, Yaodong},\n"
     "  title   = {{OmniSafe}: An Infrastructure for Accelerating Safe Reinforcement Learning Research},\n  journal = {Journal of Machine Learning Research},\n  volume  = {25},\n  number  = {285},\n  pages   = {1--6},\n  year    = {2024}\n}\n"
     "@inproceedings{stooke2020pid,"),
]
E = [e for e in E if e[2] != "@@NOTHING@@"]


def main_rows():
    import pandas as pd
    r = pd.read_csv(V2 / "results/analysis/rates.csv")
    out = []
    for fi, fn in (("off", "no filter"), ("on", "filter"), ("recovery", "filter + C")):
        for j, (ag, n) in enumerate((("L", "PPO-Lagrangian"), ("U", "PPO trained w/o filter"), ("F", "PPO trained with filter"))):
            q = r[(r.set == "S1") & (r.agent == ag) & (r["filter"] == fi) & (r.stage == "expert")].iloc[0]
            c = [q.success, q.collision, q.episode_has_cost, q.filter_blocked, q.self_stop, q.moving_timeout]
            s = ["0" if (fi != "off" and i in (1, 2)) or (fi == "off" and i == 3) else f"{x:.1f}" for i, x in enumerate(c)]
            if fi == "off":
                s[3] = "--"
            assert fi == "off" or max(c[1], c[2]) == 0
            out.append(f"{fn if j == 0 else ''} & {n} & " + " & ".join(s) + " \\\\")
        out.append("\\addlinespace")
    return "\n".join(out[:-1])


E = [(f, k, o, n.replace("@@LAGROWS@@", main_rows())) for f, k, o, n in E]


def section():
    t = sup.lagrangian(V2)
    return r"""
%=====================================================================
\section{The PPO-Lagrangian baseline and its correction}\label{sec:s12}
%=====================================================================
This section completes Section~7.13 of the main text. Files: \path{experiments/ppo_lagrangian_v2/} (corrected) and \path{experiments/ppo_lagrangian/} (first version, superseded, kept unchanged).

\paragraph{The error.} The multiplier $\lambda$ is the price of one unit of cost. The reference implementations (OpenAI safety-starter-agents~\cite{ray2019benchmarking}; OmniSafe~\cite{ji2024omnisafe}, commit 93d4975) therefore only subtract the mean of the cost advantages. Our first version also divided them by their standard deviation, so that the unit of cost changed in every rollout. An audit found this after the first results were known. The results of the first version are superseded and support no conclusion about PPO-Lagrangian.

\paragraph{The correction.} One statement was changed. Cost, budget, hyperparameters, seeds, training length, checkpoint rule, test scenarios and the five primary tests stayed the same. The change and the rule to report both versions were committed before the new training. On the same rollout, the corrected advantages agree with the original buffer code of both projects to $5\cdot10^{-6}$, and 489 multiplier updates agree exactly with OmniSafe's. Other settings still differ from OmniSafe on purpose, because they are those of our PPO agents: network, entropy bonus, learning-rate schedule, gradient clipping and no early stopping.

\paragraph{Effect of the correction.} All five primary tests have the same outcome in both versions (Table~\ref{tab:lagprimary}). Without the filter, success on the test set changed by $-4.4$ points [$-15.8$, 7.2] and on the fresh set by $-1.5$ points [$-12.9$, 10.4] (corrected minus superseded; descriptive, unadjusted). The intervals are wide, so an effect of several points in either direction is possible, but the new results give no evidence that the error caused the low success.

\begin{table}[H]
\centering\small
\caption{The five primary tests of the PPO-Lagrangian baseline (test set, expert stage): rates in \%, differences in percentage points with 95\,\% paired hierarchical bootstrap intervals, Holm-adjusted $p$. Last column: the same difference in the superseded version. Sources: \texttt{results/analysis/primary.json} of both versions.}
\label{tab:lagprimary}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}llccccc@{}}
\toprule
Outcome & Compared with & PPO-Lagrangian & Reference & Difference [95\,\% CI] & Holm $p$ & Superseded version \\
\midrule
""" + t["primary"] + r"""
\bottomrule
\end{tabular}}
\end{table}

\begin{table}[H]
\centering\small
\caption{Outcomes of both versions next to the PPO agents: expert stage, rates in \% (test set: 500 episodes per row; fresh set: 2{,}500). ``w/o'' and ``with'': trained without or with the filter. Sources: \texttt{results/analysis/rates.csv} of both versions.}
\label{tab:lagout}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}llcccccc@{}}
\toprule
Set, test time & Agent & Success & Collision & Margin violation & Filter-blocked & Self-stop & Moving timeout \\
\midrule
""" + t["outcomes"] + r"""
\bottomrule
\end{tabular}}
\end{table}

\begin{table}[H]
\centering\small
\caption{Training of both versions. Validation success in \% of 60 episodes; $\lambda$: multiplier; cost: mean number of steps outside $\mathcal S$ per training episode in the last quarter of training. Source: \texttt{results/comparison\_v1\_v2/training.csv}.}
\label{tab:lagtrain}
\begin{tabular}{@{}lccccccc@{}}
\toprule
 & & Selected & \multicolumn{2}{c}{Validation success} & \multicolumn{2}{c}{$\lambda$} & \\
Version & Seed & step & selected & last & selected & last & Cost \\
\midrule
""" + t["training"] + r"""
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{training_curves_v1_v2.pdf}
\caption{Training of the superseded (version 1) and the corrected (version 2) PPO-Lagrangian agents, five seeds each. Source: the training logs of both versions.}
\label{fig:lagtrain}
\end{figure}

\paragraph{Exploration noise.} With the corrected advantages, the standard deviation of the policy grew to its upper limit in seeds 1, 2 and 3, after 784k, 791k and 924k steps. The selected checkpoints are earlier. We did not test whether a smaller entropy bonus would change the result.
"""
