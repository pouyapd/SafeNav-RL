# Revision report: revision 4 to revision 5

Every edit to the manuscript, supplement, cover letter, highlights and references. The same changes are marked in the two tracked-changes PDFs.

## What changed

1. **New experiment:** two layout shifts outside the training distribution (Section 7.14, Supplementary Section S13).
2. **New baseline:** PPO-Lagrangian with a zero cost budget (Section 7.13). Supplementary Section S12 reports the error in its first version, the correction, and both sets of results.
3. **Corrected obstacle counts:** the dense sets were described by the requested number (15–25). The placed numbers are 8–14 (round 2) and 8–13 (round 4). All places in the text and two figures were corrected (Supplementary Section S11). No result changed.
4. **Limitations:** the missing MPC baseline stays a stated limitation. New ones were added for the layout shifts, the untuned PPO-Lagrangian, and the planner that was never run with the sensed map.
5. **Abstract, contributions, discussion, conclusion, highlights and cover letter** follow from these changes. The fall of success under shift and the better result of the planner alone are stated in each of the main places.

**Not changed:** all results of rounds 1 to 4, their tables, the theory, the title and the figure numbers 1 to 15.

**One sentence was dropped for space:** the abstract of revision 4 gave the planner's result on round 4 as "95 % against 85–86 %". The abstract now says that the planner alone "was more successful throughout". The numbers remain in Section 7.12 and in the highlights. One highlight ("Training with the filter turns filter-blocked stalls into self-stops") was replaced by one on the layout shifts, because the limit is five.

## All 61 edits

**1. Manuscript, header**

- Before: 4 (final author metadata and AI declaration
- After: 5 (layout-shift experiment, corrected obstacle count

**2. Manuscript, header**

- Before: revisions 2 and 3
- After: revision 4

**3. Manuscript, obstacle count**

- Before: (new text)
- After: Because obstacles that do not fit are skipped, only 8--14 (mean 10.7) were placed, against 6--13 (mean 9.5) in the expert set. ``Dense'' therefore means about one obstacle more, not the requested 15--25 (Supplementary Table~S9).

**4. Manuscript, obstacle count**

- Before: (15--25 obstacles
- After: (8--14 obstacles placed, mean 10.7

**5. Manuscript, obstacle count**

- Before: 15--25 obstacles, and a random initial heading
- After: a slightly denser expert stage (15--25 obstacles requested, 8--13 placed, mean 10.7 against 9.4 in the expert set), and a random initial heading. None of them leaves the layouts that the training generator can produce; Section~\ref{sec:shift} tests such layouts

**6. Manuscript, obstacle count**

- Before: baseline
- After: baseline. Dense: 8--13 obstacles placed (15--25 requested); one of its 200 scenarios has no margin-keeping path and is a timeout for both methods

**7. Manuscript, baseline wording**

- Before: PPO-Lagrangian and MPC baselines were not run
- After: no optimisation-based MPC was evaluated (Section~\ref{sec:limitations})

**8. Manuscript, baseline wording**

- Before: PPO-Lagrangian~\cite{stooke2020pid} and MPC with a DT-CBF~\cite{zeng2021mpcdcbf} were not evaluated (Section~\ref{sec:limitations}
- After: PPO-Lagrangian is described in the next paragraph. MPC with a DT-CBF~\cite{zeng2021mpcdcbf} was not evaluated (Section~\ref{sec:limitations}). \paragraph{PPO-Lagrangian.} As a constrained-RL baseline~\cite{ray2019benchmarking,stooke2020pid}, we trained five agents (seeds 0--4, $10^6$ steps) without the filter, with the environment, network, curriculum, PPO settings and checkpoint rule of the PPO agents. The cost of a step is 1 if the next position lies outside the filter's margin set $\mathcal S$, and 0 otherwise, and the budget is zero, because the filter guarantees zero. A second critic estimates the cost advantage $A^c$, and the policy update uses $(A^r-\lambda A^c)/(1+\lambda)$, with $A^ … [756 more characters, see the tracked-changes PDF]

**9. Manuscript, baseline wording**

- Before: PPO-Lagrangian and MPC with a DT-CBF were not run
- After: No MPC with a DT-CBF; no tuned constrained-RL method

**10. Manuscript, limitation**

- Before: and MPC with a DT-CBF are missing
- After: was tested with one cost, a zero budget, default multiplier settings and no tuning. It keeps the entropy bonus of our PPO agents, which the reference implementation sets differently, and in three seeds the exploration noise reached its upper limit late in training. A positive budget, a tuned multiplier or another constrained-RL method may do better. An MPC with DT-CBF constraints is missing. The planner on its own is the closest substitute: every 0.5\,s it rolls 65 control sequences of 4\,s through the exact model and the filter and executes the start of the best one, which makes it a sampling-based receding-horizon controller, but it was neither tuned nor does it optimise over a continuous  … [14 more characters, see the tracked-changes PDF]

**11. Manuscript, AI declaration**

- Before: made with this assistance name the model in a co-author line
- After: of rounds 1--4 made with this assistance name the model in a co-author line. The commits of round 5 and of the PPO-Lagrangian baseline do not; their protocol files state the assistance instead

**12. Manuscript, AI declaration**

- Before: (new text)
- After: scaling error in the first version of the PPO-Lagrangian baseline was made in AI-assisted code and was found in a later audit in the same workflow. The

**13. Supplement, header**

- Before: \date{18 Nov
- After: \date{17 Dec

**14. Manuscript, abstract**

- Before: then stall before reaching its goa
- After: stal

**15. Manuscript, abstract**

- Before: still
- After: (removed)

**16. Manuscript, abstract**

- Before: that a geometric oracle confirmed solvab
- After: confirmed solvable by a geometric orac

**17. Manuscript, abstract**

- Before: on new scenarios, with position noise and a sensor-built map; a wrong map restored about 20\,\% deadlock, and the planner alone, given the exact map, was more successful (95\,\% against 85--86\,\%)
- After: with position noise and a sensor-built map; a wrong map restored about 20\,\% deadlock. In two layout types outside the training distribution, recovery added 39--41 points over the filter alone, but success fell to 63\,\% and 74\,\%. The planner alone, given the exact map, was more successful throughout

**18. Manuscript, introduction**

- Before: two pre-specified rounds
- After: three pre-specified rounds, the last of them in layouts that the training generator cannot produce

**19. Manuscript, contributions**

- Before: \ref{sec:recovery} and \ref{sec:r4}). With the filter unchanged, supplying multi-step manoeuvres at stalls removed almost all deadlock in two pre-specified rounds, without collisions
- After: \ref{sec:recovery}, \ref{sec:r4} and \ref{sec:shift}). With the filter unchanged, supplying multi-step manoeuvres at stalls removed almost all deadlock in three pre-specified rounds, without collisions. The gain over the filter alone stayed large in two layout types outside the training distribution, although success itself fell

**20. Manuscript, design**

- Before: four
- After: five

**21. Manuscript, design**

- Before: (new text)
- After: The protocol of round 5 was committed on the author's computer before the run, but it was not public before its results existed.

**22. Manuscript, design table**

- Before: (new text)
- After: 5 & Two layout shifts outside the training distribution & 300 per condition ($1.1\cdot10^7$) & confirmatory & \ref{sec:shift} \\ -- & PPO-Lagrangian baseline (5 seeds $\times$ $10^6$ steps) & test set and fresh set of round 1 & not blind$^{b}$ & \ref{sec:lag} \\

**23. Manuscript, design**

- Before: (new text)
- After: \paragraph{Layout shifts.} Round 5 uses 300 base scenarios (seeds from $1.1\cdot10^7$). Each has one start, heading and goal, and three obstacle layouts: \begin{itemize} \item \emph{Reference}: the corrected generator, expert stage; 6--13 obstacles placed (mean 9.3), at least 1.0\,m apart. \item \emph{Moderate shift}: the same generator with more obstacles requested and a required gap of 0.8\,m; 10--16 placed (mean 13.3), with a smallest gap of 0.80--0.95\,m. \item \emph{Severe shift}: a wall of overlapping discs across the workspace, perpendicular to the start--goal line, with one doorway, plus 3--6 requested free obstacles. The doorway is 1.50, 1.65 or 1.80\,m wide, and its distance from t … [559 more characters, see the tracked-changes PDF]

**24. Manuscript, statistics**

- Before: 3 and 4)
- After: 3--5). In round 5 scenarios are resampled jointly over methods and layouts

**25. Manuscript, statistics**

- Before: (4) and round 4 (24). S
- After: (4), round 4 (24), round 5 (4) and the PPO-Lagrangian baseline (5). Round 5 also has a pre-specified family of 50 secondary tests with its own Holm adjustment. All other s

**26. Manuscript, statistics**

- Before: (new text)
- After: \textbf{Reading rule of round 5.} A contrast is called resolved only if its Holm-adjusted $p$ is below 0.05 and the 95\,\% $t$-interval over the five training seeds also excludes zero. ``Not resolved'' is never read as ``equal''. \item

**27. Manuscript, results**

- Before: (new text)
- After: \subsection{A constrained policy instead of a filter: PPO-Lagrangian}\label{sec:lag} A filter is one way to impose the margin; a constraint during training is another. We compared the PPO-Lagrangian agents of Section~\ref{sec:setup}, which never saw the filter, with the ten PPO agents (Table~\ref{tab:lag}). \begin{table}[!htbp] \centering\small \caption{PPO-Lagrangian against the PPO agents of this study: expert stage of the test set, 100 scenarios, five seeds (500 episodes per row), rates in \%. Margin violation: episodes with at least one step outside the filter's safe set. Source: \texttt{experiments/ppo\_lagrangian\_v2/results/analysis/rates.csv}.} \label{tab:lag} \resizebox{\linewidth}{ … [8850 more characters, see the tracked-changes PDF]

**28. Manuscript, discussion**

- Before: (new text)
- After: \paragraph{What the layout shifts add.} The gain of recovery over the filter alone did not depend on layouts like those seen in training: it was 43.0 points in the reference layout, 40.6 in the denser one and 39.0 behind a wall with a doorway. We could not resolve a change of this gain, which is not evidence that it is constant. What did change was the level. Success of policy, filter and recovery fell by 23.5 and 12.7 points, and nearly all its failures were episodes that were still moving at the time limit. In the doorway layouts, success depended mainly on how far the doorway lies from the straight line to the goal, that is, on the length of the detour. This fits the diagnosis above: the  … [185 more characters, see the tracked-changes PDF]

**29. Manuscript, limitation**

- Before: (new text)
- After: \textbf{Layout shifts.} Round 5 covers two static layout types in the same workspace, with the same robot, sensors and circular obstacles. It is evidence for these two shifts, not for generalisation in general. Its scenarios had to be solvable in all three layouts, so the results do not apply to unsolvable or blocked scenes. The success rates are tied to the 400-step limit; with 800 steps they are higher (Table~\ref{tab:shift}). Moving obstacles were left out on purpose, because neither the simulator nor the filter's guarantee covers them. \item

**30. Manuscript, limitation**

- Before: (Section~\ref{sec:r4
- After: (Sections~\ref{sec:r4} and~\ref{sec:shift

**31. Manuscript, limitation**

- Before: (new text)
- After: The planner on its own was never run with the sensed map, so we cannot say how much of its advantage comes from the exact map. Recovery without the filter was not tested: the planner's rollouts assume that the filter limits the speed.

**32. Manuscript, conclusion**

- Before: two
- After: three

**33. Manuscript, conclusion**

- Before: (new text)
- After: In two layout types that the training generator cannot produce, the gain over the filter alone remained at 39--41 points, but success fell to 63\,\% and 74\,\%, and the share of episodes that ran out of time rose to 36\,\% and 26\,\%.

**34. Supplement, packages**

- Before: (new text)
- After: \usepackage{longtable}

**35. Supplement, contents**

- Before: reproduction
- After: reproduction; S11 obstacle counts; S12 the PPO-Lagrangian baseline and its correction; S13 layout shifts

**36. Supplement, pre-specification**

- Before: (new text)
- After: 5 & layout shifts (\path{experiments/distribution_shift/}) & \texttt{bf9c2f9}; amendment \texttt{5f302a8} & not public before the results \\ -- & PPO-Lagrangian baseline (\path{experiments/ppo_lagrangian_v2/}; superseded version: \path{experiments/ppo_lagrangian/}) & \texttt{f30fc6b}; correction \texttt{5f302a8} & not public before the results \\

**37. Supplement, pre-specification**

- Before: (new text)
- After: \noindent Round 5 and the PPO-Lagrangian baseline were run in December 2026. Their protocols and analysis code were committed on the author's computer before the runs but were not pushed, so no public record shows that they came first. The corrected PPO-Lagrangian was planned after the results of its first version were known (Section~S12).

**38. Supplement, pre-specification**

- Before: (new text)
- After: Before round 5 no separate audit script was written for round 4; instead, the new runner reproduced 140 of 140 sampled round-4 episodes, and the scenarios of all rounds were rebuilt for the obstacle count of Section~S11.

**39. Supplement, statistics**

- Before: 3 and 4)
- After: 3--5). In round 5 the scenarios are resampled jointly over methods and layouts

**40. Supplement, statistics**

- Before: 4). S
- After: 4), 4 (round 5), 5 (PPO-Lagrangian). The 50 key secondary tests of round 5 form a second family with its own Holm adjustment. Other s

**41. Supplement, reproduction**

- Before: research/scripts/verify_manuscript_round4.py
- After: research/scripts/verify_manuscript_round4.py python experiments/distribution_shift/run_shift.py --cells full # round 5 python experiments/ppo_lagrangian_v2/run_all.py # PPO-Lagrangian python experiments/distribution_shift/run_shift_v2.py # its cells in round 5 python experiments/distribution_shift/analyze_shift.py \ --results experiments/distribution_shift/full_v2

**42. Supplement, reproduction**

- Before: (new text)
- After: Figures 16 and 17 and Figures S3--S5 are drawn by \path{experiments/distribution_shift/make_figures_shift.py}, and Figure S2 by \path{experiments/ppo_lagrangian_v2/compare_versions.py}.

**43. Cover letter, date**

- Before: 19 Nov
- After: 18 Dec

**44. Cover letter, date**

- Before: 19 Nov
- After: 18 Dec

**45. Cover letter, layout**

- Before: vmargin=2.0
- After: vmargin=1.6

**46. Cover letter, findings**

- Before: two pre-specified rounds, without collisions
- After: a pre-specified test, without collisions. It also helped in two layout types outside the training distribution

**47. Cover letter, findings**

- Before: and the same planner without the learned policy, given the exact map, performs better
- After: success falls in the shifted layouts, and the same planner without the learned policy, given the exact map, performs better throughout

**48. Cover letter, provenance**

- Before: registry
- After: registry; those of the last round were not public before its results

**49. Highlights, highlights**

- Before: Training with the filter turns filter-blocked stalls into self-stops
- After: (removed)

**50. Highlights, highlights**

- Before: (new text)
- After: Its gain held in two layout types outside the training data; success itself fell

**51. Manuscript, PPO-Lagrangian: assumptions**

- Before: (new text)
- After: PPO-Lagrangian (one budget, not tuned),

**52. Manuscript, PPO-Lagrangian: design table**

- Before: exploratory
- After: exploratory. $^{b}$\,Tests fixed before the first version was trained; the corrected version was trained after the results of the first were known

**53. Manuscript, PPO-Lagrangian: design table**

- Before: all scenario set
- After: the scenario sets of the five round

**54. Manuscript, PPO-Lagrangian: discussion**

- Before: (new text)
- After: \paragraph{Constraint in training instead of a filter.} The PPO-Lagrangian agents fit the same picture. They were trained to stay outside the margin and never met the filter, yet without it 37\,\% and 30\,\% of their episodes on the test and the fresh set ended in a self-stop, against 24\,\% and 22\,\% for the agents trained with the filter (unadjusted intervals exclude zero on the test set only). Self-stops therefore do not require a filter in training: a penalty on entering the margin was accompanied by the same behaviour. This comparison does not identify the cause, because the two training objectives differ in more than one respect. Recovery again removed the deadlock. For the practical  … [150 more characters, see the tracked-changes PDF]

**55. Manuscript, PPO-Lagrangian: conclusion**

- Before: (new text)
- After: Training with a zero-budget Lagrangian constraint instead of a filter did not avoid the problem: these agents still entered the margin in 15\,\% of the test episodes and stopped on their own in 37\,\%.

**56. Manuscript, PPO-Lagrangian: availability**

- Before: \path{research/experiments/round4/}. The repository is public under the MIT licence. The five final ($10^6$-step) checkpoints used in one secondary analysis
- After: \path{research/experiments/round4/}; layout shifts (protocol, scenarios, per-episode results, analysis): \path{experiments/distribution_shift/}; PPO-Lagrangian baseline (amended protocol, training logs, selected checkpoints, per-episode results): \path{experiments/ppo_lagrangian_v2/}, and its superseded first version: \path{experiments/ppo_lagrangian/}; failure analysis and obstacle counts: \path{experiments/revision5_audits/}. The repository is public under the MIT licence. The final ($10^6$-step) checkpoints of the five filter-trained and the five PPO-Lagrangian agents, each used in one secondary analysis,

**57. Manuscript, PPO-Lagrangian: availability**

- Before: are not ye
- After: and those of the PPO-Lagrangian agents are no

**58. Cover letter, PPO-Lagrangian**

- Before: (new text)
- After: A PPO-Lagrangian baseline with a zero cost budget and no filter also stopped on its own in many episodes.

**59. Cover letter, availability**

- Before: Five checkpoints of one secondary analysi
- After: The final checkpoints used in two secondary analyse

**60. References, PPO-Lagrangian: references**

- Before: (new text)
- After: @misc{ray2019benchmarking, author = {Ray, Alex and Achiam, Joshua and Amodei, Dario}, title = {Benchmarking Safe Exploration in Deep Reinforcement Learning}, howpublished = {OpenAI}, year = {2019} } @article{ji2024omnisafe, author = {Ji, Jiaming and Zhou, Jiayi and Zhang, Borong and Dai, Juntao and Pan, Xuehai and Sun, Ruiyang and Huang, Weidong and Geng, Yiran and Liu, Mickel and Yang, Yaodong}, title = {{OmniSafe}: An Infrastructure for Accelerating Safe Reinforcement Learning Research}, journal = {Journal of Machine Learning Research}, volume = {25}, number = {285}, pages = {1--6}, year = {2024} }

**61. Supplement, new sections S11-S13**

- Before: (new text)
- After: %===================================================================== \section{Obstacle counts: requested and placed} %===================================================================== The generator skips an obstacle when 200 random positions do not satisfy its distance rules (1.0\,m to other obstacles and to the walls, 1.5\,m to start and goal). The number of obstacles placed is therefore lower than the number requested. An earlier version of this manuscript described the dense sets by the requested number, 15--25. Table~\ref{tab:obst} gives both numbers; every scenario was rebuilt from its seed for this count, and the rebuilt scenarios agree with the stored episode data. The results a … [20549 more characters, see the tracked-changes PDF]
