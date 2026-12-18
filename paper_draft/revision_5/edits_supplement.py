r"""Edits of revision 5 in the supplement, the cover letter and the highlights that do not depend on the corrected PPO-Lagrangian results."""
from edits_static import S

C, H = "cover_letter.tex", "highlights.txt"
E = [
 (S, "packages", "\\usepackage{tabularx}\n", "\\usepackage{tabularx}\n\\usepackage{longtable}\n"),
 (S, "contents", "S10 reproduction. Lemma,", "S10 reproduction; S11 obstacle counts; S12 the PPO-Lagrangian baseline and its correction; S13 layout shifts. Lemma,"),
 (S, "pre-specification", " & \\texttt{c0629f7}; amendment \\texttt{f0194a1} & 15 Nov, 11:37; amendment 16 Nov, 23:27 \\\\\n",
     " & \\texttt{c0629f7}; amendment \\texttt{f0194a1} & 15 Nov, 11:37; amendment 16 Nov, 23:27 \\\\\n"
     "5 & layout shifts (\\path{experiments/distribution_shift/}) & \\texttt{bf9c2f9}; amendment \\texttt{5f302a8} & not public before the results \\\\\n"
     "-- & PPO-Lagrangian baseline (\\path{experiments/ppo_lagrangian_v2/}; superseded version: \\path{experiments/ppo_lagrangian/}) & \\texttt{f30fc6b}; correction \\texttt{5f302a8} & not public before the results \\\\\n"),
 (S, "pre-specification", "\\paragraph{Audits.} Before each new round,",
     "\\noindent Round 5 and the PPO-Lagrangian baseline were run in December 2026. Their protocols and analysis code were committed on the author's computer before the runs but were not pushed, so no public record shows that they came first. The corrected PPO-Lagrangian was planned after the results of its first version were known (Section~S12).\n\n"
     "\\paragraph{Audits.} Before each new round,"),
 (S, "pre-specification", "776 episodes without a run record replayed identically).",
     "776 episodes without a run record replayed identically). Before round 5 no separate audit script was written for round 4; instead, the new runner reproduced 140 of 140 sampled round-4 episodes, and the scenarios of all rounds were rebuilt for the obstacle count of Section~S11."),
 (S, "statistics", "or jointly when the same agents run under both conditions (rounds 3 and 4). Two-sided",
     "or jointly when the same agents run under both conditions (rounds 3--5). In round 5 the scenarios are resampled jointly over methods and layouts. Two-sided"),
 (S, "statistics", "4 (round 3), 24 (round 4). Secondary and exploratory contrasts are unadjusted and labelled.",
     "4 (round 3), 24 (round 4), 4 (round 5), 5 (PPO-Lagrangian). The 50 key secondary tests of round 5 form a second family with its own Holm adjustment. Other secondary and exploratory contrasts are unadjusted and labelled."),
 (S, "reproduction", "python research/scripts/verify_manuscript_round4.py\n\\end{verbatim}",
     "python research/scripts/verify_manuscript_round4.py\n"
     "python experiments/distribution_shift/run_shift.py --cells full  # round 5\n"
     "python experiments/ppo_lagrangian_v2/run_all.py          # PPO-Lagrangian\n"
     "python experiments/distribution_shift/run_shift_v2.py    # its cells in round 5\n"
     "python experiments/distribution_shift/analyze_shift.py \\\n"
     "       --results experiments/distribution_shift/full_v2\n"
     "\\end{verbatim}"),
 (S, "reproduction", "They are provided with the submission files (\\texttt{figure\\_scripts.zip}).",
     "They are provided with the submission files (\\texttt{figure\\_scripts.zip}). Figures 16 and 17 and Figures S3--S5 are drawn by \\path{experiments/distribution_shift/make_figures_shift.py}, and Figure S2 by \\path{experiments/ppo_lagrangian_v2/compare_versions.py}."),
 (C, "date", "% Dated 19 November 2026; update the date if the letter is sent on a later day. Nothing has been submitted.", "% Dated 18 December 2026; update the date if the letter is sent on a later day. Nothing has been submitted."),
 (C, "date", "\n19 November 2026\n", "\n18 December 2026\n"),
 (C, "layout", "vmargin=2.0cm", "vmargin=1.6cm"),
 (C, "findings", "reduced deadlock from 53--59\\,\\% to below 1\\,\\% in two pre-specified rounds, without collisions.",
     "reduced deadlock from 53--59\\,\\% to below 1\\,\\% in a pre-specified test, without collisions. It also helped in two layout types outside the training distribution."),
 (C, "findings", "about 14\\,\\% of episodes still time out, and the same planner without the learned policy, given the exact map, performs better.",
     "about 14\\,\\% of episodes still time out, success falls in the shifted layouts, and the same planner without the learned policy, given the exact map, performs better throughout."),
 (C, "provenance", "(not registered with an external registry), and the public repository holds them",
     "(not registered with an external registry; those of the last round were not public before its results), and the public repository holds them"),
 (H, "highlights", "Training with the filter turns filter-blocked stalls into self-stops\n", ""),
 (H, "highlights", "Multi-step recovery planning cut deadlock below 1% with the filter unchanged\n",
     "Multi-step recovery planning cut deadlock below 1% with the filter unchanged\nIts gain held in two layout types outside the training data; success itself fell\n"),
]
