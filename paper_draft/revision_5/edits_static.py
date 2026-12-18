r"""Edits that do not depend on the layout-shift results. Applied by build_revision5.py; every old text must occur exactly once."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
M, S = "final_manuscript.tex", "final_supplementary.tex"
E = [
 (M, "header", "%% final_manuscript.tex -- revision 4 (final author metadata and AI declarations), prepared",
     "%% final_manuscript.tex -- revision 5 (layout-shift experiment, corrected obstacle counts), prepared"),
 (M, "header", "%% Derived from revisions 2 and 3; every number", "%% Derived from revision 4; every number"),
 # --- obstacle counts
 (M, "obstacle count", "An exploratory dense variant uses 500 expert scenarios with 15--25 requested obstacles (seeds from $6\\cdot10^6$).",
     "An exploratory dense variant uses 500 expert scenarios with 15--25 requested obstacles (seeds from $6\\cdot10^6$). Because obstacles that do not fit are skipped, only 8--14 (mean 10.7) were placed, against 6--13 (mean 9.5) in the expert set. ``Dense'' therefore means about one obstacle more, not the requested 15--25 (Supplementary Table~S11)."),
 (M, "obstacle count", "The exploratory dense variant (15--25 obstacles) lowers every controller's success, with the same ranking.",
     "The exploratory dense variant (8--14 obstacles placed, mean 10.7) lowers every controller's success, with the same ranking."),
 (M, "obstacle count", "Three conditions change the scenarios: the intermediate stage, 15--25 obstacles, and a random initial heading.",
     "Three conditions change the scenarios: the intermediate stage, a slightly denser expert stage (15--25 obstacles requested, 8--13 placed, mean 10.7 against 9.4 in the expert set), and a random initial heading. None of them leaves the layouts that the training generator can produce; Section~\\ref{sec:shift} tests such layouts."),
 (M, "obstacle count", "The first three conditions use the expert set and share its baseline.}",
     "The first three conditions use the expert set and share its baseline. Dense: 8--13 obstacles placed (15--25 requested); one of its 200 scenarios has no margin-keeping path and is a timeout for both methods.}"),
 # --- baselines
 (M, "baseline wording", "no physical robot was used, and PPO-Lagrangian and MPC baselines were not run.",
     "no physical robot was used, and neither a standard PPO-Lagrangian agent nor an optimisation-based MPC was evaluated (Section~\\ref{sec:limitations})."),
 (M, "baseline wording", "PPO-Lagrangian~\\cite{stooke2020pid} and MPC with a DT-CBF~\\cite{zeng2021mpcdcbf} were not evaluated (Section~\\ref{sec:limitations}).",
     "A standard PPO-Lagrangian agent~\\cite{stooke2020pid} and MPC with a DT-CBF~\\cite{zeng2021mpcdcbf} were not evaluated. We trained a Lagrangian variant, but an audit found that its cost advantages were scaled differently from the reference implementations, so it is reported only in Supplementary Section~S12 and not used as evidence about PPO-Lagrangian (Section~\\ref{sec:limitations})."),
 (M, "baseline wording", "PPO-Lagrangian and MPC with a DT-CBF were not run \\\\", "No standard PPO-Lagrangian and no MPC with a DT-CBF; a non-standard Lagrangian variant is reported in Supplementary Section~S12 \\\\"),
 (M, "limitation", "PPO-Lagrangian and MPC with a DT-CBF are missing.",
     "A valid PPO-Lagrangian baseline is missing: the variant we trained (zero cost budget, five seeds) divides the cost advantage by its standard deviation, whereas the reference implementations only subtract the mean, which inflates the cost term when violations are rare. Its results are in Supplementary Section~S12 and support no conclusion about PPO-Lagrangian. An MPC with DT-CBF constraints is also missing. The planner on its own is the closest substitute: every 0.5\\,s it rolls 65 control sequences of 4\\,s through the exact model and the filter and executes the start of the best one, which makes it a sampling-based receding-horizon controller, but it was neither tuned nor does it optimise over a continuous input sequence."),
 # --- AI use and provenance
 (M, "AI declaration", "Repository commits made with this assistance name the model in a co-author line.",
     "Repository commits of rounds 1--4 made with this assistance name the model in a co-author line. The commits of round 5 and of the Lagrangian variant do not; their protocol files state the assistance instead."),
 (M, "AI declaration", "The model did not enter or edit data values directly.",
     "The scaling error in the Lagrangian variant was made in AI-assisted code and was found in a later audit in the same workflow. The model did not enter or edit data values directly."),
 (S, "header", "\\date{18 November 2026}", "\\date{17 December 2026}"),
]


def apply(edits):
    log = []
    for f, kind, old, new in edits:
        p = HERE / f
        if not p.is_file() and f == "cover_letter.tex":     # the cover letter is kept outside the public repository
            continue
        t = p.read_text(encoding="utf-8")
        assert t.count(old) == 1, (f, t.count(old), old[:80])
        p.write_text(t.replace(old, new), encoding="utf-8", newline="\n")
        log.append((f, kind, old, new))
    return log


if __name__ == "__main__":
    print(len(apply(E)), "edits applied")
