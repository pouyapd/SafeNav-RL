# Scientific readiness for Robotics and Autonomous Systems (revision 5, 17 December 2026)

## Verdict

**Ready to submit after the author actions in `AUTHOR_ACTIONS.md`, above all the push to GitHub.** No numerical, statistical or LaTeX blocker is known. The paper is honest about its limits. Acceptance is not predictable: the main risks are the scope (2D simulation) and that the best method in the paper is a planner, not the learned policy.

## What was checked

| Check | Result |
|---|---|
| Numbers of round 5 in the text and tables, recomputed from the 45,900 raw episodes with separate code | 315 of 315 |
| PPO-Lagrangian numbers, recomputed from the raw episodes and training logs | 271 of 271 |
| Quality checks (compile, references, figures, abstract, highlights, wording, protected files) | 46 of 46 |
| Figure and table order | correct |
| Abstract | 250 words (two counting methods) |
| Plotting scripts in the zip, run in a clean export | 16 of 16 figure files identical |
| Revision-4 package (106 files) | unchanged (hashes) |
| Episodes excluded | none |

## What the new evidence adds

1. **Layout shifts (pre-specified).** The main claim survives outside the training distribution. Recovery adds about 40 points over the filter alone in both shifts. The weaknesses are reported as well: success falls to 63 % and 74 %, and the planner alone is better throughout.
2. **PPO-Lagrangian.** It answers the obvious reviewer question, "why not train with a constraint instead of filtering?". In this setting the constraint neither met its zero budget nor kept success. It is a single untuned configuration, and the paper says so.
3. **Obstacle counts.** The earlier "15–25 obstacles" wording was wrong (the requested number, not the placed number). This is now corrected everywhere, including the public README after the push.

## Likely reviewer objections, and the state of the answer

| Objection | Answer in the paper | Remaining risk |
|---|---|---|
| Only 2D simulation, no robot | Stated in the scope, the limitations and the conclusion | High; cannot be fixed without new work |
| The planner alone beats the proposed pipeline | Stated openly; the paper presents recovery as a remedy for a given policy, not as the best navigator | Medium; some reviewers will see this as weakening the contribution |
| No MPC baseline | Stated as a limitation; the sampling-based planner alone is named as the closest substitute | Medium |
| PPO-Lagrangian is weak because it was not tuned | Stated; one budget, default multiplier, entropy bonus differs from OmniSafe, noise reached its cap in three seeds | Medium; a reviewer may ask for a tuned version or a positive budget |
| PPO-Lagrangian was corrected after its results were seen | Disclosed in the main text and Supplementary Section S12; both versions reported; no conclusion changed | Low to medium |
| Round 5 protocol was not public before the run | Disclosed in Section 6, Table S3 and the cover letter | Low |
| Five seeds | Seed-level reading rule; per-seed tables | Low to medium |
| Extensive AI assistance | Declared in detail, including the error made in AI-assisted code | Depends on the editor; the declaration is complete |
| Length (60 pages in review format) | RAS has no strict limit for full papers | Low to medium; an editor may ask to shorten |

## Not done, on purpose

- No MPC baseline and no further experiments (the author's decision of 17 December 2026).
- No tuning of PPO-Lagrangian, and no second cost budget.
- No moving obstacles, because the simulator and the filter's guarantee do not cover them.
