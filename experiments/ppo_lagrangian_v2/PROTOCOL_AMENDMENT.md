# PPO-Lagrangian, version 2 (corrected): amendment to the protocol

Written on 17 December 2026, before any version-2 training run and before the outcomes of the distribution-shift experiment were seen.

## 1. Status

- **This is a methodological deviation** from the original protocol (`../ppo_lagrangian/PROTOCOL.md`, commit `f30fc6b`). That protocol prescribed "A_c standardised" and said that no setting would change after the results.
- The author approved the correction and the retraining on 17 December 2026, after reading the finding.
- **The results of version 1 were known** when version 2 was planned. Version 2 is therefore not blind. The correction follows the two reference implementations, not our results.
- Version 1 is **superseded, not deleted**. Its code, protocol, checkpoints, logs, evaluations and report stay in `../ppo_lagrangian/` (see `SUPERSEDED.md` there).
- Prepared with Claude Code (Claude Opus 5.5) on the author's instructions. By the author's rule, commits carry no co-author line. The commit is local and not public.

## 2. What was wrong

| | Cost advantage in the policy update |
|---|---|
| Version 1 | (A_c − mean) / standard deviation |
| OmniSafe, commit 93d4975 (`onpolicy_buffer.py`, `vector_onpolicy_buffer.py`) | A_c − mean |
| OpenAI safety-starter-agents (`safe_rl/pg/buffer.py`) | A_c − mean; comment: "Center, but do NOT rescale advantages for cost gradient" |
| **Version 2** | **A_c − mean** |

- Version 1 claimed to follow OmniSafe. It did not. OmniSafe's option is called `standardized_cost_adv`, but it only subtracts the mean.
- **Why it matters.** λ is the price of one unit of cost. Dividing by the standard deviation changes that unit in every rollout. The cost term is then too weak when costs vary a lot, and too strong when there is almost no cost. In that second case it mostly amplifies the error of the cost critic.
- **Not known:** whether this caused the loss of success in version 1. No claim about it is made unless version 2 supports it.

## 3. What changes

One statement in `_ppo_update` (`ppo_lagrangian_centered.py`):

```python
adv_c = self.cadv - self.cadv.mean()          # version 1: (self.cadv - self.cadv.mean()) / (self.cadv.std() + 1e-8)
```

Text that described the old line (docstring, one description string, one line in `config.yaml`) was corrected too. The pipeline scripts differ only in paths, and in that the stored U and F episodes are reused, not re-run.

**Unchanged:** cost definition, budget d = 0, all hyperparameters, seeds 0–4, 1,000,000 steps, environment, curriculum, validation, checkpoint rule, test scenarios, primary tests P1–P5, bootstrap and reading rule.

## 4. Verification before training

- `test_ppo_lagrangian_v2.py`, 10 tests, all pass. They measure the advantage that really enters the PPO loss: its mean is zero and its scale is kept. The same measurement on version 1 gives a standard deviation of 1, so the test detects the error. Another test compares the two files and finds one changed statement.
- `verify_references.py` runs the original buffer code of both projects and OmniSafe's multiplier on the same rollout of 2,048 steps. Largest differences: 5·10⁻⁶ for the advantages, 0 for λ over 489 updates (`reference_check.json`).

Our version still differs from OmniSafe in other settings, on purpose: they are those of the paper's PPO agents (network, entropy bonus, learning-rate schedule, gradient clipping, no early stopping by KL).

## 5. Evaluation and analysis

- **Test sets S1 and S2:** as in the original protocol, section 4. U and F rows are the stored ones.
- **Distribution shift:** `../distribution_shift/AMENDMENT_1.md`.
- **Statistics:** the original analysis code, recomputed in full with the new agents. No version-1 result enters a version-2 comparison.
- **Before/after:** version 2 − version 1, on the same scenarios, with intervals. Descriptive and unadjusted: the plan was made after the version-1 results.

## 6. Rules

- No setting is changed after the version-2 results are seen. There is no third version unless another error is found and reported first.
- Both versions are reported, whatever the result.
