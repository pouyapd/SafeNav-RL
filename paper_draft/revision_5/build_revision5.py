r"""build_revision5.py — builds the revision-5 sources from the untouched revision-4 sources in base_revision_4/, in one step.

    python build_revision5.py [shift results folder] [--draft]

Every edit must match its old text exactly once. Tables and the new supplementary sections are generated from stored results.
--draft: without the corrected PPO-Lagrangian results (layout test only). Writes edit_log.json for the revision report.
"""
import json
import shutil
import sys
from pathlib import Path

import edits_shift
import edits_static
import edits_supplement
import supplement_r5 as sup

HERE = Path(__file__).resolve().parent
draft = "--draft" in sys.argv
args = [a for a in sys.argv[1:] if a[0] != "-"]
name = args[0] if args else "full_v2"
for p in (q for q in (HERE / "base_revision_4").iterdir() if q.suffix != ".aux"):    # the cover letter is not in the public repository
    shutil.copyfile(p, HERE / p.name)
log = []
log += edits_static.apply([e for e in edits_static.E])
sec = edits_shift.SHIFT.replace("@@ROWS@@", edits_shift.rows(name))
log += edits_static.apply([(f, k, o, n.replace("@@SHIFT_SECTION@@", sec)) for f, k, o, n in edits_shift.E])
log += edits_static.apply(edits_supplement.E)
new = sup.obstacles()
if not draft:
    import edits_lagrangian
    log += edits_static.apply(edits_lagrangian.E)
    new += edits_lagrangian.section()
new += sup.shift(sup.EXP / "distribution_shift" / name)
log += edits_static.apply([(edits_static.S, "new sections S11-S13", "\n\\bibliographystyle{unsrtnat}", new + "\n\\bibliographystyle{unsrtnat}")])
(HERE / "edit_log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")
print(len(log), "edits applied")
