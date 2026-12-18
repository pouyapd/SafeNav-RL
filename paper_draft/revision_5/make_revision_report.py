"""make_revision_report.py — writes REVISION_REPORT.md from edit_log.json (every edit between revision 4 and revision 5)."""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
log = json.loads((HERE / "edit_log.json").read_text(encoding="utf-8"))
merged = []                             # an edit of text that an earlier edit inserted is folded into that edit: only the final wording is reported
for f, kind, old, new in log:
    for m in merged:
        if m[0] == f and old in m[3] and old not in m[2]:
            m[3] = m[3].replace(old, new)
            break
    else:
        merged.append([f, kind, old, new])
log = merged
NAME = {"final_manuscript.tex": "Manuscript", "final_supplementary.tex": "Supplement", "cover_letter.tex": "Cover letter", "highlights.txt": "Highlights", "references.bib": "References"}


def short(s, n=700):
    s = re.sub(r"\s+", " ", s).strip()
    return (s[:n] + f" … [{len(s) - n} more characters, see the tracked-changes PDF]") if len(s) > n else (s or "(removed)")


def piece(o, n):
    """common beginning and end removed, so that only the change is shown"""
    a = 0
    while a < min(len(o), len(n)) and o[a] == n[a]:
        a += 1
    a = o.rfind(" ", 0, a) + 1 if 0 < a < len(o) else a
    b = 0
    while b < min(len(o), len(n)) - a and o[-1 - b] == n[-1 - b]:
        b += 1
    return o[a:len(o) - b], n[a:len(n) - b]


out = ["# Revision report: revision 4 to revision 5", "",
       "Every edit to the manuscript, supplement, cover letter, highlights and references. The same changes are marked in the two tracked-changes PDFs.", "",
       "## What changed", "",
       "1. **New experiment:** two layout shifts outside the training distribution (Section 7.14, Supplementary Section S13).",
       "2. **New baseline:** PPO-Lagrangian with a zero cost budget (Section 7.13). Supplementary Section S12 reports the error in its first version, the correction, and both sets of results.",
       "3. **Corrected obstacle counts:** the dense sets were described by the requested number (15–25). The placed numbers are 8–14 (round 2) and 8–13 (round 4). All places in the text and two figures were corrected (Supplementary Section S11). No result changed.",
       "4. **Limitations:** the missing MPC baseline stays a stated limitation. New ones were added for the layout shifts, the untuned PPO-Lagrangian, and the planner that was never run with the sensed map.",
       "5. **Abstract, contributions, discussion, conclusion, highlights and cover letter** follow from these changes. The fall of success under shift and the better result of the planner alone are stated in each of the main places.", "",
       "**Not changed:** all results of rounds 1 to 4, their tables, the theory, the title and the figure numbers 1 to 15.", "",
       "**One sentence was dropped for space:** the abstract of revision 4 gave the planner's result on round 4 as \"95 % against 85–86 %\". The abstract now says that the planner alone \"was more successful throughout\". The numbers remain in Section 7.12 and in the highlights. One highlight (\"Training with the filter turns filter-blocked stalls into self-stops\") was replaced by one on the layout shifts, because the limit is five.", "",
       f"## All {len(log)} edits", ""]
for i, (f, kind, o, n) in enumerate(log, 1):
    a, b = piece(o, n)
    out += [f"**{i}. {NAME.get(f, f)}, {kind}**", "", f"- Before: {short(a) if a.strip() else '(new text)'}", f"- After: {short(b)}", ""]
(HERE / "REVISION_REPORT.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
print(len(log), "edits")
