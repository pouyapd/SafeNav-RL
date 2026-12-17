"""make_package_r5.py — assembles the submission folder of revision 5 from the checked files. Refuses to overwrite an existing folder.

    python make_package_r5.py [target folder]
Runs an isolated compile of the uploaded LaTeX files, compares its text with the packaged PDF, and writes SHA256SUMS.txt.
"""
import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import docx

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "C:/Users/user/Desktop/SafeNav_RAS_Submission_Revision_5")
if OUT.exists():
    sys.exit(f"{OUT} exists; nothing written")
up = OUT / "submission_upload"
src = up / "1_manuscript_source"
(src / "figures").mkdir(parents=True)
tex = (HERE / "final_manuscript.tex").read_text(encoding="utf-8")
figs = sorted(set(re.findall(r"\\includegraphics\[[^]]*\]\{([^}]*)\}", tex)))
for f in ("final_manuscript.tex", "references.bib", "final_manuscript.bbl"):
    shutil.copyfile(HERE / f, src / f)
for f in figs:
    shutil.copyfile(HERE / "figures" / f, src / "figures" / f)
for a, b in (("final_manuscript.pdf", "2_manuscript.pdf"), ("cover_letter.pdf", "4_cover_letter.pdf"), ("final_supplementary.pdf", "5_supplementary_material.pdf")):
    shutil.copyfile(HERE / a, up / b)
d = docx.Document()
d.core_properties.author, d.core_properties.title = "Pouya Bathaei Pourmand", "Highlights"
d.core_properties.comments = ""
d.add_paragraph().add_run("Highlights").bold = True
for line in (HERE / "highlights.txt").read_text(encoding="utf-8").strip().splitlines():
    d.add_paragraph(line, style="List Bullet")
d.save(up / "3_highlights.docx")
with zipfile.ZipFile(up / "6_supplementary_figure_scripts.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in ("README.txt", "make_final_figures.py", "make_revised_figures.py"):
        z.write(HERE / "figure_scripts" / f, f"figure_scripts/{f}")
ed = OUT / "editable_sources_not_for_upload"
(ed / "figures").mkdir(parents=True)
for f in ("final_supplementary.tex", "final_supplementary.bbl", "cover_letter.tex", "highlights.txt", "references.bib"):
    shutil.copyfile(HERE / f, ed / f)
for f in sorted(set(re.findall(r"\\includegraphics\[[^]]*\]\{([^}]*)\}", (HERE / "final_supplementary.tex").read_text(encoding="utf-8")))):
    shutil.copyfile(HERE / "figures" / f, ed / "figures" / f)
tr = OUT / "changes_since_revision_4"
tr.mkdir()
for f in ("final_manuscript_tracked.pdf", "final_supplementary_tracked.pdf"):
    shutil.copyfile(HERE / "tracked_changes" / f, tr / f)
for f in ("REVISION_REPORT.md",):
    shutil.copyfile(HERE / f, tr / f)
for f in ("README.md", "READINESS_ASSESSMENT.md", "AUTHOR_ACTIONS.md"):
    shutil.copyfile(HERE / "package_docs" / f, OUT / f)
shutil.copyfile(HERE / "package_docs" / "UPLOAD_LIST.md", up / "UPLOAD_LIST.md")
rep = OUT / "research_reports"
rep.mkdir()
E = HERE.parents[1] / "experiments"
for a in ("distribution_shift/DISTRIBUTION_SHIFT_RESULTS_REPORT.md", "ppo_lagrangian_v2/RESULTS_REPORT.md", "revision5_audits/PPO_LAGRANGIAN_AUDIT.md", "revision5_audits/FAILURE_AND_ABLATION_ANALYSIS.md", "revision5_audits/OBSTACLE_COUNT_AUDIT.md"):
    shutil.copyfile(E / a, rep / (("PPO_LAGRANGIAN_" if a.endswith("/RESULTS_REPORT.md") else "") + Path(a).name))
text = lambda p: re.sub(r"\s+", " ", subprocess.run(["pdftotext", "-enc", "UTF-8", str(p), "-"], capture_output=True).stdout.decode("utf-8", "replace"))   # noqa: E731
with tempfile.TemporaryDirectory() as t:
    for sub, name, ref in ((src, "final_manuscript", up / "2_manuscript.pdf"), (ed, "final_supplementary", up / "5_supplementary_material.pdf"), (ed, "cover_letter", up / "4_cover_letter.pdf")):
        w = Path(t) / name
        shutil.copytree(sub, w)
        for _ in range(3):      # pdflatex only: the packaged .bbl must be enough
            subprocess.run(["pdflatex", "-interaction=nonstopmode", f"{name}.tex"], cwd=w, capture_output=True, stdin=subprocess.DEVNULL)
        log = (w / f"{name}.log").read_text(encoding="latin-1")
        same = text(w / f"{name}.pdf") == text(ref)
        print(name, "isolated compile:", log.count("Warning"), "warnings,", log.count("Overfull"), "overfull; same text as the packaged PDF:", same)
        if not same or "\n!" in log or "Warning" in log:
            sys.exit("isolated compile differs")
lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(OUT).as_posix()}" for p in sorted(OUT.rglob("*")) if p.is_file()]
(OUT / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(len(lines), "files,", len(figs), "figures ->", OUT)
