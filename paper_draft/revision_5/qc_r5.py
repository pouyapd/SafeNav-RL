"""qc_r5.py — quality checks of the revision-5 package (sources, PDFs, figures, protected files). Writes nothing except stdout.

    python qc_r5.py [--draft]
"""
import hashlib
import os
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOCS = [d for d in ("final_manuscript", "final_supplementary", "cover_letter") if (HERE / f"{d}.tex").is_file()]   # cover letter: local only
ORCID, EMAIL = "https://orcid.org/0009-0000-6875-6275", "pouyapd68@gmail.com"
draft, fails, n = "--draft" in sys.argv, 0, 0


def check(name, ok, detail=""):
    global fails, n
    n += 1
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))


def run(*c):
    return subprocess.run(c, capture_output=True).stdout.decode("utf-8", "replace")


tex = {d: (HERE / f"{d}.tex").read_text(encoding="utf-8") for d in DOCS}
txt = {d: run("pdftotext", "-enc", "UTF-8", str(HERE / f"{d}.pdf"), "-") for d in DOCS}
one = {d: re.sub(r"\s+", " ", t) for d, t in txt.items()}
for d in DOCS:
    log = (HERE / f"{d}.log").read_text(encoding="latin-1")
    pages = re.search(r"Pages:\s+(\d+)", run("pdfinfo", str(HERE / f"{d}.pdf"))).group(1)
    check(f"compile {d}", "Warning" not in log and "Overfull" not in log and "\n!" not in log, f"{pages} pages, {log.count('Warning')} warnings, {log.count('Overfull')} overfull")
    check(f"{d}.pdf newer than its source", (HERE / f"{d}.pdf").stat().st_mtime >= (HERE / f"{d}.tex").stat().st_mtime)
    check(f"no unresolved references in {d}", "??" not in txt[d] and "[?]" not in txt[d])
    hits = re.findall(r"@@|AUTHOR TO CONFIRM|\[city\]|\[country\]|\bTODO\b|\bXXX\b|placeholder|\[Date\]|Zenodo", tex[d] + txt[d], re.I)
    check(f"no placeholder in {d}", not hits, str(hits))
    check(f"{d}: name, affiliation, e-mail, ORCID", all(k in one[d] for k in ("Pouya Bathaei Pourmand", "Independent Researcher", EMAIL)) and ORCID in one[d].replace(" ", ""))
    check(f"{d}: no university affiliation or other AI product", not re.search(r"genoa|genova|unige|studenti|ChatGPT|GPT-", tex[d] + txt[d], re.I))
    fonts = run("pdffonts", str(HERE / f"{d}.pdf")).splitlines()[2:]
    check(f"{d}: all fonts embedded", all(re.search(r"\s(yes)\s+(yes|no)\s+(yes|no)\s+\d+", f) for f in fonts), f"{len(fonts)} fonts")
m, s = tex["final_manuscript"], tex["final_supplementary"]
# citations and bibliography
bib = (HERE / "references.bib").read_text(encoding="utf-8")
keys = set(re.findall(r"@\w+\{([^,]+),", bib))
cited = {k.strip() for t in (m, s) for c in re.findall(r"\\cite\w*\{([^}]*)\}", t) for k in c.split(",")}
check("every citation is in references.bib", cited <= keys, str(cited - keys))
# labels, figures
for d, t in (("final_manuscript", m), ("final_supplementary", s)):
    lab, ref = set(re.findall(r"\\label\{([^}]*)\}", t)), set(re.findall(r"\\ref\{([^}]*)\}", t))
    check(f"{d}: every \\ref has a label", ref <= lab, str(ref - lab))
    figs = re.findall(r"\\includegraphics\[[^]]*\]\{([^}]*)\}", t)
    check(f"{d}: figure files exist", all((HERE / "figures" / f).is_file() for f in figs), f"{len(figs)} files")
newlab = lambda p: dict(re.findall(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", p.read_text(encoding="latin-1")))   # noqa: E731
a, b = newlab(HERE / "base_revision_4/final_manuscript.aux"), newlab(HERE / "final_manuscript.aux")
ch = {k: (v, b.get(k)) for k, v in a.items() if b.get(k) != v}
check("manuscript: all revision-4 numbers of sections, figures, equations and lemmas are unchanged (later tables shift)", all(k.startswith("tab:") for k in ch), str(ch))
# supplement references from the main text
aux = newlab(HERE / "final_supplementary.aux")
nsec = len(re.findall(r"\\section\{", s))
ntab = len(re.findall(r"\\caption\{", re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", "", s, flags=re.S)))
used = {int(x) for x in re.findall(r"Supplementary Section~S(\d+)", m)}
check("Supplementary Sections cited in the main text exist", max(used) <= nsec, f"cited {sorted(used)}, sections {nsec}")
used = {int(x) for x in re.findall(r"Supplementary Tables?~S(\d+)", m)}
check("Supplementary Tables cited in the main text exist", max(used) <= ntab, f"cited {sorted(used)}, tables {ntab}")
check("obstacle table is Table S9", aux.get("tab:obst") == "S9", str(aux.get("tab:obst")))
# main-text sections named by number in the supplement
for lab_, num in (("sec:recovery", "7.11"), ("sec:shift", "7.14"), ("sec:discussion", "8")):
    if not draft:
        check(f"supplement's 'Section~{num}' is {lab_}", b.get(lab_) == num, str(b.get(lab_)))
# abstract, highlights
w = run(sys.executable, str(HERE / "count_abstract.py"))
cnt = [int(x) for x in re.findall(r": +(\d+)", w)]
check("abstract at most 250 words", max(cnt) <= 250, str(cnt))
hl = (HERE / "highlights.txt").read_text(encoding="utf-8").strip().splitlines()
check("3-5 highlights of at most 85 characters", 3 <= len(hl) <= 5 and max(map(len, hl)) <= 85, str([len(x) for x in hl]))
# wording
check("every '15--25' is qualified as requested", all("requested" in m[max(0, x.start() - 60):x.end() + 45] for x in re.finditer("15--25", m)))
check("'two pre-specified rounds' no longer used", "two pre-specified rounds" not in m)
check("five rounds", "The study ran in five rounds" in m)
check("no optimisation-based MPC stated", re.search(r"optimisation-based MPC", m) is not None and "MPC" in m.split("Limitations and threats")[1])
check("no moving obstacles stated", "Moving obstacles were left out on purpose" in m)
check("non-public protocol of round 5 disclosed", "was not public before its results existed" in m and "were not pushed" in s)
decl = one["final_manuscript"]
decl = decl[decl.rfind("Declaration of generative AI"):decl.rfind("References")]
check("AI declaration before the references, author responsibility", "takes full responsibility" in decl and "Claude" in decl)
check("only the two Claude models named", set(re.findall(r"Claude (?:Opus|Fable|Sonnet|Haiku) [\d.]+", " ".join(one.values()))) <= {"Claude Opus 5.5", "Claude Fable 5.2"})
if not draft:
    check("PPO-Lagrangian: error, correction and non-blind status disclosed", all(k in m + s for k in ("standard deviation", "superseded", "known")) and "S12" in m)
    check("no leftover statement that PPO-Lagrangian is missing", not re.search(r"(valid|standard) PPO-Lagrangian (baseline is missing|agent.{0,40}not evaluated)|No standard PPO-Lagrangian|non-standard Lagrangian", m))
# protected files
h = {}
for l in (ROOT / "experiments/revision5_audits/revision_4_final_sha256.txt").read_text(encoding="utf-8").splitlines():
    q = re.match(r"([0-9a-f]{64})\s+\*?(.+)", l)
    if q:
        h[q.group(2).strip()] = q.group(1)
PKG = Path(os.environ.get("REV4_PACKAGE", HERE / "missing"))   # local copy of the revision-4 submission package (not in the repository)
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()   # noqa: E731
now = {p.relative_to(PKG).as_posix(): sha(p) for p in PKG.rglob("*") if p.is_file()}
strip = {k.replace("\\", "/").split("revision_4_final/")[-1].removeprefix("./"): v for k, v in h.items()}
if PKG.is_dir():
    check("revision_4_final (protected package) unchanged", now == strip, f"{len(now)} files")
else:
    print("[SKIP] revision-4 package not found (set REV4_PACKAGE)")
log = json.loads((HERE / "edit_log.json").read_text(encoding="utf-8"))
print(f"\n{n} checks, {fails} failed; {len(log)} logged edits")
sys.exit(fails > 0)
