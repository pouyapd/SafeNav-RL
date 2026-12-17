"""
count_abstract.py — count the abstract of final_manuscript.tex in two independent ways.

Method A (source): strip LaTeX from the abstract; a number with its unit or percent sign counts as one word
("53--59\\,\\%" -> "53-59%"), hyphenated compounds count as one word (the convention of word processors).
Method B (rendered): extract the abstract text from the compiled PDF with pdftotext and count
whitespace-separated tokens, after joining "%" and "s" units to their numbers and removing line numbers.
"""

import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
tex = (HERE / "final_manuscript.tex").read_text(encoding="utf-8")
a = tex[tex.index(r"\begin{abstract}") + len(r"\begin{abstract}"):tex.index(r"\end{abstract}")]
a = a.replace(r"\,\%", "%").replace(r"\%", "%").replace(r"\,", "").replace("--", "-")
a = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", a)
a = re.sub(r"[{}$]", "", a)
words_a = a.split()
print("A (source):", len(words_a))

pdf = HERE / "final_manuscript.pdf"
if pdf.is_file():
    txt = subprocess.run(["pdftotext", "-enc", "UTF-8", "-l", "2", str(pdf), "-"], capture_output=True).stdout.decode("utf-8", "replace")
    s = txt[txt.index("Abstract") + len("Abstract"):]
    end = min(i for i in (s.find("Keywords"), s.find("Preprint submitted"), s.find("∗Corresponding")) if i >= 0)
    s = s[:end]
    s = re.sub(r"(?m)^\s*\d+\s", " ", s)            # line numbers
    s = s.replace(" %", "%").replace("- ", "-")
    toks = [w for w in s.split() if not re.fullmatch(r"\d{1,3}", w) or True]
    print("B (PDF):   ", len(toks))
sys.exit(0)
