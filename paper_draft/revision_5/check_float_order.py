"""check_float_order.py — are figures, tables and algorithms first referenced in the text in numerical order?

Reads the label numbers from final_manuscript.aux and the first \\ref of each float label in the body text
(captions excluded, since a caption is not a first mention).
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
tex = (HERE / "final_manuscript.tex").read_text(encoding="utf-8")
aux = (HERE / "final_manuscript.aux").read_text(encoding="utf-8")
num = dict(re.findall(r"\\newlabel\{((?:fig|tab|alg):[^}]*)\}\{\{([^}]*)\}", aux))
body = tex[tex.index(r"\begin{document}"):]
body_nocap = re.sub(r"\\caption\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}", "", body)
first = {}
for m in re.finditer(r"\\ref\{((?:fig|tab|alg):[^}]*)\}", body_nocap):
    first.setdefault(m.group(1), m.start())
ok = True
for kind in ("fig", "tab", "alg"):
    labs = sorted([k for k in num if k.startswith(kind + ":")], key=lambda k: int(num[k]))
    order = sorted([k for k in labs if k in first], key=lambda k: first[k])
    unref = [k for k in labs if k not in first]
    seq = [int(num[k]) for k in order]
    good = seq == sorted(seq)
    ok &= good and not unref
    print(f"{kind}: first-reference order {seq} {'OK' if good else 'OUT OF ORDER'}; never referenced in text: {unref}")
print("ALL OK" if ok else "PROBLEMS FOUND")
