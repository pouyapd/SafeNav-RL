"""normalise_local_paths.py — removes the author's local folder from the checkpoint column of the per-episode files of
experiments/ (absolute Windows paths -> paths relative to the repository root). Only that prefix changes; every other byte
stays. The SHA-256 of each file before the change is written to experiments/tools/PATHS_NORMALISED_SHA256.txt, and
--verify re-inserts the prefix and checks that the original bytes are restored.

--records does the same for the run records and training summaries of experiments/ (JSON, where the prefix is escaped).
There the position of every removed prefix is stored in experiments/tools/PATHS_NORMALISED_RECORDS.json, so --verify can
restore those files exactly too. Hashes and offsets refer to the files with LF line endings, as git stores them, so the
check also holds on a Windows checkout with CRLF. The SHA256SUMS files next to the data refer to the original bytes.

    python experiments/tools/normalise_local_paths.py            # once, already done (December 2026)
    python experiments/tools/normalise_local_paths.py --records  # once, already done (December 2026)
    python experiments/tools/normalise_local_paths.py --verify   # check the files against their original hashes
"""
import json
import hashlib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREFIX = b"C:\\Users\\user\\Desktop\\GITHUB\\SafeNav-RL-ppo-lagrangian\\"
REL = re.compile(rb",(?=(?:experiments|results)\\)")   # start of a relative checkpoint path in the CSV
ESC = PREFIX.replace(b"\\", b"\\\\")                     # the prefix as written inside a JSON string
LIST = Path(__file__).with_name("PATHS_NORMALISED_SHA256.txt")
RECORDS = Path(__file__).with_name("PATHS_NORMALISED_RECORDS.json")
sha = lambda b: hashlib.sha256(b).hexdigest()   # noqa: E731
read = lambda f: (ROOT / f).read_bytes().replace(b"\r\n", b"\n")   # noqa: E731  git stores LF; Windows checkouts may add CR

if "--verify" in sys.argv:
    bad = 0
    for line in LIST.read_text(encoding="utf-8").splitlines():
        h, f = line.split("  ", 1)
        ok = sha(REL.sub(b"," + PREFIX.replace(b"\\", b"\\\\"), read(f))) == h
        bad += not ok
        print("OK  " if ok else "FAIL", f)
    if RECORDS.is_file():
        for f, r in json.loads(RECORDS.read_text(encoding="utf-8")).items():
            b, out, last = read(f), [], 0
            for o in r["offsets"]:                       # offsets in the normalised file, ascending
                out += [b[last:o], ESC]
                last = o
            ok = sha(b"".join(out) + b[last:]) == r["sha256"]
            bad += not ok
            print("OK  " if ok else "FAIL", f)
    sys.exit(bad > 0)
if "--records" in sys.argv:
    files = subprocess.run(["git", "grep", "-l", "-I", "-F", ESC.decode(), "--", "experiments/*.json", "experiments/*.jsonl",
                            "experiments/*.txt"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    rec = json.loads(RECORDS.read_text(encoding="utf-8")) if RECORDS.is_file() else {}
    for f in sorted(files):
        b = (ROOT / f).read_bytes()
        parts = b.split(ESC)
        offsets, pos = [], 0
        for part in parts[:-1]:
            pos += len(part)
            offsets.append(pos)
        rec[f] = {"sha256": sha(b), "offsets": offsets}
        (ROOT / f).write_bytes(b"".join(parts))
    RECORDS.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(len(files), "record files normalised")
    sys.exit(0)
files = subprocess.run(["git", "grep", "-l", "-I", "-F", PREFIX.decode(), "--", "experiments/*.csv"], cwd=ROOT, capture_output=True, text=True).stdout.split()
lines = []
for f in sorted(files):
    b = (ROOT / f).read_bytes()
    n = b.count(b"," + PREFIX)
    assert n == b.count(PREFIX) > 0 and len(REL.findall(b)) == 0, f      # --verify can then restore every byte exactly
    lines.append(f"{sha(b)}  {f}")
    (ROOT / f).write_bytes(b.replace(PREFIX, b""))
LIST.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
print(len(lines), "files normalised")
