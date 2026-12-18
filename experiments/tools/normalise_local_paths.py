"""normalise_local_paths.py — removes the author's local folder from the checkpoint column of the per-episode files of
experiments/ (absolute Windows paths -> paths relative to the repository root). Only that prefix changes; every other byte
stays. The SHA-256 of each file before the change is written to experiments/tools/PATHS_NORMALISED_SHA256.txt, and
--verify re-inserts the prefix and checks that the original bytes are restored.

    python experiments/tools/normalise_local_paths.py            # once, already done (December 2026)
    python experiments/tools/normalise_local_paths.py --verify   # check the files against their original hashes
"""
import hashlib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREFIX = b"C:\\Users\\user\\Desktop\\GITHUB\\SafeNav-RL-ppo-lagrangian\\"
REL = re.compile(rb",(?=(?:experiments|results)\\)")   # start of a relative checkpoint path in the CSV
LIST = Path(__file__).with_name("PATHS_NORMALISED_SHA256.txt")
sha = lambda b: hashlib.sha256(b).hexdigest()   # noqa: E731

if "--verify" in sys.argv:
    bad = 0
    for line in LIST.read_text(encoding="utf-8").splitlines():
        h, f = line.split("  ", 1)
        ok = sha(REL.sub(b"," + PREFIX.replace(b"\\", b"\\\\"), (ROOT / f).read_bytes())) == h
        bad += not ok
        print("OK  " if ok else "FAIL", f)
    sys.exit(bad > 0)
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
