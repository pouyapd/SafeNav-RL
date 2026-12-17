"""
run_shift_v2.py — the four PPO-Lagrangian cells of the shift experiment with the corrected agents (AMENDMENT_1.md).

    python experiments/distribution_shift/run_shift_v2.py --jobs 4

Uses run_shift.run_part unchanged; only the two checkpoint paths of L differ. Then joins the new parts with the unchanged
parts of every other cell from full/parts (compared byte for byte) into full_v2/episodes.csv.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_shift as rs   # noqa: E402

HERE = Path(__file__).resolve().parent
NEW = {"L": "experiments/ppo_lagrangian_v2/runs/seed_{s}/checkpoints/best.pt", "Lfinal": "experiments/ppo_lagrangian_v2/runs/seed_{s}/checkpoints/final.pt"}
CELLS = ("L:off", "L:on", "L:rec", "Lfinal:off")
rs.CKPT.update(NEW)                                       # runs again in every worker process, which imports this module


def part_v2(job):
    assert rs.CKPT["L"] == NEW["L"] and job[1] in CELLS
    return rs.run_part(job)


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=str(HERE / "full_v2"))
    ap.add_argument("--manifest", default=str(HERE / "full/manifest.json"))
    ap.add_argument("--reference", default=str(HERE / "full"))
    a = ap.parse_args()
    out, ref = Path(a.out), Path(a.reference)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a.manifest, out / "manifest.json")
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    name = lambda k, c, s: f"{k}_{c.replace(':', '_')}_{s}.csv"                                                          # noqa: E731
    jobs = [(k, c, s, man["scenarios"], 400, 800, str(out / "parts" / name(k, c, s))) for k in "ABC" for c in CELLS for s in range(5)
            if not (out / "parts" / name(k, c, s)).is_file()]
    if jobs:
        rs.run_part_original, rs.run_part = rs.run_part, part_v2
        rec = dict(command=" ".join(sys.argv), **rs.execute(jobs, a.jobs))
        with open(out / "run_records.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps(rec, indent=1))
    old = [p for p in sorted((ref / "parts").glob("*.csv")) if p.name.split("_")[1] not in ("L", "Lfinal")]
    for p in old:
        t = out / "parts" / p.name
        if not t.is_file():
            shutil.copyfile(p, t)
        assert t.read_bytes() == p.read_bytes(), p.name
    parts = sorted((out / "parts").glob("*.csv"))
    pd.concat([pd.read_csv(p) for p in parts]).to_csv(out / "episodes.csv", index=False)
    print(f"{len(parts)} parts ({len(old)} unchanged from {ref.name}, {len(parts) - len(old)} new)")


if __name__ == "__main__":
    main()
