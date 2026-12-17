"""Tests of the distribution-shift scenarios and statistics. python -m pytest -q experiments/distribution_shift"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_shift as an  # noqa: E402
import shift_scenarios as sc  # noqa: E402

M = sc.make_manifest(88_000_000, 18)          # seeds used by the tests only


def test_same_task_and_reproducible():
    cfg = sc.load()
    for s in M["scenarios"]:
        for k in ("start", "heading", "goal"):
            assert s["A"][k] == s["B"][k] == s["C"][k]
        for c in sc.CONDITIONS:
            for filt in (False, True):                     # the filter does not change the instance
                env = sc.build_env(cfg, c, filt, 800)
                sc.reset(env, c, s["seed"], tuple(s["door_cell"]))
                assert sc.describe(env, cfg)["hash"] == s[c]["hash"]


def test_shift_is_outside_training_support():
    for s in M["scenarios"]:
        assert s["A"]["min_gap_m"] >= 1.0 and s["B"]["min_gap_m"] >= 0.8 and s["C"]["min_gap_m"] < 0
        for c in sc.CONDITIONS:
            assert s[c]["feasible"] and s[c]["safe_start"]
    assert all(s["B"]["min_gap_m"] < 1.0 for s in M["scenarios"])


def test_wall_and_doorway():
    cells = [tuple(s["door_cell"]) for s in M["scenarios"]]
    assert all(cells.count((w, o)) == 2 for w in range(3) for o in range(3))
    for s in M["scenarios"]:
        c = s["C"]
        wall = np.array(c["obstacles"])[:c["n_wall"]]
        door = np.array(c["door_centre"])
        # the doorway has the stated free width
        gap = np.sort(np.hypot(*(wall[:, :2] - door).T))[:2] - wall[0, 2]
        assert np.allclose(gap.sum(), sc.DOOR_WIDTHS[s["door_cell"][0]], atol=2e-3)
        # no other passage: closing the doorway separates start and goal, even for the bare robot body
        from safenav.evaluation.feasibility import check_feasibility
        plug = [tuple(o) for o in c["obstacles"]] + [(door[0], door[1], 0.6)]
        assert not check_feasibility(c["start"], c["goal"], plug, 10.0, 0.3, 0.5).reachable


def test_bootstrap_and_holm():
    rng = np.random.default_rng(0)
    base = rng.random((5, 300)) < 0.4
    up = base | (rng.random((5, 300)) < 0.3)
    r = an.contrast([(1, up.astype(float), "u"), (-1, base.astype(float), "u")])
    assert r["ci95"][0] > 0 and r["p"] < 0.01 and abs(r["difference"] - 100 * (up.mean() - base.mean())) < 1e-9
    z = an.contrast([(1, base.astype(float), "u"), (-1, base.astype(float), "u")])
    assert z["difference"] == 0 and z["p"] == 1.0
    assert np.allclose(an.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_layout_never_fails_and_stays_inside():
    cfg = sc.load()
    env = sc.build_env(cfg, "C", False)
    for i in range(1500):
        sc.reset(env, "C", 88_100_000 + i, sc.door_cell(i))
        x, y = env.unwrapped.door["door_centre"]
        assert 0.5 < x < 9.5 and 0.5 < y < 9.5
