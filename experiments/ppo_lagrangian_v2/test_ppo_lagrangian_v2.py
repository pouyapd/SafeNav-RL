"""
Tests for the corrected PPO-Lagrangian baseline, v2 (run: python -m pytest -q experiments/ppo_lagrangian_v2).
"""

import copy
import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from ppo_lagrangian_centered import PPOLagrangianTrainer, margin_cost  # noqa: E402
from safenav.config import load_config  # noqa: E402
from safenav.env.obstacle_map import Obstacle  # noqa: E402
from safenav.safety.cbf_filter import CBFSafetyFilter  # noqa: E402


def tiny_config():
    c = load_config(ROOT / "configs" / "default_config.yaml")
    c["ppo"].update(total_timesteps=768, rollout_steps=256, batch_size=64, n_epochs=2)
    c["training"].update(eval_every=256, eval_episodes=3, resume_every=256, seed=0)
    return c


def test_margin_cost_matches_filter_barriers(tmp_path):
    tr = PPOLagrangianTrainer(tiny_config(), run_dir=str(tmp_path), verbose=False)
    base = tr.env.unwrapped
    base.obstacle_map.set_obstacles([Obstacle(5.0, 5.0, 0.5)])
    flt = CBFSafetyFilter.from_config(tr.config)
    # keep-out boundary at distance R + r + d = 0.5 + 0.3 + 0.3 = 1.1 m from the centre
    for dist, expected in ((1.05, 1.0), (1.15, 0.0), (0.7, 1.0), (3.0, 0.0)):
        base.robot_pos = np.array([5.0 + dist, 5.0])
        assert margin_cost(tr.barrier_fn, base) == expected
        h, _ = flt.barriers(base.robot_pos, base.robot_theta, base.obstacle_map.obstacles)
        assert (h.min() < 0) == bool(expected)
    base.robot_pos = np.array([0.35, 5.0])          # wall margin: r + m = 0.4 m from the wall
    assert margin_cost(tr.barrier_fn, base) == 1.0


def test_multiplier_update_direction_and_clamp(tmp_path):
    tr = PPOLagrangianTrainer(tiny_config(), run_dir=str(tmp_path), verbose=False, cost_limit=0.0)
    lam0 = float(tr.lagrange.item())
    lam1 = tr.update_lagrange_multiplier(5.0)          # J_c > d: lambda must grow
    assert lam1 > lam0
    tr2 = PPOLagrangianTrainer(tiny_config(), run_dir=str(tmp_path / "b"), verbose=False, cost_limit=10.0)
    for _ in range(50):
        lam = tr2.update_lagrange_multiplier(0.0)      # J_c < d: lambda must shrink, never below 0
        assert lam >= 0.0
    assert lam == 0.0


def test_training_runs_logs_and_checkpoint_loads(tmp_path):
    tr = PPOLagrangianTrainer(tiny_config(), run_dir=str(tmp_path), verbose=False)
    tr.train()
    rows = list(csv.DictReader(open(tmp_path / "lagrangian.csv")))
    assert len(rows) == 3
    assert all(float(r["lagrange_multiplier"]) >= 0 for r in rows)
    assert (tmp_path / "checkpoints" / "best.pt").is_file() and (tmp_path / "checkpoints" / "final.pt").is_file()
    from safenav.agents.policy import PPOPolicy
    pol = PPOPolicy.from_checkpoint(tmp_path / "checkpoints" / "final.pt")
    a = pol.act(np.zeros(tr.env.observation_space.shape[0], dtype=np.float32))
    assert a.shape == (2,)
    assert tr.safety_filter is False                    # PPO-Lagrangian trains without the filter


def test_exact_resume(tmp_path):
    full = PPOLagrangianTrainer(tiny_config(), run_dir=str(tmp_path / "full"), verbose=False)
    full.train()
    part = PPOLagrangianTrainer(tiny_config(), run_dir=str(tmp_path / "part"), verbose=False)
    part.train(stop_after_updates=1)
    resumed = PPOLagrangianTrainer(tiny_config(), run_dir=str(tmp_path / "part"), verbose=False, resume=True)
    resumed.train()
    for (k, a), (_, b) in zip(full.model.state_dict().items(), resumed.model.state_dict().items()):
        assert torch.equal(a, b), k
    for (k, a), (_, b) in zip(full.cost_critic.state_dict().items(), resumed.cost_critic.state_dict().items()):
        assert torch.equal(a, b), k
    assert float(full.lagrange.item()) == float(resumed.lagrange.item())


def captured_advantage(tr, monkeypatch, cadv, lam):
    """The advantage vector that really enters the clipped PPO loss of _ppo_update (one full batch, learning rate 0, so ratio = 1)."""
    n = tr.rollout_steps
    tr._rollout_ep_costs = []                           # no finished episode: the multiplier keeps the value set here
    tr.lagrange.data.fill_(lam)
    tr.cadv[:] = cadv
    tr.n_epochs, tr.batch_size = 1, n
    for g in tr.optimizer.param_groups:
        g["lr"] = 0.0
    tr.buffer._rng = type("Identity", (), {"permutation": staticmethod(np.arange)})()
    seen, real = [], torch.min
    monkeypatch.setattr(torch, "min", lambda *a, **k: (seen.append(a[0].detach().numpy().copy()) if len(a) == 2 else None) or real(*a, **k))
    tr._ppo_update()
    assert len(seen) == 1 and len(seen[0]) == n
    return seen[0]


def used_cost_advantage(trainer_class, tmp_path, monkeypatch, scale):
    """Sets a known cost advantage (standard deviation about `scale`, mean not 0); returns it and what the update used."""
    tr = trainer_class(tiny_config(), run_dir=str(tmp_path), verbose=False)
    tr._ep_return, tr._ep_length, tr._ep_interventions = 0.0, 0, 0        # as at the start of PPOTrainer.train()
    obs, _ = tr.env.reset(seed=0)
    tr._collect_rollout(obs)
    cadv = (scale * np.random.default_rng(1).normal(size=tr.rollout_steps) + 3 * scale).astype(np.float32)
    lam, a = 2.0, tr.buffer.advantages
    got = captured_advantage(tr, monkeypatch, cadv, lam)
    adv_r = (a - a.mean()) / (a.std() + 1e-8)
    return cadv, (adv_r - got * (1 + lam)) / lam


@pytest.mark.parametrize("scale", [0.02, 1.0, 5.0])
def test_cost_advantage_is_centred_not_rescaled(tmp_path, monkeypatch, scale):
    cadv, used = used_cost_advantage(PPOLagrangianTrainer, tmp_path, monkeypatch, scale)
    assert abs(used.mean()) < 1e-4 * max(1, scale)                         # centred
    assert used.std() == pytest.approx(cadv.std(), rel=1e-3)               # scale kept
    np.testing.assert_allclose(used, cadv - cadv.mean(), atol=2e-5 * max(1, scale))
    if scale != 1.0:                                    # version 1 would give unit standard deviation
        assert abs(used.std() - 1.0) > 0.5


@pytest.mark.parametrize("scale", [0.02, 5.0])
def test_control_version_1_did_rescale(tmp_path, monkeypatch, scale):
    """The same measurement on the superseded version 1 gives unit standard deviation, so the test above detects the error."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("ppo_lagrangian_v1", HERE.parent / "ppo_lagrangian" / "ppo_lagrangian.py")
    v1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v1)
    _, used = used_cost_advantage(v1.PPOLagrangianTrainer, tmp_path, monkeypatch, scale)
    assert used.std() == pytest.approx(1.0, rel=1e-3)


def test_only_the_normalisation_line_changed():
    """Version 1 and version 2 have the same code except for one statement (docstrings and one description string aside)."""
    import ast

    def statements(path):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(node) is not None:
                node.body = node.body[1:]
        return ast.unparse(tree).splitlines()
    a, b = statements(HERE.parent / "ppo_lagrangian" / "ppo_lagrangian.py"), statements(HERE / "ppo_lagrangian_centered.py")
    assert len(a) == len(b)
    diff = [(x.strip(), y.strip()) for x, y in zip(a, b) if x != y]
    code = [d for d in diff if "A_c standardised" not in d[0]]
    assert code == [("adv_c = (self.cadv - self.cadv.mean()) / (self.cadv.std() + 1e-08)", "adv_c = self.cadv - self.cadv.mean()")]
    assert len(diff) == 2
