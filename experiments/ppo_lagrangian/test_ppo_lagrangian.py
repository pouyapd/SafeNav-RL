"""
Smoke tests for the PPO-Lagrangian baseline (run: python -m pytest -q experiments/ppo_lagrangian).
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

from ppo_lagrangian import PPOLagrangianTrainer, margin_cost  # noqa: E402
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
