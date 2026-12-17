"""
cost_advantage_scale.py — how much does dividing the cost advantage by its standard deviation change the PPO-Lagrangian penalty?

Diagnostic on stored checkpoints only; nothing is trained. The final policies are rolled out (sampled actions, expert
stage, no filter) for one rollout of 2048 steps, with the final cost critic, exactly as in training. Two weights follow:
  implemented: (A_r_std - lam * (A_c - mean) / std) / (1 + lam)
  OmniSafe / safety-starter-agents: (A_r_std - lam * (A_c - mean)) / (1 + lam)
The cost critic is stored only for the end of training, so only that point can be measured directly. For the rest of
training, sqrt(2 * cost_value_loss) from lagrangian.csv is reported as a rough scale of the cost-critic error.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from safenav.agents.actor_critic import build_mlp            # noqa: E402
from safenav.agents.policy import PPOPolicy                  # noqa: E402
from safenav.config import get_stage, load_config            # noqa: E402
from safenav.factory import make_env                         # noqa: E402
from safenav.safety.cbf_filter import CBFSafetyFilter        # noqa: E402

RUNS = ROOT / "experiments/ppo_lagrangian/runs"
N, G, LAM = 2048, 0.99, 0.95


def gae(x, v, done, last):
    adv, run = np.zeros(len(x)), 0.0
    for t in reversed(range(len(x))):
        nv, nt = (last if t == len(x) - 1 else v[t + 1]), 1.0 - done[t]
        run = x[t] + G * nv * nt - v[t] + G * LAM * nt * run
        adv[t] = run
    return adv


def main():
    torch.set_num_threads(1)
    cfg = load_config(ROOT / "configs/default_config.yaml")
    barrier, rows = CBFSafetyFilter.from_config(cfg), []
    for s in range(5):
        ck = RUNS / f"seed_{s}/checkpoints"
        pol = PPOPolicy.from_checkpoint(str(ck / "final.pt"), deterministic=False)
        lag = torch.load(ck / "lagrangian_final.pt", map_location="cpu", weights_only=False)
        for rep in range(5):                                  # 5 independent rollouts per agent
            env = make_env(cfg, task=get_stage(cfg, "expert"), safety_filter=False)
            critic = build_mlp(input_dim=env.observation_space.shape[0], hidden_dims=[256, 256], output_dim=1, activation="tanh")
            critic.load_state_dict(lag["cost_critic"])
            V = lambda o: float(critic(torch.as_tensor(o, dtype=torch.float32)[None]).item())
            pol.reset(seed=1000 * s + rep)
            obs, _ = env.reset(seed=12_000_000 + 10_000 * s + 1000 * rep)
            c, v, d, true = [], [], [], []
            with torch.no_grad():
                for _ in range(N):
                    v.append(V(obs))
                    obs, _, term, trunc, _ = env.step(np.asarray(pol.act(obs), dtype=float))
                    b = env.unwrapped
                    cost = float(barrier.barriers(b.robot_pos, b.robot_theta, b.obstacle_map.obstacles)[0].min() < 0)
                    true.append(cost)
                    c.append(cost + (G * V(obs) if trunc and not term else 0.0))
                    d.append(float(term or trunc))
                    if d[-1]:
                        obs, _ = env.reset()
                a = gae(np.array(c), np.array(v), np.array(d), V(obs))
            lam = float(lag["lagrange"])
            rows.append({"seed": s, "rollout": rep, "lambda": lam, "cost_steps": int(sum(true)), "std_cost_advantage": a.std(),
                         "amplification": 1 / a.std(), "cost_share_of_gradient_signal_implemented": lam / (1 + lam),
                         "cost_to_reward_ratio_implemented": lam, "cost_to_reward_ratio_omnisafe": lam * a.std()})
    r = pd.DataFrame(rows)
    out = ROOT / "experiments/revision5_audits/ppo_lagrangian"
    out.mkdir(exist_ok=True)
    r.round(5).to_csv(out / "cost_advantage_scale_final.csv", index=False)
    print(r.round(4).to_string())
    tr = []
    for s in range(5):
        l, p = (pd.read_csv(RUNS / f"seed_{s}/{f}.csv") for f in ("lagrangian", "progress"))
        l["bin"] = pd.cut(l.timestep, [0, 50_000, 100_352, 151_552, 250_000, 500_000, 750_000, 1_100_000],
                          labels=["0-50k", "50-100k", "100-152k", "152-250k", "250-500k", "500-750k", "750k-1M"])
        l["critic_rmse"], l["zero_cost_rollout"], l["entropy"] = np.sqrt(2 * l.cost_value_loss), l.ep_cost_mean == 0, p.entropy
        g = l.groupby("bin", observed=True)[["lagrange_multiplier", "ep_cost_mean", "critic_rmse", "zero_cost_rollout", "entropy"]].mean()
        tr.append(g.assign(seed=s).reset_index())
    t = pd.concat(tr)
    t.round(4).to_csv(out / "training_by_phase.csv", index=False)
    print(t.groupby("bin", observed=True).mean(numeric_only=True).round(3).to_string())
    u = [pd.read_csv(ROOT / f"results/training_logs/unfiltered/seed_{s}/progress.csv").entropy.iloc[[48, -1]].tolist() for s in range(5)]
    print("PPO (U) entropy at about 100k and at the end:", np.round(u, 2).tolist())
    (out / "note.json").write_text(json.dumps({"rollout_steps": N, "rollouts_per_agent": 5, "env_seeds": "12,000,000 + 10,000 s + 1,000 r"}), encoding="utf-8")


if __name__ == "__main__":
    main()
