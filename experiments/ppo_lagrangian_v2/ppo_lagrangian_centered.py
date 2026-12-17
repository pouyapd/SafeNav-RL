r"""
ppo_lagrangian_centered.py — PPO-Lagrangian (CMDP) baseline for SafeNav-RL, corrected version (v2).

Difference from the superseded version 1 (experiments/ppo_lagrangian/ppo_lagrangian.py): the cost advantage is centred
but NOT divided by its standard deviation, as in OmniSafe and safety-starter-agents. No other functional line changed
(see PROTOCOL_AMENDMENT.md).

It reuses the existing PPO trainer (safenav/training/ppo_trainer.py) unchanged: same environment, observation
and action spaces, task reward, curriculum, network sizes, PPO hyperparameters, validation and checkpoint rule.
It adds only what PPO-Lagrangian needs:

  * a per-step safety cost  c_t = 1[ min_k h_k(p_{t+1}) < 0 ],
    i.e. the next position leaves the margin set S that the paper's CBF filter enforces (obstacle barriers with
    the 0.3 m margin, wall barriers with the 0.1 m margin; a collision or leaving the workspace is always such a
    step). The barriers are computed with the repository's CBFSafetyFilter.barriers, so the definition is
    identical to the filter's. The filter itself is NOT applied during training (design M8 of
    research/EXPERIMENT_PLAN.md: "PPO-Lagrangian (no filter in training)");
  * a cost critic V_c (separate MLP, same architecture as the reward critic) and cost GAE (gamma_c, lambda_c);
  * the Lagrangian policy objective with the combined advantage  (A_r - lam * A_c) / (1 + lam)
    (as in OmniSafe's PPOLag, commit 93d4975), reward advantages normalised as in the PPO baseline and cost
    advantages centred only (what OmniSafe's option standardized_cost_adv = True does);
  * a non-negative multiplier lam, updated once per rollout BEFORE the policy update by Adam on the loss
    -lam * (J_c - d), then clamped at 0, where J_c is the mean episode cost of the episodes that ended in
    the rollout and d the cost budget per episode (OmniSafe Lagrange.update_lagrange_multiplier).

Budget. The paper's safety requirement is "never leave S" (the filter guarantees c_t = 0 at every step), which
corresponds to d = 0 cost per episode. That is the default here. With d = 0 the term J_c - d is never negative,
so lam can only grow or stay; this is a known property of a zero budget, reported, not hidden. Any d > 0 is a
scientific choice that the paper's methodology does not fix (see the feasibility report).
"""

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from safenav.agents.actor_critic import build_mlp  # noqa: E402
from safenav.safety.cbf_filter import CBFSafetyFilter  # noqa: E402
from safenav.training.callbacks import _CsvLog, write_json  # noqa: E402
from safenav.training.ppo_trainer import PPOTrainer  # noqa: E402

LAG_FIELDS = ["update", "timestep", "lagrange_multiplier", "ep_cost_mean", "episodes_in_rollout",
              "cost_rate", "cost_value_loss", "cost_explained_variance", "lambda_lr", "cost_limit"]


def margin_cost(barrier_fn: CBFSafetyFilter, base_env) -> float:
    """1.0 if the current robot position lies outside the margin set S (some barrier < 0), else 0.0."""
    h, _ = barrier_fn.barriers(base_env.robot_pos, base_env.robot_theta, base_env.obstacle_map.obstacles)
    return float(h.size > 0 and float(h.min()) < 0.0)


class PPOLagrangianTrainer(PPOTrainer):
    """PPO-Lagrangian on top of the unchanged PPOTrainer (no safety filter in training)."""

    def __init__(self, config: Dict[str, Any], run_dir: Optional[str] = None, verbose: bool = True,
                 resume: bool = False, cost_limit: float = 0.0, lagrangian_multiplier_init: float = 0.001,
                 lambda_lr: float = 0.035, cost_gamma: float = 0.99, cost_gae_lambda: float = 0.95):
        # attributes needed by _ensure_cost_parts(), which super().__init__ may call via _restore()
        self.cost_limit = float(cost_limit)
        self.lambda_init = float(lagrangian_multiplier_init)
        self.lambda_lr = float(lambda_lr)
        self.cost_gamma = float(cost_gamma)
        self.cost_gae_lambda = float(cost_gae_lambda)
        self._cost_ready = False
        super().__init__(config, run_dir=run_dir, safety_filter=False, verbose=verbose, resume=resume)
        self._ensure_cost_parts()
        # barriers exactly as the filter computes them (the filter is not applied)
        self.barrier_fn = CBFSafetyFilter.from_config(config)
        self._ep_cost = 0.0 if self._resume_state is None else float(self._resume_state["lagrangian"]["ep_cost"])
        resume_after = self.logger.total_timesteps if self._resume_state is not None else None
        self.lag_log = _CsvLog(self.run_dir / "lagrangian.csv", LAG_FIELDS, resume_after)
        if self._resume_state is None:
            write_json(self.run_dir / "lagrangian_config.json", {
                "cost": "c_t = 1[min_k h_k(p_{t+1}) < 0] (margin set S of the CBF filter; filter not applied)",
                "cost_limit_per_episode": self.cost_limit, "lagrangian_multiplier_init": self.lambda_init,
                "lambda_lr": self.lambda_lr, "lambda_optimizer": "Adam", "cost_gamma": self.cost_gamma,
                "cost_gae_lambda": self.cost_gae_lambda,
                "advantage": "(A_r - lam*A_c)/(1+lam); A_r normalised, A_c centred (not rescaled)",
                "safety_filter_in_training": False})

    # ── cost critic, cost buffer and multiplier ──────────────────────────────
    def _ensure_cost_parts(self) -> None:
        if self._cost_ready:
            return
        net = self.config.get("network", {})
        obs_dim = self.env.observation_space.shape[0]
        self.cost_critic = build_mlp(input_dim=obs_dim, hidden_dims=list(net.get("hidden_dims", [256, 256])),
                                     output_dim=1, activation=net.get("activation", "tanh")).to(self.device)
        for layer in self.cost_critic:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.constant_(layer.bias, 0.0)
        self.optimizer.add_param_group({"params": self.cost_critic.parameters()})
        self.lagrange = nn.Parameter(torch.tensor(self.lambda_init, dtype=torch.float32), requires_grad=True)
        self.lambda_optimizer = optim.Adam([self.lagrange], lr=self.lambda_lr)
        n = self.rollout_steps
        self.costs = np.zeros(n, dtype=np.float32)
        self.cvalues = np.zeros(n, dtype=np.float32)
        self.cadv = np.zeros(n, dtype=np.float32)
        self.creturns = np.zeros(n, dtype=np.float32)
        self._cost_ready = True

    def cost_value(self, obs_t: torch.Tensor) -> torch.Tensor:
        return self.cost_critic(obs_t).squeeze(-1)

    def update_lagrange_multiplier(self, ep_cost_mean: float) -> float:
        """Adam step on -lam * (J_c - d), then clamp lam >= 0 (OmniSafe Lagrange)."""
        self.lambda_optimizer.zero_grad()
        loss = -self.lagrange * (ep_cost_mean - self.cost_limit)
        loss.backward()
        self.lambda_optimizer.step()
        self.lagrange.data.clamp_(0.0)
        return float(self.lagrange.item())

    # ── rollout: as PPOTrainer._collect_rollout, plus cost, cost value and episode cost ──
    def _collect_rollout(self, obs: np.ndarray):
        self.buffer.reset()
        self.model.eval()
        self.cost_critic.eval()
        base = self.env.unwrapped
        ep_costs: List[float] = []
        for i in range(self.rollout_steps):
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                action_tensor, log_prob, value = self.model(obs_tensor)
                cvalue = self.cost_value(obs_tensor).item()
            action = action_tensor.squeeze(0).cpu().numpy()
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            cost = margin_cost(self.barrier_fn, base)      # state after the step, before any reset
            self.logger.total_timesteps += 1
            stored_reward, stored_cost = reward, cost
            if truncated and not terminated:
                with torch.no_grad():
                    next_t = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                    stored_reward = reward + self.gamma * self.model.get_value(next_t).item()
                    stored_cost = cost + self.cost_gamma * self.cost_value(next_t).item()
            done = terminated or truncated
            self.buffer.add(obs=obs, action=action, reward=stored_reward, done=done, value=value.item(),
                            log_prob=log_prob.item())
            self.costs[i], self.cvalues[i] = stored_cost, cvalue
            self._ep_return += reward
            self._ep_length += 1
            self._ep_cost += cost
            if done:
                stage = self.curriculum.stage_name if self.curriculum else "fixed"
                self.logger.log_episode(self._ep_return, self._ep_length, info, stage=stage, interventions=0)
                if self.curriculum is not None:
                    if self.curriculum.record_outcome(info.get("goal_reached", False)) and self.verbose:
                        print(f"[Curriculum] advanced to '{self.curriculum.stage_name}' "
                              f"at step {self.logger.total_timesteps:,}")
                ep_costs.append(self._ep_cost)
                obs, _ = self.env.reset()
                self._ep_return, self._ep_length, self._ep_interventions, self._ep_cost = 0.0, 0, 0, 0.0
            else:
                obs = next_obs
        with torch.no_grad():
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            last_value = self.model.get_value(obs_tensor).item()
            last_cvalue = self.cost_value(obs_tensor).item()
        self.buffer.compute_advantages(last_value=last_value)
        self._compute_cost_advantages(last_cvalue)
        self._rollout_ep_costs = ep_costs
        return obs, {"intervention_rate": 0.0, "correction_penalty_mean": 0.0, "filter_gap_sq_mean": 0.0}

    def _compute_cost_advantages(self, last_cvalue: float) -> None:
        last_gae = 0.0
        dones = self.buffer.dones
        n = self.rollout_steps
        for t in reversed(range(n)):
            nonterm = 1.0 - dones[t]
            next_v = last_cvalue if t == n - 1 else self.cvalues[t + 1]
            delta = self.costs[t] + self.cost_gamma * next_v * nonterm - self.cvalues[t]
            last_gae = delta + self.cost_gamma * self.cost_gae_lambda * nonterm * last_gae
            self.cadv[t] = last_gae
        self.creturns = self.cadv + self.cvalues

    # ── update: multiplier first, then PPO with the combined advantage ─────
    def _ppo_update(self) -> Dict[str, float]:
        ep_costs = self._rollout_ep_costs
        # J_c: mean cost of the episodes that ended in this rollout; if none ended, the cost rate of the
        # rollout times the mean episode length is not used - the multiplier is simply not updated.
        if ep_costs:
            jc = float(np.mean(ep_costs))
            lam = self.update_lagrange_multiplier(jc)
        else:
            jc, lam = float("nan"), float(self.lagrange.item())
        self.model.train()
        self.cost_critic.train()
        b = self.buffer
        n = self.rollout_steps
        adv_r = (b.advantages - b.advantages.mean()) / (b.advantages.std() + 1e-8)
        adv_c = self.cadv - self.cadv.mean()
        adv = (adv_r - lam * adv_c) / (1.0 + lam)
        logs = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clip_fraction": [],
                "cost_value_loss": []}
        params = list(self.model.parameters()) + list(self.cost_critic.parameters())
        stop = False
        for _ in range(self.n_epochs):
            idx_all = b._rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = idx_all[start:start + self.batch_size]
                obs_b = torch.tensor(b.observations[idx], device=self.device)
                act_b = torch.tensor(b.actions[idx], device=self.device)
                old_lp = torch.tensor(b.log_probs[idx], device=self.device)
                adv_b = torch.tensor(adv[idx], device=self.device)
                ret_b = torch.tensor(b.returns[idx], device=self.device)
                cret_b = torch.tensor(self.creturns[idx], device=self.device)
                log_probs, entropy, values = self.model.evaluate_actions(obs_b, act_b)
                log_ratio = log_probs - old_lp
                ratio = torch.exp(log_ratio)
                surr1 = ratio * adv_b
                surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * adv_b
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = 0.5 * nn.functional.mse_loss(values, ret_b)
                cvalue_loss = 0.5 * nn.functional.mse_loss(self.cost_value(obs_b), cret_b)
                entropy_mean = entropy.mean()
                loss = (policy_loss + self.value_loss_coef * (value_loss + cvalue_loss)
                        - self.entropy_coef * entropy_mean)
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, self.max_grad_norm)
                self.optimizer.step()
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    clip_frac = (torch.abs(ratio - 1.0) > self.clip_epsilon).float().mean().item()
                for k, v in (("policy_loss", policy_loss.item()), ("value_loss", value_loss.item()),
                             ("entropy", entropy_mean.item()), ("approx_kl", approx_kl),
                             ("clip_fraction", clip_frac), ("cost_value_loss", cvalue_loss.item())):
                    logs[k].append(v)
                if self.target_kl is not None and approx_kl > 1.5 * float(self.target_kl):
                    stop = True
                    break
            if stop:
                break
        out = {k: float(np.mean(v)) for k, v in logs.items()}
        var_ret = float(np.var(b.returns))
        out["explained_variance"] = float(1.0 - np.var(b.returns - b.values) / var_ret) if var_ret > 1e-12 else 0.0
        var_c = float(np.var(self.creturns))
        cev = float(1.0 - np.var(self.creturns - self.cvalues) / var_c) if var_c > 1e-12 else 0.0
        self._update_index = getattr(self, "_update_index", 0) + 1
        self.lag_log.write({"update": self._update_index, "timestep": self.logger.total_timesteps,
                            "lagrange_multiplier": lam, "ep_cost_mean": jc, "episodes_in_rollout": len(ep_costs),
                            "cost_rate": float(self.costs.mean()), "cost_value_loss": out["cost_value_loss"],
                            "cost_explained_variance": cev, "lambda_lr": self.lambda_lr,
                            "cost_limit": self.cost_limit})
        return out

    # ── exact resumption: base state plus cost critic, multiplier and its optimiser ──
    def _save_resume(self, update, obs, next_eval, next_resume, elapsed) -> None:
        self._update_index = update
        super()._save_resume(update, obs, next_eval, next_resume, elapsed)
        state = torch.load(self.resume_path, map_location="cpu", weights_only=False)
        state["lagrangian"] = {"cost_critic": self.cost_critic.state_dict(), "lagrange": float(self.lagrange.item()),
                               "lambda_optimizer": self.lambda_optimizer.state_dict(), "ep_cost": self._ep_cost}
        tmp = self.resume_path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(self.resume_path)

    def _restore(self, state: Dict[str, Any]) -> None:
        self._ensure_cost_parts()
        super()._restore(state)
        lag = state["lagrangian"]
        self.cost_critic.load_state_dict(lag["cost_critic"])
        self.lagrange.data.fill_(float(lag["lagrange"]))
        self.lambda_optimizer.load_state_dict(lag["lambda_optimizer"])
        self._update_index = int(state["loop"]["update"])

    def train(self, stop_after_updates: Optional[int] = None) -> Dict[str, Any]:
        out = super().train(stop_after_updates=stop_after_updates)
        torch.save({"cost_critic": self.cost_critic.state_dict(), "lagrange": float(self.lagrange.item())},
                   self.run_dir / "checkpoints" / "lagrangian_final.pt")
        self.lag_log.close()
        return out
