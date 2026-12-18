"""
verify_references.py — numerical check of the corrected trainer against the ORIGINAL code of both reference implementations.

    python experiments/ppo_lagrangian_v2/verify_references.py --omnisafe DIR --ssa DIR

DIR holds unmodified downloads (not stored in this repository):
  omnisafe (commit 93d4975): omnisafe/common/buffer/onpolicy_buffer.py, omnisafe/common/lagrange.py,
                             omnisafe/algorithms/on_policy/naive_lagrange/ppo_lag.py
  openai/safety-starter-agents (master): safe_rl/pg/buffer.py, saved as ssa_buffer.py
The reference buffers receive the same real rollout as our trainer (2048 steps of the expert stage with an untrained policy).
Package imports that the buffers do not need for the calculation are replaced by stubs; the calculation itself is theirs.
Compared: cost GAE, centring, the combined advantage (A_r - lam A_c)/(1 + lam), and the multiplier update.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]


def stub(name, **kw):
    m = types.ModuleType(name)
    m.__dict__.update(kw)
    m.__path__ = []
    sys.modules[name] = m
    return m


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def rollout():
    from ppo_lagrangian_centered import PPOLagrangianTrainer
    from safenav.config import load_config
    import tempfile
    c = load_config(ROOT / "configs/default_config.yaml")
    c["training"]["seed"] = 0
    tr = PPOLagrangianTrainer(c, run_dir=tempfile.mkdtemp(), verbose=False)
    tr._ep_return, tr._ep_length, tr._ep_interventions = 0.0, 0, 0
    obs, _ = tr.env.reset(seed=0)
    obs, _ = tr._collect_rollout(obs)
    with torch.no_grad():
        o = torch.as_tensor(obs, dtype=torch.float32)[None]
        return tr, float(tr.model.get_value(o)), float(tr.cost_value(o))


def stats(x):
    return np.mean(x), np.std(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--omnisafe", required=True)
    ap.add_argument("--ssa", required=True)
    a = ap.parse_args()
    om, ss = Path(a.omnisafe), Path(a.ssa)
    tr, last_v, last_cv = rollout()
    b, n = tr.buffer, tr.rollout_steps
    r, v, done = np.array(b.rewards, float), np.array(b.values, float), np.array(b.dones, float)
    c, cv = tr.costs.astype(float), tr.cvalues.astype(float)
    ends = [i + 1 for i in np.flatnonzero(done)]
    paths = list(zip([0] + ends, ends + [n])) if not ends or ends[-1] != n else list(zip([0] + ends[:-1], ends))
    ours_r = (b.advantages - b.advantages.mean()) / (b.advantages.std() + 1e-8)
    ours_c = tr.cadv - tr.cadv.mean()
    rep = {"rollout_steps": n, "episodes": len(ends), "violating_steps": int((c >= 1).sum())}

    # --- safety-starter-agents: the original CPOBuffer (rewards and values are fed as stored by our buffer; a truncated
    #     episode already carries its bootstrap value in the stored reward and cost, so every finished path ends with value 0)
    stub("safe_rl"), stub("safe_rl.pg")
    stub("safe_rl.pg.trust_region", flat_concat=None)
    stub("safe_rl.utils"), stub("safe_rl.utils.mpi_tools", mpi_statistics_scalar=stats)
    stub("scipy.signal") if "scipy" not in sys.modules else None
    import scipy.signal
    dc = lambda x, d: scipy.signal.lfilter([1], [1, float(-d)], x[::-1], axis=0)[::-1]    # spinup's discount_cumsum   # noqa: E731
    cs = lambda n_, s=None: (n_,) if s is None else (n_, s) if np.isscalar(s) else (n_, *s)                              # noqa: E731
    stub("safe_rl.pg.utils", discount_cumsum=dc, combined_shape=cs, EPS=1e-8, keys_as_sorted_list=lambda d: sorted(d),
         values_as_sorted_list=lambda d: [d[k] for k in sorted(d)])
    B = load(ss / "ssa_buffer.py", "ssa_buffer")
    buf = B.CPOBuffer(n, (1,), (1,), {}, gamma=0.99, lam=0.95, cost_gamma=0.99, cost_lam=0.95)
    for lo, hi in paths:
        for t in range(lo, hi):
            buf.store(np.zeros(1), np.zeros(1), r[t], v[t], c[t], cv[t], 0.0, {})
        fin = hi == n and not done[n - 1]
        buf.finish_path(last_val=last_v if fin else 0, last_cval=last_cv if fin else 0)
    _, _, adv, cadv, *_ = buf.get()
    rep["safety_starter_agents"] = {"max_abs_diff_reward_advantage": float(np.abs(adv - ours_r).max()), "max_abs_diff_cost_advantage": float(np.abs(cadv - ours_c).max())}

    # --- OmniSafe: the original OnPolicyBuffer and Lagrange classes
    class Dist:
        @staticmethod
        def dist_statistics_scalar(x):
            return x.mean(), x.std(unbiased=False)
    for m in ("omnisafe", "omnisafe.common", "omnisafe.common.buffer", "omnisafe.utils"):
        stub(m)
    sys.modules["omnisafe.utils"].distributed = Dist

    class BaseBuffer:                                      # storage only
        def __init__(self, obs_space, act_space, size, device=torch.device("cpu")):
            self.data = {k: torch.zeros(size, dtype=torch.float64) for k in ("obs", "act", "reward", "cost", "done")}
            self._size, self._device = size, device
    stub("omnisafe.common.buffer.base", BaseBuffer=BaseBuffer)
    stub("omnisafe.typing", DEVICE_CPU=torch.device("cpu"), AdvatageEstimator=str, OmnisafeSpace=object)
    stub("omnisafe.utils.math", discount_cumsum=lambda x, d: torch.as_tensor(dc(x.numpy(), d).copy()))
    stub("omnisafe.utils.distributed", **{"dist_statistics_scalar": Dist.dist_statistics_scalar})
    sys.modules["omnisafe.utils"].distributed = sys.modules["omnisafe.utils.distributed"]
    O = load(om / "onpolicy_buffer.py", "onpolicy_buffer")
    ob = O.OnPolicyBuffer(obs_space=None, act_space=None, size=n, gamma=0.99, lam=0.95, lam_c=0.95, advantage_estimator="gae",
                          penalty_coefficient=0.0, standardized_adv_r=True, standardized_adv_c=True)
    for k in list(ob.data):
        ob.data[k] = ob.data[k].double()
    ten = lambda x: torch.as_tensor(float(x), dtype=torch.float64)                                                       # noqa: E731
    for lo, hi in paths:
        for t in range(lo, hi):
            ob.store(obs=ten(0), act=ten(0), reward=ten(r[t]), cost=ten(c[t]), value_r=ten(v[t]), value_c=ten(cv[t]), logp=ten(0))
        fin = hi == n and not done[n - 1]
        ob.finish_path(torch.tensor([last_v if fin else 0.0], dtype=torch.float64), torch.tensor([last_cv if fin else 0.0], dtype=torch.float64))
    d = ob.get()
    rep["omnisafe_buffer"] = {"max_abs_diff_reward_advantage": float(np.abs(d["adv_r"].numpy() - ours_r).max()),
                              "max_abs_diff_cost_advantage": float(np.abs(d["adv_c"].numpy() - ours_c).max())}

    L = load(om / "lagrange.py", "omni_lagrange").Lagrange(cost_limit=0.0, lagrangian_multiplier_init=0.001, lambda_lr=0.035, lambda_optimizer="Adam")
    jc, worst = np.random.default_rng(0).gamma(1.0, 3.0, 489) * (np.random.default_rng(1).random(489) > 0.4), 0.0
    for j in jc:                                           # 489 updates = one full training run, 40 % of them with zero cost
        L.update_lagrange_multiplier(float(j))
        worst = max(worst, abs(tr.update_lagrange_multiplier(float(j)) - float(L.lagrangian_multiplier.item())))
    rep["omnisafe_multiplier"] = {"updates": len(jc), "max_abs_diff": worst, "final": float(L.lagrangian_multiplier.item())}

    src = (om / "ppo_lag.py").read_text(encoding="utf-8")
    assert "return (adv_r - penalty * adv_c) / (1 + penalty)" in src
    lam = 2.0
    theirs = (d["adv_r"].numpy() - lam * d["adv_c"].numpy()) / (1 + lam)
    rep["combined_advantage_lambda_2"] = {"max_abs_diff": float(np.abs(theirs - (ours_r - lam * ours_c) / (1 + lam)).max())}
    v1 = (tr.cadv - tr.cadv.mean()) / (tr.cadv.std() + 1e-8)
    rep["version_1_for_comparison"] = {"std_of_cost_advantage_reference": float(ours_c.std()), "max_abs_diff_cost_advantage": float(np.abs(v1 - d["adv_c"].numpy()).max())}
    tol = 1e-4
    rep["pass"] = bool(max(x for k in ("safety_starter_agents", "omnisafe_buffer") for x in rep[k].values()) < tol and worst < 1e-5 and rep["combined_advantage_lambda_2"]["max_abs_diff"] < tol)
    rep["sha256_of_reference_files"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (om / "onpolicy_buffer.py", om / "vector_onpolicy_buffer.py", om / "lagrange.py", om / "ppo_lag.py", ss / "ssa_buffer.py")}
    (HERE / "reference_check.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
