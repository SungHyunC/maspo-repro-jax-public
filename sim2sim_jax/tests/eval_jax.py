"""Evaluate a low-level policy in the JAX env (all episodes in parallel on one device).

Policy: --jax_run DIR (params_*.npz) or --hh_ckpt PATH (an HHMARL checkpoint.pt, e.g. a v3 run).
usage: python tests/eval_jax.py --jax_run runs/jax_cannon_L1_f16 --task cannon --level 1 --model f16 --episodes 2048
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jsbsim  # noqa: E402

from s2s import policy as P  # noqa: E402
from s2s.env import LowLevelEnv  # noqa: E402


def load_policy(a):
    if a.jax_run:
        return P.from_state_dicts(dict(np.load(os.path.join(a.jax_run, "params_actor.npz"))))[0]
    import torch
    ck = torch.load(a.hh_ckpt, map_location="cpu", weights_only=False)
    return P.from_state_dicts({k: v.numpy() for k, v in ck["actors_state_dict"].items()})[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jax_run", default=None)
    ap.add_argument("--hh_ckpt", default=None)
    ap.add_argument("--task", default="cannon")
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--model", default="f16")
    ap.add_argument("--episodes", type=int, default=2048)
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--opp", nargs="*", default=None, help="L3 / L4 opponent policies (see s2s.train --opp)")
    ap.add_argument("--l1_spawn", default="all", choices=["cannon", "all"],
                    help="level-1 spawn 2-14 km behind for every task (all: as the v3 / v4 runs train and as HHMARL "
                         "evaluates them with training_level 1) or for attack only")
    ap.add_argument("--throttle_max", type=float, default=None, help="continuous throttle cap (0.9 = HHMARL)")
    ap.add_argument("--horizon", type=int, default=None, help="decisions per episode (default: the env's 1000)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    pa = load_policy(a)
    from s2s.train import load_actor_any
    opp = [load_actor_any(x) for x in (a.opp or [])] or None
    hkw = {"horizon": a.horizon} if a.horizon else {}
    env = LowLevelEnv(a.task, a.level, a.model, os.path.dirname(jsbsim.__file__), opp_policies=opp,
                      continuous=P.is_continuous(pa), l1_behind_all=a.l1_spawn == "all", throttle_max=a.throttle_max, **hkw)
    N = a.episodes
    reset = jax.jit(jax.vmap(env.reset))
    import functools
    act = jax.vmap(functools.partial(P.sample_actions, deterministic=not a.stochastic), in_axes=(None, 0, 0))

    @jax.jit
    def run_chunk(s, obs, active, ret, length, outcome, key):
        def body(c, _):
            s, obs, active, ret, length, outcome, key = c
            key, k1, k2 = jax.random.split(key, 3)
            acts, _, _ = act(pa, obs, jax.random.split(k1, N))
            s2, obs2, r, term, trunc, info = env.step_batch(s, acts, jax.random.split(k2, N))
            sel = lambda n, o: jnp.where(active.reshape((-1,) + (1,) * (n.ndim - 1)), n, o)
            s = jax.tree_util.tree_map(sel, s2, s)
            obs = sel(obs2, obs)
            ret = ret + jnp.where(active, r, 0.0)
            length = length + active.astype(jnp.int32)
            end = active & (term | trunc)
            o = jnp.stack([info["opp_killed"], info["agent_killed"], info["agent_crashed"], info["opp_crashed"], trunc & ~term], 1)
            outcome = jnp.where(end[:, None], o, outcome)
            active = active & ~(term | trunc)
            return (s, obs, active, ret, length, outcome, key), None
        c, _ = jax.lax.scan(body, (s, obs, active, ret, length, outcome, key), None, length=50)
        return c

    t0 = time.time()
    s, obs = reset(jax.random.split(jax.random.PRNGKey(a.seed), N))
    c = (s, obs, jnp.ones(N, bool), jnp.zeros(N), jnp.zeros(N, jnp.int32), jnp.zeros((N, 5), bool),
         jax.random.PRNGKey(a.seed + 1))
    for _ in range((a.horizon or 1000) // 50):  # 50 decisions per chunk; default 20 x 50 = 1000 (the horizon)
        c = run_chunk(*c)
        if not bool(jnp.any(c[2])):
            break
    _, _, active, ret, length, outcome, _ = c
    outcome = np.asarray(outcome)
    s = {"episodes": N, "opp_killed": float(outcome[:, 0].mean()), "agent_killed": float(outcome[:, 1].mean()),
         "agent_crashed": float(outcome[:, 2].mean()), "opp_crashed": float(outcome[:, 3].mean()),
         "timeout": float(outcome[:, 4].mean()), "mean_return": float(np.mean(np.asarray(ret))),
         "mean_length": float(np.mean(np.asarray(length))), "unfinished": int(np.asarray(active).sum())}
    p = s["opp_killed"]
    s["opp_killed_95ci"] = 1.96 * (p * (1 - p) / N) ** 0.5
    s.update({"sim": "jax", "policy": a.jax_run or a.hh_ckpt, "task": a.task, "level": a.level, "model": a.model,
              "stochastic": a.stochastic, "wall_s": time.time() - t0})
    print(json.dumps(s))
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"summary": s}, f)


if __name__ == "__main__":
    main()
