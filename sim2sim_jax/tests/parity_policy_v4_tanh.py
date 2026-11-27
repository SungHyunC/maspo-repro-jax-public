"""v4 tanh-bounded-mean actor (10-13 fix): JAX (s2s.policy with the "actor_0.tanh_mean" marker) vs HHMARL's PyTorch
Actor(tanh_mean=True) with the same random weights (log_std set to random values): mean / deterministic action,
log-prob and entropy of random actions; then the round trip JAX params -> s2s.export checkpoint -> HHMARL loader
(which detects the marker) -> same deterministic actions.
usage: python tests/parity_policy_v4_tanh.py
"""
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HH = os.path.join(os.path.dirname(ROOT), "HHMARL_AirCombat")
sys.path.insert(0, ROOT)
sys.path.insert(1, HH)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import torch  # noqa: E402
from algorithm.networks import build_actor_critic, load_actors_from_checkpoint  # noqa: E402
from args import Args  # noqa: E402
from env.utils import load_pretrained_actors  # noqa: E402

from s2s import policy as P  # noqa: E402
from s2s.export import export  # noqa: E402
from s2s.train import save_json, save_npz  # noqa: E402

torch.manual_seed(0)
a = Args()
for k, v in P.ARCH.items():
    setattr(a, k, v)
a.critic_hidden_dim, a.critic_num_layers, a.normalize_popart, a.tanh_mean = 200, 1, False, True
a.obs_segments, a.state_segments = list(P.SEGMENTS), list(P.SEGMENTS)
actors, critic = build_actor_critic(a, 30, ("continuous", 5), 30, 1, torch.device("cpu"))
actor = actors["actor_0"]
rng = np.random.default_rng(0)
with torch.no_grad():
    actor.output.weight.mul_(30.0)                    # push the pre-tanh mean beyond +-1 to exercise the bound
    actor.log_std.copy_(torch.as_tensor(rng.uniform(-1.5, 0.5, 5).astype(np.float32)))
sd = {"actor_0." + k: v.detach().numpy() for k, v in actor.state_dict().items()}
assert "actor_0.tanh_mean" in sd
pa, _ = P.from_state_dicts(sd)
X = rng.normal(0, 0.7, (256, 30)).astype(np.float32)
A = rng.normal(0, 1.2, (256, 5)).astype(np.float32)
with torch.no_grad():
    t_mean, _, _, _ = actor.act(torch.as_tensor(X), deterministic=True)
    _, t_lp, t_ent, _ = actor.act(torch.as_tensor(X), action=torch.as_tensor(A))
hi = jax.lax.Precision.HIGHEST
j_mean = jax.vmap(lambda o: P.actor_mean(pa, o, hi))(jnp.asarray(X))
j_lp, j_ent = jax.vmap(lambda o, x: P.logprob_entropy(pa, o, x))(jnp.asarray(X), jnp.asarray(A))
d = {"mean": np.max(np.abs(np.asarray(j_mean) - t_mean.numpy())),          # float32: relative error for the log-prob
     "log-prob (rel)": np.max(np.abs(np.asarray(j_lp) - t_lp.numpy()) / np.maximum(1.0, np.abs(t_lp.numpy()))),
     "entropy": np.max(np.abs(np.asarray(j_ent) - t_ent.numpy()))}
print("JAX vs PyTorch: " + "  ".join(f"{k} {v:.2e}" for k, v in d.items()),
      f"| |mean| max {np.abs(t_mean.numpy()).max():.3f} (bounded), share saturated {np.mean(np.abs(t_mean.numpy()) > 0.99):.2f}")
tmp = tempfile.mkdtemp(prefix="s2s_tanh_")
run = os.path.join(tmp, "jaxrun")
os.makedirs(run)
save_npz(os.path.join(run, "params_actor.npz"), P.to_numpy(pa))
save_npz(os.path.join(run, "params_critic.npz"), {k: v.detach().numpy() for k, v in critic.state_dict().items()})
save_json(os.path.join(run, "meta.json"), {"step": 0, "kl_coef": 0.2, "task": "cannon/L1", "model": "f16",
                                           "algorithm": "spo", "arch": P.ARCH, "continuous": True})
export(run, tmp, "cannon_L1_f16")
os.environ["HHMARL_RUNS_DIR"] = tmp
_, back = load_actors_from_checkpoint(load_pretrained_actors("cannon_L1_f16"), 30, ("continuous", 5), ["f16"])
with torch.no_grad():
    b_mean, _, _, _ = back["actor_0"].act(torch.as_tensor(X), deterministic=True)
de = float(np.max(np.abs(b_mean.numpy() - t_mean.numpy())))
print(f"export round trip: marker detected {hasattr(back['actor_0'], 'tanh_mean')}, max |action diff| {de:.2e}")
worst = max(max(d.values()), de)
print("PASS" if worst < 1e-4 and hasattr(back["actor_0"], "tanh_mean") else "FAIL", f"(worst {worst:.2e})")
