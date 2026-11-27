"""v4 (continuous actions) actor: JAX Gaussian head vs HHMARL's PyTorch Actor ("continuous", 5) on a paper_spec4
checkpoint, once as saved and once with a random log_std. Compares the mean (= deterministic action), log-prob and
entropy of random actions, and the round trip through s2s.export's checkpoint format.
usage: python tests/parity_policy_v4.py [checkpoint name in HHMARL runs_spec4_smoke, default cannon_L2_f16]
"""
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HH = os.path.join(os.path.dirname(ROOT), "HHMARL_AirCombat")
sys.path.insert(0, ROOT)
sys.path.insert(1, HH)
os.environ["HHMARL_RUNS_DIR"] = os.path.join(HH, "runs_spec4_smoke")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import torch  # noqa: E402
from algorithm.networks import load_actors_from_checkpoint  # noqa: E402
from env.utils import load_pretrained_actors  # noqa: E402

from s2s import policy as P  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "cannon_L2_f16"
ck = load_pretrained_actors(name)
_, actors = load_actors_from_checkpoint(ck, 30, ("continuous", 5), ["f16"])
actor = actors["actor_0"]
rng = np.random.default_rng(0)
X = rng.normal(0, 0.7, (256, 30)).astype(np.float32)
A = rng.normal(0, 1.5, (256, 5)).astype(np.float32)
hi = jax.lax.Precision.HIGHEST
worst = 0.0
for case in ("checkpoint", "random log_std"):
    if case != "checkpoint":
        with torch.no_grad():
            actor.log_std.copy_(torch.as_tensor(rng.uniform(-1.0, 0.5, 5).astype(np.float32)))
    sd = {"actor_0." + k: v.detach().numpy() for k, v in actor.state_dict().items()}
    pa, _ = P.from_state_dicts(sd)
    assert P.is_continuous(pa)
    with torch.no_grad():
        t_mean, _, _, _ = actor.act(torch.as_tensor(X), deterministic=True)
        _, t_lp, t_ent, _ = actor.act(torch.as_tensor(X), action=torch.as_tensor(A))
    j_mean = jax.vmap(lambda o: P.actor_mean(pa, o, hi))(jnp.asarray(X))
    j_det = jax.vmap(lambda o: P.sample_actions(pa, o, jax.random.PRNGKey(0), deterministic=True)[0])(jnp.asarray(X))
    j_lp, j_ent = jax.vmap(lambda o, a: P.logprob_entropy(pa, o, a))(jnp.asarray(X), jnp.asarray(A))
    d = {"mean": np.max(np.abs(np.asarray(j_mean) - t_mean.numpy())),
         "deterministic action": np.max(np.abs(np.asarray(j_det) - t_mean.numpy())),
         "log-prob": np.max(np.abs(np.asarray(j_lp) - t_lp.numpy())),
         "entropy": np.max(np.abs(np.asarray(j_ent) - t_ent.numpy()))}
    worst = max(worst, max(d.values()))
    print(f"{case}: log_std {np.round(sd['actor_0.log_std'], 3).tolist()}  " + "  ".join(f"{k} {v:.2e}" for k, v in d.items()))

# sampling: JAX samples have the policy's mean and std
pa, _ = P.from_state_dicts({"actor_0." + k: v.detach().numpy() for k, v in actor.state_dict().items()})
smp = jax.vmap(lambda k: P.sample_actions(pa, jnp.asarray(X[0]), k)[0])(jax.random.split(jax.random.PRNGKey(1), 200_000))
print(f"sampling: mean err {np.max(np.abs(np.asarray(smp).mean(0) - np.asarray(P.actor_mean(pa, jnp.asarray(X[0]))))):.3f}, "
      f"std {np.asarray(smp).std(0).round(3).tolist()} vs {np.exp(np.asarray(pa['actor_0.log_std'])).round(3).tolist()}")

# export round trip: JAX params -> s2s.export checkpoint -> HHMARL loader -> same deterministic actions
from s2s.export import export  # noqa: E402
from s2s.train import save_json, save_npz  # noqa: E402
tmp = tempfile.mkdtemp(prefix="s2s_v4exp_")
run = os.path.join(tmp, "jaxrun")
os.makedirs(run)
save_npz(os.path.join(run, "params_actor.npz"), P.to_numpy(pa))
save_npz(os.path.join(run, "params_critic.npz"), {k: v.numpy() for k, v in ck["critic_state_dict"].items()})
save_json(os.path.join(run, "meta.json"), {"step": 0, "kl_coef": 0.2, "task": "cannon/L2", "model": "f16",
                                           "algorithm": "spo", "arch": P.ARCH, "continuous": True})
export(run, tmp, "cannon_L2_f16")
os.environ["HHMARL_RUNS_DIR"] = tmp
_, back = load_actors_from_checkpoint(load_pretrained_actors("cannon_L2_f16"), 30, ("continuous", 5), ["f16"])
with torch.no_grad():
    b_mean, _, _, _ = back["actor_0"].act(torch.as_tensor(X), deterministic=True)
de = float(np.max(np.abs(b_mean.numpy() - t_mean.numpy())))
print(f"export round trip: max |deterministic action diff| {de:.2e}")
worst = max(worst, de)
print("PASS" if worst < 1e-4 else "FAIL", f"(worst {worst:.2e})")
