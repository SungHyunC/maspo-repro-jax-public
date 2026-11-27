"""Trainer parity (control experiment, user 2026-10-19): does the JAX trainer (s2s/train.py) update a v4 skill exactly
like HHMARL's PyTorch learner (algorithm/learner.py with --preset paper, config set paper4)?

Both start from the same weights (HHMARL's initialization copied into JAX) and get the same rollout batch (20 envs x 300
steps of synthetic observations, actions sampled from the policy, its log-probs and values, random rewards, true
terminations and time-limit truncations with their bootstrap values). Compared:
  1. GAE: standardized advantages and lambda-returns
  2. one gradient step on the whole batch (1 epoch, 1 minibatch): losses, KL and the updated weights
  3. a full paper update (30 epochs x 24 minibatches of 256, last one 112) with the JAX trainer's own minibatch
     permutations fed to HHMARL's torch.randperm: per-minibatch losses / KL, final weights, policy outputs, KL coefficient
CPU, float32. usage: CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu .venv/bin/python tests/parity_trainer_v4.py
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HH = os.path.join(os.path.dirname(ROOT), "HHMARL_AirCombat")
sys.path.insert(0, ROOT)
sys.path.insert(1, HH)
os.chdir(HH)                                    # HHMARL resolves its configs from the working directory
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import torch  # noqa: E402

import types  # noqa: E402
import importlib.machinery  # noqa: E402
for _name in ("tyro", "tqdm"):   # HHMARL's CLI parser and progress bar, only used by train.py's __main__
    if _name not in sys.modules:
        _m = types.ModuleType(_name)
        _m.__spec__ = importlib.machinery.ModuleSpec(_name, None)   # torch._dynamo looks module specs up
        _m.tqdm = object
        sys.modules[_name] = _m
from args import Args  # noqa: E402
from train import process_args  # noqa: E402
from algorithm.learner import Learner  # noqa: E402

from s2s import policy as P  # noqa: E402
from s2s.train import Trainer  # noqa: E402

torch.set_num_threads(4)
T, E, OBS, ACT = 300, 20, 30, 5


class FakeWorker:
    """Stands in for an HHMARL env worker: the learner only asks for the env info and an initial reset here."""
    INFO = {"obs_size": OBS, "state_size": OBS, "action_size": [ACT], "n_agents": 1, "action_space": ("continuous", ACT),
            "obs_segments": [17, 13], "state_segments": [17, 13], "agent_models": ["f16"]}

    def __init__(self):
        self.msg = None

    def send(self, msg):
        self.msg = msg

    def recv(self):
        if self.msg[0] == "get_env_info":
            return dict(self.INFO)
        return {"obs": np.zeros((1, OBS), np.float32), "state": np.zeros(OBS, np.float32)}


def hh_learner(epochs, minibatch):
    a = Args()
    a.task, a.level, a.algorithm, a.preset, a.config_set = "cannon", 1, "spo", "paper", "paper4"
    a.num_envs, a.seed, a.cuda, a.torch_compile = E, 1, False, False
    args, _, device = process_args(a)
    assert args.batch_size == T * E and args.minibatch_size == 256 and args.train_epochs == 30, \
        (args.batch_size, args.minibatch_size, args.train_epochs)
    assert args.tanh_mean and args.max_log_std == 0.0, "config set paper4 must give the v4 actor (tanh mean, std <= 1)"
    args.train_epochs, args.minibatch_size = epochs, minibatch
    return Learner(args, device, [FakeWorker() for _ in range(E)]), args


def jax_trainer(epochs, minibatch):
    import jsbsim
    cfg = argparse.Namespace(
        task="cannon", level=1, model="f16", l1_spawn="all", continuous=True, tanh_mean=True, max_log_std=0.0,
        algo="spo", num_envs=E, rollout=T, minibatch=minibatch, epochs=epochs, gamma=0.995, lam=0.95, eps=0.25,
        vf_coef=0.9, vf_clip=10.0, kl_coef=0.2, kl_target=0.025, lr0=1e-4, lr1=1e-5, lr_steps=15_000_000, ent0=0.05,
        ent1=0.0, ent_steps=3_000_000, kl_stop=0.0, opp=None, throttle_max=None, seed=1)
    return Trainer(cfg, os.path.dirname(jsbsim.__file__))


def params_of(learner):
    pa = {"actor_0." + k: v.detach().numpy().copy() for k, v in learner.actors["actor_0"].state_dict().items()}
    pc = {k: v.detach().numpy().copy() for k, v in learner.critic.state_dict().items()}
    return pa, pc


def make_batch(learner, rng):
    """Synthetic rollout in HHMARL's buffer layout; actions / log-probs / values from the (identical) initial policy."""
    obs = rng.normal(0, 0.7, (T, E, OBS)).astype(np.float32)
    with torch.no_grad():
        flat = torch.as_tensor(obs.reshape(-1, OBS))
        act, logp, _, _ = learner.actors["actor_0"].act(flat)
        val, _ = learner.critic(flat)
    act = act.numpy().reshape(T, E, ACT)
    logp = logp.numpy().reshape(T, E)
    val = val.numpy().reshape(T, E)
    rew = (rng.normal(0, 0.3, (T, E)) + (rng.random((T, E)) < 0.01) * rng.choice([-5.0, 8.0], (T, E))).astype(np.float32)
    term = rng.random((T, E)) < 0.004
    trunc = (rng.random((T, E)) < 0.003) & ~term
    nxt_obs = rng.normal(0, 0.7, (T, E, OBS)).astype(np.float32)       # observation after a truncated step
    last_obs = rng.normal(0, 0.7, (E, OBS)).astype(np.float32)         # observation after the batch (bootstrap)
    with torch.no_grad():
        v_final = learner.critic(torch.as_tensor(nxt_obs.reshape(-1, OBS)))[0].numpy().reshape(T, E)
        last_val = learner.critic(torch.as_tensor(last_obs))[0].numpy().reshape(E)
    v_final = np.where(trunc, v_final, 0.0).astype(np.float32)
    return dict(obs=obs, act=act, logp=logp, val=val, rew=rew, term=term, trunc=trunc, v_final=v_final,
                last_obs=last_obs, last_val=last_val)


def hh_fill(learner, b):
    """Writes the batch into HHMARL's rollout buffer as collect_rollout does, then runs its compute_advantages."""
    rb = learner.rb
    rb.reset()
    for t in range(T):
        rb.add_step(t, E, torch.as_tensor(b["obs"][t][:, None]), torch.as_tensor(b["act"][t][:, None]),
                    torch.as_tensor(b["logp"][t][:, None]), b["rew"][t][:, None], torch.as_tensor(b["obs"][t]), None,
                    b["term"][t].astype(np.float32), b["trunc"][t].astype(np.float32),
                    torch.as_tensor(b["val"][t][:, None]), np.ones((E, 1), np.float32),
                    agent_terminals=b["term"][t].astype(np.float32)[:, None])
    rb.terminal_values[:, :, 0] = torch.as_tensor(b["v_final"])
    learner.current_states[:] = b["last_obs"]
    learner._rollout_steps_written = T
    return learner.compute_advantages()


def jax_traj(b):
    return {"obs": jnp.asarray(b["obs"]), "act": jnp.asarray(b["act"]), "logp": jnp.asarray(b["logp"]),
            "val": jnp.asarray(b["val"]), "rew": jnp.asarray(b["rew"]), "term": jnp.asarray(b["term"]),
            "trunc": jnp.asarray(b["trunc"]), "v_final": jnp.asarray(b["v_final"])}


def maxdiff(pa_t, pa_j):
    return max(float(np.max(np.abs(np.asarray(pa_j[k]) - pa_t[k]))) for k in pa_t)


def run(epochs, minibatch, label, check_kl=False):
    torch.manual_seed(0)
    learner, args = hh_learner(epochs, minibatch)
    learner.kl_coef = 0.2
    learner.set_learning_rates(1e-4, 1e-4)
    pa0, pc0 = params_of(learner)
    b = make_batch(learner, np.random.default_rng(1))
    flat = hh_fill(learner, b)
    tr = jax_trainer(epochs, minibatch)
    traj = jax_traj(b)
    adv_j, ret_j = tr._gae(traj, jnp.asarray(b["last_val"]))
    res = {}
    res["GAE advantages (standardized)"] = float(np.max(np.abs(np.asarray(adv_j).reshape(-1) - flat.advantages.numpy().reshape(-1))))
    res["GAE returns (rel)"] = float(np.max(np.abs(np.asarray(ret_j).reshape(-1) - flat.returns.numpy().reshape(-1))
                                            / np.maximum(1.0, np.abs(flat.returns.numpy().reshape(-1)))))
    # the JAX trainer's own minibatch order, fed to HHMARL's torch.randperm
    key = jax.random.PRNGKey(123)
    perms = [np.asarray(jax.random.permutation(k, T * E)) for k in jax.random.split(key, epochs)]
    it = iter(perms)
    real_randperm = torch.randperm
    torch.randperm = lambda n, device=None, **kw: torch.as_tensor(next(it), dtype=torch.long)
    try:
        metrics = learner.train(flat, 0.05)
    finally:
        torch.randperm = real_randperm
    pa_j, pc_j = P.from_state_dicts(pa0, pc0)
    oa, oc = tr.opt.init(pa_j), tr.opt.init(pc_j)
    pa_j, pc_j, oa, oc, m = tr._train_epochs(pa_j, pc_j, oa, oc, traj, adv_j, ret_j, key, 0.05, 0.2, 1e-4)
    m = np.asarray(m)
    pa1, pc1 = params_of(learner)
    n = len(metrics.actor_losses)
    assert n == m.shape[0], (n, m.shape)
    res["actor loss per minibatch (rel)"] = float(np.max(np.abs(m[:, 0] - np.array(metrics.actor_losses))
                                                         / np.maximum(1e-3, np.abs(np.array(metrics.actor_losses)))))
    res["critic loss per minibatch (rel)"] = float(np.max(np.abs(m[:, 1] - np.array(metrics.critic_losses))
                                                          / np.maximum(1e-3, np.abs(np.array(metrics.critic_losses)))))
    res["KL per minibatch"] = float(np.max(np.abs(m[:, 4] - np.array(metrics.kl_divergences))))
    moved_a = max(float(np.max(np.abs(pa1[k] - pa0[k]))) for k in pa0)
    moved_c = max(float(np.max(np.abs(pc1[k] - pc0[k]))) for k in pc0)
    res["actor weights"] = maxdiff(pa1, pa_j)
    res["critic weights"] = maxdiff(pc1, pc_j)
    # policy outputs of the two updated actors on fresh observations
    X = np.random.default_rng(2).normal(0, 0.7, (512, OBS)).astype(np.float32)
    with torch.no_grad():
        mean_t = learner.actors["actor_0"].act(torch.as_tensor(X), deterministic=True)[0].numpy()
    mean_j = np.asarray(jax.vmap(lambda o: P.actor_mean(pa_j, o, jax.lax.Precision.HIGHEST))(jnp.asarray(X)))
    res["updated policy mean action"] = float(np.max(np.abs(mean_t - mean_j)))
    if check_kl:
        kl_t = float(np.mean(metrics.kl_divergences))
        kl_j = float(np.nanmean(m[:, 4]))
        learner.update_kl_coef(kl_t)
        coef_j = 0.2 * (1.5 if kl_j > 2 * 0.025 else 0.5 if kl_j < 0.5 * 0.025 else 1.0)
        res["mean KL of the update"] = abs(kl_t - kl_j)
        res["new KL coefficient"] = abs(learner.kl_coef - coef_j)
    print(f"\n== {label}: {n} gradient steps; largest weight change by the update: actor {moved_a:.2e}, critic {moved_c:.2e}")
    for k, v in res.items():
        print(f"  {k:34s} max |diff| {v:.2e}")
    return res, moved_a, moved_c


if __name__ == "__main__":
    r1, ma1, mc1 = run(1, T * E, "one step on the whole batch")
    r2, ma2, mc2 = run(30, 256, "full paper update (30 epochs x 24 minibatches)", check_kl=True)
    ok = (r1["GAE advantages (standardized)"] < 1e-4 and r1["GAE returns (rel)"] < 1e-5
          and r1["actor weights"] < 1e-2 * ma1 and r1["critic weights"] < 1e-2 * mc1
          and r2["actor weights"] < 1e-3 * ma2 and r2["critic weights"] < 1e-3 * mc2
          and r2["new KL coefficient"] < 1e-9)
    print("\nPASS" if ok else "\nFAIL", "(weights: one step within 1% of the step size, full update within 0.1% of the total change)")
