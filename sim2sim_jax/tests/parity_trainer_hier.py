"""Commander trainer parity (control experiment, user 2026-10-19): does the JAX commander trainer (s2s/train_hier.py)
update an MA-SPO commander exactly like HHMARL's PyTorch learner (train.py --hierarchy_level 2 --env_config hier_spec
--preset paper --paper_batch_unit hl_all --policy_per_model, config set paper4)?

Both start from the same weights (HHMARL's initialization: one actor per aircraft type, actor_2 aliasing actor_0, and
the centralized critic on the 3 concatenated observations) and get the same rollout batch: 40 envs x 75 commander steps,
3 learning aircraft (F-16, A-4, F-16), options sampled from the policy, aircraft lost during episodes (inactive until
the episode ends, per-agent termination), true terminations and time-limit truncations with bootstrap values.
Compared: GAE (advantages standardized over active samples, lambda-returns), one step on the whole batch, and the full
paper update (30 epochs x 36 minibatches of 85 env steps, last one 25) with the JAX trainer's own permutations fed to
HHMARL's torch.randperm: per-minibatch losses / KL, final weights of both actors and the critic, policy outputs, KL
coefficient. CPU, float32.
usage: CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu .venv/bin/python tests/parity_trainer_hier.py
"""
import argparse
import importlib.machinery
import os
import sys
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HH = os.path.join(os.path.dirname(ROOT), "HHMARL_AirCombat")
sys.path.insert(0, ROOT)
sys.path.insert(1, HH)
os.chdir(HH)                                    # HHMARL resolves its configs from the working directory
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import torch  # noqa: E402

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
from s2s.train_hier import HierTrainer, load_skill_library  # noqa: E402

torch.set_num_threads(4)
T, E, A, OBS, NACT = 75, 40, 3, 42, 3
STATE = OBS * A
SEGS = list(P.CMD_SEGMENTS)


class FakeWorker:
    """Stands in for an HHMARL env worker: the learner only asks for the env info and an initial reset here."""
    INFO = {"obs_size": OBS, "state_size": STATE, "action_size": [NACT], "n_agents": A, "action_space": ("discrete", NACT),
            "obs_segments": SEGS, "state_segments": SEGS * A, "agent_models": ["f16", "A4", "f16"]}

    def __init__(self):
        self.msg = None

    def send(self, msg):
        self.msg = msg

    def recv(self):
        if self.msg[0] == "get_env_info":
            return dict(self.INFO)
        return {"obs": np.zeros((A, OBS), np.float32), "state": np.zeros(STATE, np.float32)}


def hh_learner(epochs, minibatch):
    a = Args()
    a.hierarchy_level, a.env_config, a.algorithm, a.preset, a.config_set = 2, "hier_spec", "spo", "paper", "paper4"
    a.paper_batch_unit, a.policy_per_model, a.hier_timesteps = "hl_all", True, 2_000_000
    a.num_envs, a.seed, a.cuda, a.torch_compile = E, 1, False, False
    args, _, device = process_args(a)
    assert (args.batch_size, args.minibatch_size, args.train_epochs) == (T * E, 85, 30), \
        (args.batch_size, args.minibatch_size, args.train_epochs)
    assert args.td_lambda == 1.0 and args.kl_target == 0.05 and args.per_agent_termination
    args.train_epochs, args.minibatch_size = epochs, minibatch
    learner = Learner(args, device, [FakeWorker() for _ in range(E)])
    assert learner.actors["actor_2"] is learner.actors["actor_0"], "actor_2 must alias the F-16 commander"
    return learner, args


def jax_trainer(epochs, minibatch):
    import jsbsim
    cfg = argparse.Namespace(
        skills=os.path.join(ROOT, "runs_v4cpu"), algo="spo", num_envs=E, rollout=T, minibatch=minibatch, epochs=epochs,
        total_steps=2_000_000, gamma=0.995, lam=1.0, eps=0.25, vf_coef=0.9, vf_clip=10.0, kl_coef=0.2, kl_target=0.05,
        lr0=1e-4, lr1=1e-5, lr_steps=15_000_000, ent0=0.05, ent1=0.0, ent_steps=3_000_000, seed=1, flat=False,
        skill_sampling=False, opp_weights=None, horizon=None, win_reward=0.0, draw_penalty=0.0, opp_mix_alpha=None,
        opp_mix_max_attack=None, throttle_max=0.9)
    return HierTrainer(cfg, os.path.dirname(jsbsim.__file__), load_skill_library(cfg.skills))


def params_of(learner):
    pa = {g: {"actor_0." + k: v.detach().numpy().copy() for k, v in learner.actors[key].state_dict().items()}
          for g, key in (("f16", "actor_0"), ("A4", "actor_1"))}
    pc = {k: v.detach().numpy().copy() for k, v in learner.critic.state_dict().items()}
    return pa, pc


def make_batch(learner, rng):
    """Synthetic commander rollout: per-step aircraft losses (inactive until the episode ends), terminations,
    truncations; options / log-probs / values from the (identical) initial policy and critic."""
    obs = np.clip(rng.normal(0, 0.5, (T, E, A, OBS)), -1, 1).astype(np.float32)
    alive = np.ones((E, A), bool)
    active = np.zeros((T, E, A), np.float32)
    aterm = np.zeros((T, E, A), np.float32)
    term = np.zeros((T, E), bool)
    trunc = np.zeros((T, E), bool)
    for t in range(T):
        active[t] = alive
        die = alive & (rng.random((E, A)) < 0.02)
        aterm[t] = die
        alive = alive & ~die
        term[t] = (rng.random(E) < 0.01) | ~alive.any(axis=1)
        trunc[t] = ~term[t] & (rng.random(E) < 0.006)
        alive[term[t] | trunc[t]] = True                 # new episode: all aircraft back
    obs = obs * active[..., None]                        # a lost aircraft observes zeros
    state = obs.reshape(T, E, STATE)
    with torch.no_grad():
        acts, logps = [], []
        for a, key in enumerate(("actor_0", "actor_1", "actor_2")):
            act, lp, _, _ = learner.actors[key].act(torch.as_tensor(obs[:, :, a].reshape(-1, OBS)))
            acts.append(act.numpy().reshape(T, E))
            logps.append(lp.numpy().reshape(T, E))
        val = learner.critic(torch.as_tensor(state.reshape(-1, STATE)))[0].numpy().reshape(T, E)
        nxt_state = np.clip(rng.normal(0, 0.5, (T, E, STATE)), -1, 1).astype(np.float32)
        v_final = learner.critic(torch.as_tensor(nxt_state.reshape(-1, STATE)))[0].numpy().reshape(T, E)
        last_state = np.clip(rng.normal(0, 0.5, (E, STATE)), -1, 1).astype(np.float32)
        last_val = learner.critic(torch.as_tensor(last_state))[0].numpy().reshape(E)
    act = np.stack(acts, -1).astype(np.int64)
    logp = np.stack(logps, -1).astype(np.float32)
    rew = (rng.normal(0, 0.2, (T, E, A)) + (rng.random((T, E, A)) < 0.02) * rng.choice([-5.0, 5.0], (T, E, A)))
    rew = (rew * active).astype(np.float32)
    v_final = np.where(trunc, v_final, 0.0).astype(np.float32)
    return dict(obs=obs, state=state, act=act, logp=logp, val=val, rew=rew, active=active, aterm=aterm, term=term,
                trunc=trunc, v_final=v_final, last_state=last_state, last_val=last_val)


def hh_fill(learner, b):
    rb = learner.rb
    rb.reset()
    for t in range(T):
        rb.add_step(t, E, torch.as_tensor(b["obs"][t]), torch.as_tensor(b["act"][t][..., None]),
                    torch.as_tensor(b["logp"][t]), b["rew"][t], torch.as_tensor(b["state"][t]), None,
                    b["term"][t].astype(np.float32), b["trunc"][t].astype(np.float32),
                    torch.as_tensor(np.repeat(b["val"][t][:, None], A, 1)), b["active"][t],
                    agent_terminals=b["aterm"][t])
    rb.terminal_values[:] = torch.as_tensor(np.repeat(b["v_final"][..., None], A, -1))
    learner.current_states[:] = b["last_state"]
    learner._rollout_steps_written = T
    return learner.compute_advantages()


def jax_traj(b):
    return {"obs": jnp.asarray(b["obs"]), "state": jnp.asarray(b["state"]), "act": jnp.asarray(b["act"], jnp.int32),
            "logp": jnp.asarray(b["logp"]), "val": jnp.asarray(b["val"]), "rew": jnp.asarray(b["rew"]),
            "active": jnp.asarray(b["active"]), "aterm": jnp.asarray(b["aterm"]),
            "term": jnp.asarray(b["term"].astype(np.float32)), "trunc": jnp.asarray(b["trunc"].astype(np.float32)),
            "v_final": jnp.asarray(b["v_final"])}


def maxdiff(pt, pj):
    return max(float(np.max(np.abs(np.asarray(pj[k]) - pt[k]))) for k in pt)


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
    res = {"GAE advantages (standardized)": float(np.max(np.abs(np.asarray(adv_j).reshape(-1, A)
                                                              - flat.advantages.numpy().reshape(-1, A)))),
           "GAE returns (rel)": float(np.max(np.abs(np.asarray(ret_j).reshape(-1, A) - flat.returns.numpy().reshape(-1, A))
                                             / np.maximum(1.0, np.abs(flat.returns.numpy().reshape(-1, A)))))}
    key = jax.random.PRNGKey(123)
    perms = [np.asarray(jax.random.permutation(k, T * E)) for k in jax.random.split(key, epochs)]
    it = iter(perms)
    real_randperm = torch.randperm
    torch.randperm = lambda n, device=None, **kw: torch.as_tensor(np.array(next(it)), dtype=torch.long)
    try:
        metrics = learner.train(flat, 0.05)
    finally:
        torch.randperm = real_randperm
    pa_j = {g: P.from_state_dicts(pa0[g])[0] for g in pa0}
    pc_j = P.from_state_dicts(pc0)[0]
    oa, oc = tr.opt.init(pa_j), tr.opt.init(pc_j)
    pa_j, pc_j, oa, oc, m = tr._train_epochs(pa_j, pc_j, oa, oc, traj, adv_j, ret_j, key, 0.05, 0.2, 1e-4)
    m = np.asarray(m)
    pa1, pc1 = params_of(learner)
    n = len(metrics.actor_losses)
    assert n == m.shape[0], (n, m.shape)
    al, cl, kl = (np.array(x) for x in (metrics.actor_losses, metrics.critic_losses, metrics.kl_divergences))
    res["actor loss per minibatch (rel)"] = float(np.max(np.abs(m[:, 0] - al) / np.maximum(1e-3, np.abs(al))))
    res["critic loss per minibatch (rel)"] = float(np.max(np.abs(m[:, 1] - cl) / np.maximum(1e-3, np.abs(cl))))
    res["KL per minibatch"] = float(np.max(np.abs(m[:, 4] - kl)))
    moved = {g: max(float(np.max(np.abs(pa1[g][k] - pa0[g][k]))) for k in pa0[g]) for g in pa0}
    moved["critic"] = max(float(np.max(np.abs(pc1[k] - pc0[k]))) for k in pc0)
    res["F-16 commander weights"] = maxdiff(pa1["f16"], pa_j["f16"])
    res["A-4 commander weights"] = maxdiff(pa1["A4"], pa_j["A4"])
    res["critic weights"] = maxdiff(pc1, pc_j)
    X = np.clip(np.random.default_rng(2).normal(0, 0.5, (512, OBS)), -1, 1).astype(np.float32)
    worst = 0.0
    for g, key2 in (("f16", "actor_0"), ("A4", "actor_1")):
        with torch.no_grad():     # log-probability of each option, from HHMARL's act(action=...)
            pt = np.stack([learner.actors[key2].act(torch.as_tensor(X), action=torch.full((512, 1), i, dtype=torch.long))[1]
                           .numpy() for i in range(NACT)], -1)
        pj = np.asarray(jax.nn.log_softmax(jax.vmap(lambda o: P.commander_logits(pa_j[g], o))(jnp.asarray(X)), -1))
        worst = max(worst, float(np.max(np.abs(np.exp(pt) - np.exp(pj)))))
    res["updated option probabilities"] = worst
    if check_kl:
        kl_t, kl_j = float(np.mean(kl)), float(np.nanmean(m[:, 4]))
        learner.update_kl_coef(kl_t)
        coef_j = 0.2 * (1.5 if kl_j > 2 * 0.05 else 0.5 if kl_j < 0.5 * 0.05 else 1.0)
        res["mean KL of the update"] = abs(kl_t - kl_j)
        res["new KL coefficient"] = abs(learner.kl_coef - coef_j)
    print(f"\n== {label}: {n} gradient steps; largest weight change: F-16 {moved['f16']:.2e}, A-4 {moved['A4']:.2e}, "
          f"critic {moved['critic']:.2e}; active share {b['active'].mean():.2f}")
    for k, v in res.items():
        print(f"  {k:34s} max |diff| {v:.2e}")
    return res, moved


if __name__ == "__main__":
    r1, m1 = run(1, T * E, "one step on the whole batch")
    r2, m2 = run(30, 85, "full paper update (30 epochs x 36 minibatches)", check_kl=True)
    ok = (r1["GAE advantages (standardized)"] < 1e-4 and r1["GAE returns (rel)"] < 1e-5
          and all(r1[f"{g} weights"] < 1e-2 * m1[k] for g, k in (("F-16 commander", "f16"), ("A-4 commander", "A4"),
                                                                ("critic", "critic")))
          and all(r2[f"{g} weights"] < 1e-3 * m2[k] for g, k in (("F-16 commander", "f16"), ("A-4 commander", "A4"),
                                                                ("critic", "critic")))
          and r2["new KL coefficient"] < 1e-9)
    print("\nPASS" if ok else "\nFAIL", "(weights: one step within 1% of the step size, full update within 0.1% of the total change)")
