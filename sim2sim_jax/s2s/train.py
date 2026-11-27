"""SPO / PPO / MARS training of HHMARL low-level skills entirely in JAX (env + policy + update on one device).

The update follows HHMARL's learner with --preset paper (train.py apply_paper_preset, algorithm/learner.py):
per-agent GAE (gamma 0.995, lambda 0.95) with truncation bootstrap, standardized advantages, SPO objective
(eps 0.25), entropy bonus 0.05 -> 0 over 3M steps, adaptive KL penalty (0.2, target 0.025, x1.5 / x0.5),
squared value error clamped at 10 (coef 0.9), separate Adam optimizers (eps 1e-5), lr 1e-4 -> 1e-5 over
15M steps, no gradient clipping, `epochs` passes over the batch in shuffled minibatches (partial last
minibatch kept, as in the PyTorch loop). Only the number of parallel envs differs (GPU), so the batch is
collected as num_envs x rollout steps instead of 20 envs x 300 steps.
--continuous trains a v4 skill (config set paper4): a Gaussian policy whose raw actions the env clips and maps.
"""
import argparse
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import policy as P
from .env import LowLevelEnv


def decayed(step, v0, v1, t0, t1):
    if step <= t0:
        return v0
    if step >= t1:
        return v1
    return v0 + (step - t0) / (t1 - t0) * (v1 - v0)


def policy_loss(algo, ratio, adv, eps):
    if algo == "spo":
        return -(ratio * adv - (jnp.abs(adv) / (2 * eps)) * (ratio - 1) ** 2)
    if algo == "mars":
        bu = 1.0 + eps
        bl = 1.0 / bu
        rt = jnp.where(adv >= 0, bu, bl)
        alpha = adv / (1.0 - rt ** -2)
        rs = jnp.maximum(ratio, 1e-8)
        return -(ratio * adv - alpha * (rs + 1.0 / rs - 2.0))
    return jnp.maximum(-adv * ratio, -adv * jnp.clip(ratio, 1 - eps, 1 + eps))


class Trainer:
    def __init__(self, cfg, jsbsim_root):
        self.cfg = cfg
        opp = [load_actor_any(x) for x in (getattr(cfg, "opp", None) or [])] or None
        self.continuous = bool(getattr(cfg, "continuous", False))
        # --horizon (10-23, long-flight fine-tuning of the skills): decisions per episode (default: the env's 1000)
        hkw = {"horizon": int(cfg.horizon)} if getattr(cfg, "horizon", None) else {}
        if getattr(cfg, "alt_shaping", 0.0):           # C1 (10-27): potential-based altitude shaping (env.LowLevelEnv)
            hkw.update(alt_shaping=float(cfg.alt_shaping), alt_band=tuple(cfg.alt_band), alt_gamma=float(cfg.gamma))
        self.env = LowLevelEnv(cfg.task, cfg.level, cfg.model, jsbsim_root, opp_policies=opp,
                               l1_behind_all=getattr(cfg, "l1_spawn", "cannon") == "all", continuous=self.continuous,
                               throttle_max=getattr(cfg, "throttle_max", None), **hkw)
        self.E, self.T = cfg.num_envs, cfg.rollout
        self.B = self.E * self.T
        self.nmb = -(-self.B // cfg.minibatch)
        self.opt = optax.inject_hyperparams(optax.adam)(learning_rate=cfg.lr0, eps=1e-5)
        self._build()

    # ------------------------------------------------------------------ jitted pieces
    def _build(self):
        env, cfg = self.env, self.cfg
        reset_v = jax.vmap(env.reset)
        step_v = env.step_batch
        act_v = jax.vmap(P.sample_actions, in_axes=(None, 0, 0))
        val_v = jax.vmap(P.critic_value, in_axes=(None, 0))
        E, T = self.E, self.T

        def rollout(pa, pc, env_state, obs, key):
            def body(carry, _):
                env_state, obs, key = carry
                key, k_a, k_e, k_r = jax.random.split(key, 4)
                acts, logp, _ = act_v(pa, obs, jax.random.split(k_a, E))
                val = val_v(pc, obs)
                s2, obs2, rew, term, trunc, info = step_v(env_state, acts, jax.random.split(k_e, E))
                trunc = trunc & ~term
                done = term | trunc
                v_final = val_v(pc, obs2)                      # V(s_T) for the truncation bootstrap
                rs, ro = reset_v(jax.random.split(k_r, E))
                s3 = jax.tree_util.tree_map(lambda r, x: jnp.where(done.reshape((-1,) + (1,) * (x.ndim - 1)), r, x), rs, s2)
                obs3 = jnp.where(done[:, None], ro, obs2)
                f32 = lambda x: x.astype(jnp.float32)
                fin = lambda x: jnp.nan_to_num(f32(x), nan=0.0, posinf=0.0, neginf=0.0)
                tr = {"obs": obs, "act": acts, "logp": f32(logp), "val": f32(val), "rew": fin(rew), "term": term,
                      "trunc": trunc, "v_final": fin(v_final), "opp_killed": info["opp_killed"], "agent_killed": info["agent_killed"],
                      "agent_crashed": info["agent_crashed"], "opp_crashed": info["opp_crashed"]}
                return (s3, obs3, key), tr
            (env_state, obs, key), traj = jax.lax.scan(body, (env_state, obs, key), None, length=T)
            last_val = val_v(pc, obs).astype(jnp.float32)
            return env_state, obs, traj, last_val

        def gae(traj, last_val):
            g, lam = cfg.gamma, cfg.lam
            term = traj["term"].astype(jnp.float32)
            trunc = traj["trunc"].astype(jnp.float32)
            nxt = jnp.concatenate([traj["val"][1:], last_val[None]], 0)
            nxt = jnp.where(trunc > 0, traj["v_final"], nxt)
            boot = 1.0 - term
            cont = 1.0 - jnp.maximum(term, trunc)
            delta = traj["rew"] + g * nxt * boot - traj["val"]

            def back(gae, x):
                d, c = x
                gae = d + g * lam * c * gae
                return gae, gae
            _, adv = jax.lax.scan(back, jnp.zeros(E, jnp.float32), (delta, cont), reverse=True)
            ret = adv + traj["val"]
            adv_n = (adv - adv.mean()) / (adv.std() + 1e-5)
            return adv_n, ret

        def actor_loss_fn(pa, mb, ent_coef, kl_coef):
            lp, ent = jax.vmap(P.logprob_entropy, in_axes=(None, 0, 0))(pa, mb["obs"], mb["act"])
            log_ratio = lp - mb["logp"]
            ratio = jnp.exp(log_ratio)
            w = mb["w"]
            n = jnp.maximum(w.sum(), 1.0)
            pg = (policy_loss(cfg.algo, ratio, mb["adv"], cfg.eps) * w).sum() / n
            ent_m = (ent * w).sum() / n
            kl = ((((ratio - 1) - log_ratio)) * w).sum() / n
            loss = pg - ent_coef * ent_m + kl_coef * kl
            clipped = ((jnp.abs(ratio - 1.0) > cfg.eps) * w).sum() / n
            return loss, (pg, ent_m, kl, clipped)

        def critic_loss_fn(pc, mb):
            v = jax.vmap(P.critic_value, in_axes=(None, 0))(pc, mb["obs"])
            raw = (v - mb["ret"]) ** 2
            over = (raw > cfg.vf_clip).astype(jnp.float32)
            raw = jnp.minimum(raw, cfg.vf_clip)
            w = mb["w"]
            n = jnp.maximum(w.sum(), 1.0)
            return cfg.vf_coef * (raw * w).sum() / n, (over * w).sum() / n

        self._rollout = jax.jit(rollout)
        self._gae = jax.jit(gae)
        self._actor_loss_fn, self._critic_loss_fn = actor_loss_fn, critic_loss_fn
        self._reset_v = jax.jit(reset_v)

        cap = getattr(cfg, "max_log_std", None)
        kl_stop = float(getattr(cfg, "kl_stop", 0.0) or 0.0)

        def project(pa):
            """--max_log_std: keep the Gaussian's log_std at or below the cap (applied after every update)."""
            if cap is None or "actor_0.log_std" not in pa:
                return pa
            return {**pa, "actor_0.log_std": jnp.minimum(pa["actor_0.log_std"], cap)}
        self._project = project

        def train_epochs(pa, pc, oa, oc, traj, adv, ret, key, ent_coef, kl_coef, lr):
            oa = self._set_lr(oa, lr)
            oc = self._set_lr(oc, lr)
            flat = {"obs": traj["obs"].reshape(self.B, -1), "act": traj["act"].reshape(self.B, -1),
                    "logp": traj["logp"].reshape(-1), "adv": adv.reshape(-1), "ret": ret.reshape(-1)}
            pad = self.nmb * cfg.minibatch - self.B

            def epoch(carry, k):
                perm = jax.random.permutation(k, self.B)
                idx = jnp.concatenate([perm, jnp.zeros(pad, perm.dtype)])
                w = jnp.concatenate([jnp.ones(self.B, jnp.float32), jnp.zeros(pad, jnp.float32)])
                mbs = {kk: v[idx].reshape((self.nmb, cfg.minibatch) + v.shape[1:]) for kk, v in flat.items()}
                mbs["w"] = w.reshape(self.nmb, cfg.minibatch)

                def mb_step(carry, mb):
                    pa, pc, oa, oc, stopped = carry
                    (la, aux), ga = jax.value_and_grad(actor_loss_fn, has_aux=True)(pa, mb, ent_coef, kl_coef)
                    (lc, over), gc = jax.value_and_grad(critic_loss_fn, has_aux=True)(pc, mb)
                    ua, oa2 = self.opt.update(ga, oa, pa)
                    uc, oc2 = self.opt.update(gc, oc, pc)
                    # a non-finite gradient skips this minibatch instead of poisoning every later update
                    ok = jnp.all(jnp.stack([jnp.all(jnp.isfinite(g)) for g in jax.tree_util.tree_leaves((ga, gc))]))
                    # --kl_stop: once a minibatch's KL to the sampling policy exceeds the limit, the actor makes no
                    # further steps on this batch (the critic keeps training)
                    stopped = stopped | ((kl_stop > 0) & (aux[2] > kl_stop))
                    ok_a = ok & ~stopped
                    keep = lambda c, new, old: jax.tree_util.tree_map(lambda n, o: jnp.where(c, n, o), new, old)
                    pa, pc = keep(ok_a, project(optax.apply_updates(pa, ua)), pa), keep(ok, optax.apply_updates(pc, uc), pc)
                    oa, oc = keep(ok_a, oa2, oa), keep(ok, oc2, oc)
                    return (pa, pc, oa, oc, stopped), jnp.stack([la, lc, aux[0], aux[1], aux[2], aux[3], over,
                                                                 1.0 - ok.astype(jnp.float32),
                                                                 stopped.astype(jnp.float32)])
                return jax.lax.scan(mb_step, carry, mbs)
            (pa, pc, oa, oc, _), m = jax.lax.scan(epoch, (pa, pc, oa, oc, jnp.asarray(False)),
                                                  jax.random.split(key, cfg.epochs))
            return pa, pc, oa, oc, m.reshape(-1, m.shape[-1])
        self._train_epochs = jax.jit(train_epochs)

    @staticmethod
    def _set_lr(o, lr):
        hp = dict(o.hyperparams)
        hp["learning_rate"] = jnp.asarray(lr, dtype=jnp.asarray(hp["learning_rate"]).dtype)
        return o._replace(hyperparams=hp)

    # ------------------------------------------------------------------ loop
    def run(self, out_dir, init_params=None):
        cfg = self.cfg
        os.makedirs(out_dir, exist_ok=True)
        key = jax.random.PRNGKey(cfg.seed)
        key, ka, kc, kr = jax.random.split(key, 4)
        if init_params is not None:
            pa, pc = init_params
        else:
            pa, pc = P.init_actor(ka, continuous=self.continuous, tanh_mean=getattr(cfg, "tanh_mean", False)), P.init_critic(kc)
        assert P.is_continuous(pa) == self.continuous, "--continuous must match the kind of the --init_from policy"
        pa = self._project(pa)
        oa, oc = self.opt.init(pa), self.opt.init(pc)
        kl_coef = cfg.kl_coef
        # train.py restore_checkpoint: optimizer states and the adaptive KL coefficient carry over; --fresh_level_state
        # (a level started from the previous level, RLlib-style new trainer that only loads the weights) keeps them fresh
        if cfg.init_from and not getattr(cfg, "fresh_level_state", False):
            import pickle
            op = os.path.join(cfg.init_from, "opt_state.pkl")
            if os.path.exists(op):
                with open(op, "rb") as f:
                    st = pickle.load(f)
                oa = jax.tree_util.tree_map(jnp.asarray, st["oa"])
                oc = jax.tree_util.tree_map(jnp.asarray, st["oc"])
            meta = os.path.join(cfg.init_from, "meta.json")
            if os.path.exists(meta) and cfg.kl_coef > 0:
                kl_coef = float(json.load(open(meta)).get("kl_coef", cfg.kl_coef)) or cfg.kl_coef
        env_state, obs = self._reset_v(jax.random.split(kr, self.E))
        step = cfg.start_step
        log = open(os.path.join(out_dir, "train_log.jsonl"), "a")
        ep_acc = {"n": 0, "opp_killed": 0, "agent_killed": 0, "agent_crashed": 0, "opp_crashed": 0}
        ret_acc, len_acc = [], []
        ep_ret = np.zeros(self.E)
        ep_len = np.zeros(self.E, dtype=np.int64)
        t_start = time.time()
        last_save = step
        skips = 0                             # minibatch updates skipped for non-finite gradients
        while step < cfg.total_steps:
            t0 = time.time()
            pos = step + cfg.sched_offset      # level-relative step (resumed runs start at --start_step)
            lr = decayed(pos, cfg.lr0, cfg.lr1, 0, cfg.lr_steps)
            ent_off = cfg.sched_offset if getattr(cfg, "ent_sched_offset", None) is None else cfg.ent_sched_offset
            ent = decayed(step + ent_off, cfg.ent0, cfg.ent1, 0, cfg.ent_steps)
            key, k_ro, k_up = jax.random.split(key, 3)
            env_state, obs, traj, last_val = self._rollout(pa, pc, env_state, obs, k_ro)
            adv, ret = self._gae(traj, last_val)
            pa, pc, oa, oc, m = self._train_epochs(pa, pc, oa, oc, traj, adv, ret, k_up, ent, kl_coef, lr)
            m = np.asarray(m)
            skips += int(m[:, 7].sum())
            mean_kl = float(np.nanmean(m[:, 4]))
            if cfg.kl_coef > 0:
                if mean_kl > 2.0 * cfg.kl_target:
                    kl_coef *= 1.5
                elif mean_kl < 0.5 * cfg.kl_target:
                    kl_coef *= 0.5
            step += self.B
            # episode statistics (outcome of each finished episode = info of its last step)
            rew = np.asarray(traj["rew"])
            done = np.asarray(traj["term"] | traj["trunc"])
            infos = {k: np.asarray(traj[k]) for k in ("opp_killed", "agent_killed", "agent_crashed", "opp_crashed")}
            for t in range(self.T):
                ep_ret += rew[t]
                ep_len += 1
                d = done[t]
                if d.any():
                    ep_acc["n"] += int(d.sum())
                    for k in infos:
                        ep_acc[k] += int((infos[k][t] & d).sum())
                    ret_acc.extend(ep_ret[d].tolist())
                    len_acc.extend(ep_len[d].tolist())
                    ep_ret[d] = 0.0
                    ep_len[d] = 0
            dt = time.time() - t0
            if ep_acc["n"] >= cfg.log_episodes:
                rec = {"step": step, "episodes": ep_acc["n"], "mean_ep_reward": float(np.mean(ret_acc)),
                       "mean_ep_length": float(np.mean(len_acc)),
                       **{k: ep_acc[k] / ep_acc["n"] for k in infos},
                       "actor_loss": float(m[:, 0].mean()), "critic_loss": float(m[:, 1].mean()),
                       "entropy": float(m[:, 3].mean()), "kl": mean_kl, "kl_coef": kl_coef,
                       "clipped": float(m[:, 5].mean()), "vf_clipped_frac": float(m[:, 6].mean()),
                       "kl_stopped_frac": float(m[:, 8].mean()),
                       "nonfinite_skips": skips,
                       "lr": lr, "ent_coef": ent, "sec_per_update": dt,
                       "steps_per_sec": self.B / dt, "elapsed_min": (time.time() - t_start) / 60}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
                ep_acc = {k: 0 for k in ep_acc}
                skips = 0
                ret_acc, len_acc = [], []
            if step - last_save >= cfg.save_every or step >= cfg.total_steps:
                self.save(out_dir, pa, pc, step, kl_coef, oa, oc)
                last_save = step
        log.close()
        return pa, pc

    def save(self, out_dir, pa, pc, step, kl_coef, oa=None, oc=None):
        if oa is not None:
            save_pickle(os.path.join(out_dir, "opt_state.pkl"), {"oa": jax.device_get(oa), "oc": jax.device_get(oc)})
        save_npz(os.path.join(out_dir, "params_actor.npz"), P.to_numpy(pa))
        save_npz(os.path.join(out_dir, "params_critic.npz"), P.to_numpy(pc))
        save_json(os.path.join(out_dir, "meta.json"),                 # last: the step of a complete checkpoint
                  {"step": int(step), "kl_coef": float(kl_coef), "task": f"{self.cfg.task}/L{self.cfg.level}",
                   "model": self.cfg.model, "algorithm": self.cfg.algo, "arch": P.ARCH, "continuous": self.continuous})


def _atomic(path, write):
    """write(tmp) and rename tmp over path, so a process stopped while saving (the orchestrator stops jobs on borrowed
    GPU slices) never leaves a truncated checkpoint behind."""
    root, ext = os.path.splitext(path)
    tmp = f"{root}.tmp{ext}"
    write(tmp)
    os.replace(tmp, path)


def save_npz(path, arrays):
    _atomic(path, lambda t: np.savez(t, **arrays))


def save_pickle(path, obj):
    import pickle

    def write(t):
        with open(t, "wb") as f:
            pickle.dump(obj, f)
    _atomic(path, write)


def save_json(path, obj):
    def write(t):
        with open(t, "w") as f:
            json.dump(obj, f, indent=1)
    _atomic(path, write)


def load_actor_any(path):
    """Actor params from a JAX run dir (params_actor.npz) or an HHMARL checkpoint (.pt or its run dir)."""
    if os.path.isdir(path) and os.path.exists(os.path.join(path, "params_actor.npz")):
        return P.from_state_dicts(dict(np.load(os.path.join(path, "params_actor.npz"))))[0]
    if os.path.isdir(path):
        path = os.path.join(path, "checkpoint.pt")
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return P.from_state_dicts({k: v.numpy() for k, v in ck["actors_state_dict"].items()})[0]


def load_params(run_dir):
    a = dict(np.load(os.path.join(run_dir, "params_actor.npz")))
    c = dict(np.load(os.path.join(run_dir, "params_critic.npz")))
    return P.from_state_dicts(a, c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="cannon")
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--l1_spawn", default="cannon", choices=["cannon", "all"],
                    help="tasks that start 2-14 km behind the opponent at level 1 (all = what the v3 runs do)")
    ap.add_argument("--model", default="f16")
    ap.add_argument("--continuous", action="store_true",
                    help="v4 (config set paper4): Gaussian policy over 5 raw actions that the env clips and maps")
    ap.add_argument("--tanh_mean", action="store_true",
                    help="v4: tanh-bounded Gaussian mean (new runs; a run started from another keeps its kind)")
    ap.add_argument("--max_log_std", type=float, default=None,
                    help="cap of the Gaussian's log_std, applied after every update (0 -> std <= 1)")
    ap.add_argument("--algo", default="spo")
    ap.add_argument("--num_envs", type=int, default=200)
    ap.add_argument("--rollout", type=int, default=30)
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--total_steps", type=int, default=30_000_000)
    ap.add_argument("--start_step", type=int, default=0)
    ap.add_argument("--sched_offset", type=int, default=0)
    ap.add_argument("--ent_sched_offset", type=int, default=None,
                    help="offset of the entropy schedule alone (default: --sched_offset); 0 restarts it at this level")
    ap.add_argument("--kl_stop", type=float, default=0.0,
                    help="KL early stopping: the actor stops updating on a batch once a minibatch's KL to the sampling "
                         "policy exceeds this (e.g. 1.5 x kl_target = 0.0375); 0 = off")
    ap.add_argument("--fresh_level_state", action="store_true",
                    help="with --init_from: start Adam and the adaptive KL coefficient fresh (new level), only load weights")
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--eps", type=float, default=0.25)
    ap.add_argument("--vf_coef", type=float, default=0.9)
    ap.add_argument("--vf_clip", type=float, default=10.0)
    ap.add_argument("--kl_coef", type=float, default=0.2)
    ap.add_argument("--kl_target", type=float, default=0.025)
    ap.add_argument("--lr0", type=float, default=1e-4)
    ap.add_argument("--lr1", type=float, default=1e-5)
    ap.add_argument("--lr_steps", type=int, default=15_000_000)
    ap.add_argument("--ent0", type=float, default=0.05)
    ap.add_argument("--ent1", type=float, default=0.0)
    ap.add_argument("--ent_steps", type=int, default=3_000_000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--log_episodes", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=500_000)
    ap.add_argument("--init_from", default=None, help="run dir with params_*.npz to continue from (curriculum)")
    ap.add_argument("--horizon", type=int, default=None, help="decisions per episode (default: the env's 1000)")
    ap.add_argument("--opp", nargs="*", default=None,
                    help="opponent policies: L3 -> the same skill's L2 run; L4 -> cannon, track, escape L3 F-16 runs "
                         "(JAX run dirs or HHMARL run dirs / checkpoint.pt)")
    ap.add_argument("--throttle_max", type=float, default=None,
                    help="cap the continuous throttle command (0.9 = HHMARL's catalog cut, as the CPU skills trained)")
    ap.add_argument("--alt_shaping", type=float, default=0.0,
                    help="safe skills: weight of the potential-based altitude shaping (0 = off, the paper's rewards)")
    ap.add_argument("--alt_band", type=float, nargs=2, default=(4000.0, 8500.0),
                    help="--alt_shaping: altitude band (m) with zero potential")
    ap.add_argument("--out", required=True)
    cfg = ap.parse_args()
    import jsbsim
    tr = Trainer(cfg, os.path.dirname(jsbsim.__file__))
    init = load_params(cfg.init_from) if cfg.init_from else None
    os.makedirs(cfg.out, exist_ok=True)
    with open(os.path.join(cfg.out, "config.json"), "w") as f:
        json.dump(vars(cfg), f, indent=1)
    tr.run(cfg.out, init)


if __name__ == "__main__":
    main()
