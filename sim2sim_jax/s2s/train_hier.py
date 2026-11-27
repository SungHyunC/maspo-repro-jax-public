"""MA-SPO / MA-PPO / MA-MARS commander training in JAX on the commander env (s2s.hier_env).

Follows HHMARL's learner for the v3 commanders (--preset paper --paper_batch_unit hl_all --policy_per_model):
one actor per aircraft type (F-16 for B1/B3, A-4 for B2) on the 42-dim commander observation, a centralized critic
on the concatenated observations (126), batch 3000 commander steps, minibatch 85 env steps (256 aircraft
transitions), 30 epochs, gamma 0.995, lambda 1.0, eps 0.25, adaptive KL (0.2, target 0.05), value loss clamped at
10 (coef 0.9), lr 1e-4 -> 1e-5 over 15M and entropy 0.05 -> 0 over 3M commander steps, per-agent termination
(a lost aircraft's return ends there; its later transitions are masked), standardized advantages over active samples.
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
from .flat_env import FLAT_SEGMENTS, FlatEnv
from .hier_env import HierEnv, TASKS
from .train import decayed, policy_loss, save_json, save_npz, save_pickle

GROUPS = (0, 1, 0)          # B1 f16, B2 A4, B3 f16
GROUP_KEYS = ("f16", "A4")
STATE_SEG = P.CMD_SEGMENTS * 3


def load_skill_library(spec):
    """spec: dir with <task>_L4_<model> runs (JAX run dirs or HHMARL run dirs). Returns {model: {task: params}}."""
    from .train import load_actor_any
    return {m: {t: load_actor_any(os.path.join(spec, f"{t}_L4_{m}")) for t in TASKS} for m in GROUP_KEYS}


class HierTrainer:
    def __init__(self, cfg, jsbsim_root, skills):
        """cfg.flat: train the flat FC baseline (FC-SPO) on s2s.flat_env instead of a commander: the same per-airframe
        actors and centralized critic, with the 5 low-level action branches on the 82-dim flat observation."""
        self.cfg = cfg
        self.flat = bool(getattr(cfg, "flat", False))
        # HHMARL train.py: training_level = level + 1 for hierarchy levels 2 / 3, so commanders and the flat FC are
        # trained on the evaluate.py spawn (+-0.13 deg, 22-28 kft, 500-1000 ft/s), not on HierEnv's level-1 spawn
        Env = FlatEnv if self.flat else HierEnv
        kw = {} if self.flat else {"skill_sampling": bool(getattr(cfg, "skill_sampling", False)),
                                   "win_reward": float(getattr(cfg, "win_reward", 0.0) or 0.0),
                                   "draw_penalty": float(getattr(cfg, "draw_penalty", 0.0) or 0.0)}
        if getattr(cfg, "opp_weights", None):
            kw["opp_weights"] = tuple(cfg.opp_weights)
        if getattr(cfg, "horizon", None):
            kw["horizon"] = int(cfg.horizon)
        if getattr(cfg, "throttle_max", None) is not None and not self.flat:
            kw["throttle_max"] = float(cfg.throttle_max)
        if getattr(cfg, "num_missiles", None):            # audit 10-22 (N2): cannon bursts per aircraft (default 10)
            kw["num_missiles"] = int(cfg.num_missiles)
        if getattr(cfg, "ammo_choices", None) and not self.flat:   # C2 (10-27): burst limit drawn per episode
            kw["ammo_choices"] = tuple(cfg.ammo_choices)
        if getattr(cfg, "opp_mix_alpha", None) and not self.flat:
            kw["opp_mix_alpha"] = tuple(cfg.opp_mix_alpha)
            kw["opp_mix_max_attack"] = getattr(cfg, "opp_mix_max_attack", None)
        self.env = Env(jsbsim_root, skills, training_level=2, **kw)
        # FC-SPO v4 (audit 10-22): with v4 skills the flat FC is a Gaussian on the v4 Box actions, parameterized like the
        # v4 skills (tanh-bounded mean, log_std capped at --flat_max_log_std after every update)
        self.cont = self.flat and self.env.continuous
        self.log_std_cap = float(getattr(cfg, "flat_max_log_std", 0.0))
        self.state_seg = FLAT_SEGMENTS * 3 if self.flat else STATE_SEG
        self.pfx = "actor" if self.flat else "commander"
        self.E, self.T, self.A = cfg.num_envs, cfg.rollout, 3
        self.B = self.E * self.T
        self.nmb = -(-self.B // cfg.minibatch)
        self.opt = optax.inject_hyperparams(optax.adam)(learning_rate=cfg.lr0, eps=1e-5)
        self._build()

    def _build(self):
        env, cfg, E, T, A = self.env, self.cfg, self.E, self.T, self.A
        reset_v = jax.vmap(env.reset)
        step_v = jax.vmap(env.step)

        def act_one(pa, obs, key):
            """obs (A, obs_dim) of one env -> actions (A,) (flat: (A, 5)), logp (A,)."""
            acts, lps = [], []
            for a in range(A):
                g = GROUP_KEYS[GROUPS[a]]
                k = jax.random.fold_in(key, a)
                if self.cont:
                    mean = P.gauss_mean(pa[g], obs[a], segments=FLAT_SEGMENTS)
                    ls = pa[g]["actor_0.log_std"]
                    x = mean + jnp.exp(ls) * jax.random.normal(k, mean.shape, mean.dtype)
                    acts.append(x)
                    lps.append(P._gauss_logp_ent(mean, ls, x)[0])
                    continue
                if self.flat:
                    lgs = P.md_logits(pa[g], obs[a], segments=FLAT_SEGMENTS)
                    ks = jax.random.split(k, len(lgs))
                    xs = [jax.random.categorical(ks[h], lg) for h, lg in enumerate(lgs)]
                    acts.append(jnp.stack(xs))
                    lps.append(sum(jax.nn.log_softmax(lg)[x] for lg, x in zip(lgs, xs)))
                    continue
                lg = P.commander_logits(pa[g], obs[a])
                x = jax.random.categorical(k, lg)
                acts.append(x)
                lps.append(jax.nn.log_softmax(lg)[x])
            return jnp.stack(acts).astype(jnp.float32 if self.cont else jnp.int32), jnp.stack(lps)
        act_v = jax.vmap(act_one, in_axes=(None, 0, 0))
        val_v = jax.vmap(lambda pc, s: P.critic_value(pc, s, None, self.state_seg), in_axes=(None, 0))

        def rollout(pa, pc, env_state, obs, state, alive, key):
            def body(carry, _):
                env_state, obs, state, alive, key = carry
                key, k_a, k_e, k_r = jax.random.split(key, 4)
                acts, logp = act_v(pa, obs, jax.random.split(k_a, E))
                val = val_v(pc, state)
                s2, obs2, st2, rew, adone, term, trunc, info = step_v(env_state, acts, jax.random.split(k_e, E))
                done = term | trunc
                v_final = val_v(pc, st2)
                rs, ro, rst = reset_v(jax.random.split(k_r, E))
                sel = lambda r, x: jnp.where(done.reshape((-1,) + (1,) * (x.ndim - 1)), r, x)
                s3 = jax.tree_util.tree_map(sel, rs, s2)
                obs3, st3 = sel(ro, obs2), sel(rst, st2)
                alive3 = jnp.where(done[:, None], True, ~adone)
                f32 = lambda x: x.astype(jnp.float32)
                fin = lambda x: jnp.nan_to_num(f32(x), nan=0.0, posinf=0.0, neginf=0.0)
                tr = {"obs": obs, "state": state, "act": acts, "logp": f32(logp), "val": f32(val), "rew": fin(rew),
                      "active": f32(alive), "aterm": f32(alive & adone), "term": f32(term), "trunc": f32(trunc),
                      "v_final": fin(v_final), "opp_dead": info["opp_dead"], "own_dead": info["own_dead"],
                      "done": done}
                return (s3, obs3, st3, alive3, key), tr
            (env_state, obs, state, alive, key), traj = jax.lax.scan(body, (env_state, obs, state, alive, key), None, length=T)
            return env_state, obs, state, alive, traj, val_v(pc, state).astype(jnp.float32)

        def gae(traj, last_val):
            g, lam = cfg.gamma, cfg.lam
            V = traj["val"][:, :, None] * jnp.ones((1, 1, A), jnp.float32)
            nxt = jnp.concatenate([traj["val"][1:], last_val[None]], 0)
            nxt = jnp.where(traj["trunc"] > 0, traj["v_final"], nxt)[:, :, None]
            own_on = 1.0 - traj["aterm"]
            boot = (1.0 - traj["term"])[:, :, None] * own_on
            cont = (1.0 - jnp.maximum(traj["term"], traj["trunc"]))[:, :, None] * own_on
            delta = traj["rew"] + g * nxt * boot - V

            def back(gv, x):
                d, c = x
                gv = d + g * lam * c * gv
                return gv, gv
            _, adv = jax.lax.scan(back, jnp.zeros((E, A), jnp.float32), (delta, cont), reverse=True)
            ret = adv + V
            m = traj["active"]
            n = jnp.maximum(m.sum(), 1.0)
            mu = (adv * m).sum() / n
            sd = jnp.sqrt((((adv - mu) ** 2) * m).sum() / n)
            return (adv - mu) / (sd + 1e-5), ret

        def logp_ent(p, obs_b, act_b):
            """log-prob of the taken actions and entropy (summed over the action branches) for one agent's batch."""
            if self.cont:
                means = jax.vmap(lambda o: P.gauss_mean(p, o, segments=FLAT_SEGMENTS))(obs_b)
                return jax.vmap(lambda m_, a_: P._gauss_logp_ent(m_, p["actor_0.log_std"], a_))(means, act_b)
            if self.flat:
                lgs = jax.vmap(lambda o: P.md_logits(p, o, segments=FLAT_SEGMENTS))(obs_b)
                lp, ent = 0.0, 0.0
                for h, lg in enumerate(lgs):
                    la = jax.nn.log_softmax(lg)
                    lp = lp + jnp.take_along_axis(la, act_b[:, h:h + 1], axis=1)[:, 0]
                    ent = ent - jnp.sum(jnp.exp(la) * la, axis=1)
                return lp, ent
            lg = jax.vmap(lambda o: P.commander_logits(p, o))(obs_b)
            logp_all = jax.nn.log_softmax(lg)
            lp = jnp.take_along_axis(logp_all, act_b[:, None], axis=1)[:, 0]
            ent = -jnp.sum(jnp.exp(logp_all) * logp_all, axis=1)
            return lp, ent

        def actor_loss_fn(pa, mb, ent_coef, kl_coef):
            tot, ent_t, kl_t, clip_t = 0.0, 0.0, 0.0, 0.0
            for a in range(A):
                g = GROUP_KEYS[GROUPS[a]]
                lp, ent = logp_ent(pa[g], mb["obs"][:, a], mb["act"][:, a])
                lr_ = lp - mb["logp"][:, a]
                ratio = jnp.exp(lr_)
                msk = mb["active"][:, a] * mb["w"]
                nm = jnp.maximum(msk.sum(), 1.0)
                pg = policy_loss(cfg.algo, ratio, mb["adv"][:, a], cfg.eps)
                tot = tot + (pg * msk).sum() / nm
                ent_t = ent_t + (ent * msk).sum() / nm
                w = mb["w"]
                nw = jnp.maximum(w.sum(), 1.0)
                kl_t = kl_t + (((ratio - 1) - lr_) * w).sum() / nw
                clip_t = clip_t + ((jnp.abs(ratio - 1.0) > cfg.eps) * w).sum() / nw
            loss = tot / A - ent_coef * (ent_t / A) + kl_coef * (kl_t / A)
            return loss, (tot / A, ent_t / A, kl_t / A, clip_t / A)

        def critic_loss_fn(pc, mb):
            v = jax.vmap(lambda s: P.critic_value(pc, s, None, self.state_seg))(mb["state"])
            raw = (v[:, None] - mb["ret"]) ** 2
            over = (raw > cfg.vf_clip).astype(jnp.float32)
            raw = jnp.minimum(raw, cfg.vf_clip)
            msk = mb["active"] * mb["w"][:, None]
            n = jnp.maximum(msk.sum(), 1.0)
            return cfg.vf_coef * (raw * msk).sum() / n, (over * msk).sum() / n

        def train_epochs(pa, pc, oa, oc, traj, adv, ret, key, ent_coef, kl_coef, lr):
            oa, oc = self._set_lr(oa, lr), self._set_lr(oc, lr)
            flat = {"obs": traj["obs"].reshape(self.B, A, -1), "state": traj["state"].reshape(self.B, -1),
                    "act": traj["act"].reshape((self.B, A) + traj["act"].shape[3:]), "logp": traj["logp"].reshape(self.B, A),
                    "adv": adv.reshape(self.B, A), "ret": ret.reshape(self.B, A),
                    "active": traj["active"].reshape(self.B, A)}
            pad = self.nmb * cfg.minibatch - self.B

            def epoch(carry, k):
                perm = jax.random.permutation(k, self.B)
                idx = jnp.concatenate([perm, jnp.zeros(pad, perm.dtype)])
                w = jnp.concatenate([jnp.ones(self.B, jnp.float32), jnp.zeros(pad, jnp.float32)])
                mbs = {kk: v[idx].reshape((self.nmb, cfg.minibatch) + v.shape[1:]) for kk, v in flat.items()}
                mbs["w"] = w.reshape(self.nmb, cfg.minibatch)

                def mb_step(carry, mb):
                    pa, pc, oa, oc = carry
                    (la, aux), ga = jax.value_and_grad(actor_loss_fn, has_aux=True)(pa, mb, ent_coef, kl_coef)
                    (lc, over), gc = jax.value_and_grad(critic_loss_fn, has_aux=True)(pc, mb)
                    ua, oa2 = self.opt.update(ga, oa, pa)
                    uc, oc2 = self.opt.update(gc, oc, pc)
                    # a non-finite gradient skips this minibatch instead of poisoning every later update
                    ok = jnp.all(jnp.stack([jnp.all(jnp.isfinite(g)) for g in jax.tree_util.tree_leaves((ga, gc))]))
                    keep = lambda new, old: jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new, old)
                    pa, pc = keep(optax.apply_updates(pa, ua), pa), keep(optax.apply_updates(pc, uc), pc)
                    if self.cont:
                        pa = {g: {**p, "actor_0.log_std": jnp.minimum(p["actor_0.log_std"], self.log_std_cap)}
                              for g, p in pa.items()}
                    oa, oc = keep(oa2, oa), keep(oc2, oc)
                    return (pa, pc, oa, oc), jnp.stack([la, lc, aux[0], aux[1], aux[2], aux[3], over,
                                                        1.0 - ok.astype(jnp.float32)])
                return jax.lax.scan(mb_step, carry, mbs)
            (pa, pc, oa, oc), m = jax.lax.scan(epoch, (pa, pc, oa, oc), jax.random.split(key, cfg.epochs))
            return pa, pc, oa, oc, m.reshape(-1, m.shape[-1])

        self._rollout = jax.jit(rollout)
        self._gae = jax.jit(gae)
        self._train_epochs = jax.jit(train_epochs)
        self._reset_v = jax.jit(reset_v)

    @staticmethod
    def _set_lr(o, lr):
        hp = dict(o.hyperparams)
        hp["learning_rate"] = jnp.asarray(lr, dtype=jnp.asarray(hp["learning_rate"]).dtype)
        return o._replace(hyperparams=hp)

    def run(self, out_dir):
        cfg = self.cfg
        os.makedirs(out_dir, exist_ok=True)
        key = jax.random.PRNGKey(cfg.seed)
        key, k0, k1, kc, kr = jax.random.split(key, 5)
        if self.cont:
            od = self.env.obs_dim
            pa = {"f16": P.init_gauss_actor(k0, od, FLAT_SEGMENTS), "A4": P.init_gauss_actor(k1, od, FLAT_SEGMENTS)}
            pc = P.init_commander_critic(kc, 3 * od, self.state_seg)
        elif self.flat:
            od = self.env.obs_dim
            pa = {"f16": P.init_md_actor(k0, od, FLAT_SEGMENTS), "A4": P.init_md_actor(k1, od, FLAT_SEGMENTS)}
            pc = P.init_commander_critic(kc, 3 * od, self.state_seg)
        else:
            pa = {"f16": P.init_commander_actor(k0), "A4": P.init_commander_actor(k1)}
            pc = P.init_commander_critic(kc)
        oa, oc = self.opt.init(pa), self.opt.init(pc)
        kl_coef = cfg.kl_coef
        step = 0
        if cfg.resume and os.path.exists(os.path.join(out_dir, "meta.json")):
            import pickle
            meta = json.load(open(os.path.join(out_dir, "meta.json")))
            pa = {g: P.from_state_dicts(dict(np.load(os.path.join(out_dir, f"{self.pfx}_{g}.npz"))))[0] for g in GROUP_KEYS}
            pc = P.from_state_dicts(dict(np.load(os.path.join(out_dir, "critic.npz"))))[0]
            with open(os.path.join(out_dir, "opt_state.pkl"), "rb") as f:
                st = pickle.load(f)
            oa = jax.tree_util.tree_map(jnp.asarray, st["oa"])
            oc = jax.tree_util.tree_map(jnp.asarray, st["oc"])
            step, kl_coef = int(meta["step"]), float(meta["kl_coef"])
        env_state, obs, state = self._reset_v(jax.random.split(kr, self.E))
        alive = jnp.ones((self.E, self.A), bool)
        log = open(os.path.join(out_dir, "train_log.jsonl"), "a")
        t_start = time.time()
        skips = 0                             # minibatch updates skipped for non-finite gradients
        last_save = step
        acc = {"n": 0, "win": 0, "loss": 0, "mutual": 0, "kills": 0.0, "deaths": 0.0, "ret": 0.0, "len": 0.0}
        ep_ret = np.zeros(self.E)
        ep_len = np.zeros(self.E)
        while step < cfg.total_steps:
            t0 = time.time()
            lr = decayed(step, cfg.lr0, cfg.lr1, 0, cfg.lr_steps)
            ent = decayed(step, cfg.ent0, cfg.ent1, 0, cfg.ent_steps)
            key, k_ro, k_up = jax.random.split(key, 3)
            env_state, obs, state, alive, traj, last_val = self._rollout(pa, pc, env_state, obs, state, alive, k_ro)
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
            rew = np.asarray(traj["rew"]).mean(-1)
            done = np.asarray(traj["done"])
            od, wd = np.asarray(traj["opp_dead"]), np.asarray(traj["own_dead"])
            for t in range(self.T):
                ep_ret += rew[t]
                ep_len += 1
                d = done[t]
                if d.any():
                    acc["n"] += int(d.sum())
                    w_, l_ = od[t][d] == 3, wd[t][d] == 3
                    acc["win"] += int(w_.sum())
                    acc["loss"] += int(l_.sum())
                    acc["mutual"] += int((w_ & l_).sum())
                    acc["kills"] += float(od[t][d].sum())
                    acc["deaths"] += float(wd[t][d].sum())
                    acc["ret"] += float(ep_ret[d].sum())
                    acc["len"] += float(ep_len[d].sum())
                    ep_ret[d] = 0.0
                    ep_len[d] = 0.0
            dt = time.time() - t0
            if acc["n"] >= cfg.log_episodes:
                n = acc["n"]
                rec = {"step": step, "episodes": n, "win": acc["win"] / n, "loss": acc["loss"] / n,
                       "mutual": acc["mutual"] / n, "kills_per_ep": acc["kills"] / n, "deaths_per_ep": acc["deaths"] / n,
                       "mean_ep_reward": acc["ret"] / n, "mean_ep_length": acc["len"] / n,
                       "actor_loss": float(m[:, 0].mean()), "critic_loss": float(m[:, 1].mean()),
                       "entropy": float(m[:, 3].mean()), "kl": mean_kl, "kl_coef": kl_coef,
                       "vf_clipped_frac": float(m[:, 6].mean()), "nonfinite_skips": skips, "lr": lr, "ent_coef": ent,
                       "steps_per_sec": self.B / dt, "elapsed_min": (time.time() - t_start) / 60}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
                acc = {k: 0 for k in acc}
                skips = 0
            if step - last_save >= cfg.save_every or step >= cfg.total_steps:
                self.save(out_dir, pa, pc, oa, oc, step, kl_coef)
                last_save = step
        log.close()

    def save(self, out_dir, pa, pc, oa, oc, step, kl_coef):
        for g in GROUP_KEYS:
            save_npz(os.path.join(out_dir, f"{self.pfx}_{g}.npz"), P.to_numpy(pa[g]))
        save_npz(os.path.join(out_dir, "critic.npz"), P.to_numpy(pc))
        save_pickle(os.path.join(out_dir, "opt_state.pkl"), {"oa": jax.device_get(oa), "oc": jax.device_get(oc)})
        save_json(os.path.join(out_dir, "meta.json"),                 # last: the step of a complete checkpoint
                  {"step": int(step), "kl_coef": float(kl_coef), "algorithm": self.cfg.algo,
                   "task": "flat_spec" if self.flat else "hier_spec", "skills": self.cfg.skills})


def export_commander(run_dir, out_runs_dir, name, flat=False):
    """Write an HHMARL commander checkpoint (policy_per_model: actor_0 f16, actor_1 A4, actor_2 = actor_0), or with
    flat=True the checkpoint of a flat FC policy (task flat_spec, 5 action branches on the 82-dim flat observation)."""
    import torch
    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    pfx, segs = ("actor", FLAT_SEGMENTS) if flat else ("commander", P.CMD_SEGMENTS)
    if not flat:                                     # 11-09 B2: five tokens for a situation-token commander
        segs = P.cmd_segments(P.from_state_dicts(dict(np.load(os.path.join(run_dir, "commander_f16.npz"))))[0])
    actors = {}
    for i, g in enumerate(GROUPS):
        p = dict(np.load(os.path.join(run_dir, f"{pfx}_{GROUP_KEYS[g]}.npz")))
        for k, v in p.items():
            actors[f"actor_{i}." + k.split(".", 1)[1]] = torch.from_numpy(np.asarray(v, np.float32))
    critic = {k: torch.from_numpy(np.asarray(v, np.float32)) for k, v in np.load(os.path.join(run_dir, "critic.npz")).items()}
    arch = dict(P.ARCH, shared_policies=False, obs_segments=list(segs))
    ck = {"step": meta["step"], "actors_state_dict": actors, "critic_state_dict": critic,
          "actor_optimizer_state_dict": {}, "critic_optimizer_state_dict": {}, "value_normalizer_state_dict": None,
          "arch": arch, "agent_models": ["f16", "A4", "f16"], "agent_groups": list(GROUPS),
          "algorithm": meta["algorithm"], "task": meta.get("task", "hier_spec"), "kl_coef": meta["kl_coef"],
          "sim2sim": {"trained_in": "jax", "source": os.path.abspath(run_dir), "skills": meta.get("skills")}}
    d = os.path.join(out_runs_dir, name)
    os.makedirs(d, exist_ok=True)
    torch.save(ck, os.path.join(d, "checkpoint.pt"))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skills", required=True, help="dir holding <task>_L4_<model> runs (JAX or HHMARL)")
    ap.add_argument("--algo", default="spo")
    ap.add_argument("--num_envs", type=int, default=100)
    ap.add_argument("--rollout", type=int, default=30)
    ap.add_argument("--minibatch", type=int, default=85)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--total_steps", type=int, default=2_000_000)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--eps", type=float, default=0.25)
    ap.add_argument("--vf_coef", type=float, default=0.9)
    ap.add_argument("--vf_clip", type=float, default=10.0)
    ap.add_argument("--kl_coef", type=float, default=0.2)
    ap.add_argument("--kl_target", type=float, default=0.05)
    ap.add_argument("--lr0", type=float, default=1e-4)
    ap.add_argument("--lr1", type=float, default=1e-5)
    ap.add_argument("--lr_steps", type=int, default=15_000_000)
    ap.add_argument("--ent0", type=float, default=0.05)
    ap.add_argument("--ent1", type=float, default=0.0)
    ap.add_argument("--ent_steps", type=int, default=3_000_000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--log_episodes", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=100_000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--flat", action="store_true", help="train the flat FC baseline (FC-SPO) instead of a commander")
    ap.add_argument("--skill_sampling", action="store_true",
                    help="v4 option B: the skills act with their sampled Gaussian (as trained) instead of its mean")
    ap.add_argument("--opp_weights", type=float, nargs=3, default=None,
                    help="opponents' attack / engage / defend mix in training (default 0.4 0.4 0.2, Table I: 0.7 0.2 0.1)")
    ap.add_argument("--horizon", type=int, default=None, help="commander steps per training episode (default 100)")
    ap.add_argument("--win_reward", type=float, default=0.0, help="+/- team reward for a won / lost battle (0 = off)")
    ap.add_argument("--draw_penalty", type=float, default=0.0, help="penalty to surviving aircraft at the time limit (0 = off)")
    ap.add_argument("--opp_mix_alpha", type=float, nargs=3, default=None,
                    help="opponent-strategy randomization: each episode's opponent mix ~ Dirichlet(alpha), e.g. 1 1 1")
    ap.add_argument("--opp_mix_max_attack", type=float, default=None,
                    help="with --opp_mix_alpha: never draw a mix whose attack share exceeds this (hold out Table I's 0.7)")
    ap.add_argument("--throttle_max", type=float, default=None,
                    help="cut the skills' throttle command (0.9 = HHMARL, for skills trained in JSBSim; default none)")
    ap.add_argument("--num_missiles", type=int, default=None,
                    help="cannon bursts per aircraft, both teams (default: the env's 10, HHMARL; 1000 = practically unlimited)")
    ap.add_argument("--ammo_choices", type=int, nargs="+", default=None,
                    help="rule-robust commanders: every episode's burst limit drawn uniformly from these, e.g. 5 10 20 50 1000")
    ap.add_argument("--flat_max_log_std", type=float, default=0.0,
                    help="--flat with v4 skills: cap of the Gaussian's log_std after every update (0 -> std <= 1)")
    ap.add_argument("--out", required=True)
    cfg = ap.parse_args()
    import jsbsim
    os.makedirs(cfg.out, exist_ok=True)
    json.dump(vars(cfg), open(os.path.join(cfg.out, "config.json"), "w"), indent=1)
    tr = HierTrainer(cfg, os.path.dirname(jsbsim.__file__), load_skill_library(cfg.skills))
    tr.run(cfg.out)


if __name__ == "__main__":
    main()
