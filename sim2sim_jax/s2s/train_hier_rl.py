"""RLlib-style MA-SPO / MA-PPO / MA-MARS commander training (audit 10-22, N3 / N4).

The paper trained its commanders with Ray RLlib, whose multi-agent PPO keeps one train batch per policy;
s2s.train_hier follows HHMARL's own learner instead (one minibatch stream of 85 env steps shared by both commanders,
one centralized critic V(s) shared by the three aircraft). This trainer changes only how the batch is used:
- per-policy minibatches of 256 agent transitions (RLlib sgd_minibatch_size; paper: "mini-batches of 256") drawn from
  that policy's own samples (F-16 commander: B1 + B3, A-4 commander: B2), 30 epochs (num_sgd_iter); slots of lost
  aircraft are left out (an RLlib batch holds the acting agents only) and minibatches past the acting samples are skipped;
- one centralized critic per policy on an agent-centric global state (the aircraft's own commander observation first,
  then the two other learning aircraft in roster order, 126), so every aircraft has its own value V^i (paper Eq. 1);
- advantages standardized per policy and the adaptive KL coefficient kept per policy (RLlib keeps both per policy);
  separate Adam states per policy.
Env, rewards, batch 3000 = 40 envs x 75 commander steps, gamma 0.995, lambda 1.0, eps 0.25, value loss clamped at 10
(coef 0.9), KL 0.2 / target 0.05, lr 1e-4 -> 1e-5 over 15M and entropy 0.05 -> 0 over 3M commander steps, per-agent
termination, Adam eps 1e-5 and the env options are those of s2s.train_hier.
Ablations (10-24, which RLlib difference matters; defaults = the RLlib style above):
  --critic shared          HHMARL's critic: one V(s) on the roster-order state, shared by the three aircraft
  --minibatch_mode joint   HHMARL's minibatching: one stream of --minibatch env steps (85) holding all aircraft, both
                           actors updated together, advantages standardized and the KL coefficient kept jointly
Saves commander_{f16,A4}.npz (as s2s.train_hier: tests/eval_hier_jax.py and export_commander read them),
critic_{f16,A4}.npz and critic.npz (= the F-16 critic, for export_commander).
usage: python -m s2s.train_hier_rl --skills runs_v4 --algo spo --total_steps 30000000 --num_envs 40 --rollout 75 --out DIR
"""
import argparse
import functools
import json
import os
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import policy as P
from .hier_env import HierEnv
from .train import decayed, policy_loss, save_json, save_npz, save_pickle
from .train_hier import GROUP_KEYS, GROUPS, load_skill_library

MB = 256                                                            # RLlib sgd_minibatch_size
AGENTS = {g: [a for a, gi in enumerate(GROUPS) if GROUP_KEYS[gi] == g] for g in GROUP_KEYS}   # f16 [0, 2], A4 [1]


def agent_centric(obs):
    """obs (..., A, 42) -> (..., A, 126): each aircraft's own commander observation first, then the other learning
    aircraft in roster order (HHMARL's critic state is the concatenation in roster order, zeros for lost aircraft)."""
    A = obs.shape[-2]
    rows = [jnp.concatenate([obs[..., a, :]] + [obs[..., b, :] for b in range(A) if b != a], -1) for a in range(A)]
    return jnp.stack(rows, -2)


class RLlibHierTrainer:
    def __init__(self, cfg, jsbsim_root, skills):
        self.cfg = cfg
        kw = {"skill_sampling": bool(getattr(cfg, "skill_sampling", False)),
              "win_reward": float(getattr(cfg, "win_reward", 0.0) or 0.0),
              "draw_penalty": float(getattr(cfg, "draw_penalty", 0.0) or 0.0)}
        if getattr(cfg, "opp_weights", None):
            kw["opp_weights"] = tuple(cfg.opp_weights)
        if getattr(cfg, "horizon", None):
            kw["horizon"] = int(cfg.horizon)
        if getattr(cfg, "throttle_max", None) is not None:
            kw["throttle_max"] = float(cfg.throttle_max)
        if getattr(cfg, "num_missiles", None):
            kw["num_missiles"] = int(cfg.num_missiles)
        if getattr(cfg, "ammo_choices", None):
            kw["ammo_choices"] = tuple(cfg.ammo_choices)
        if getattr(cfg, "opp_mix_alpha", None):
            kw["opp_mix_alpha"] = tuple(cfg.opp_mix_alpha)
            kw["opp_mix_max_attack"] = getattr(cfg, "opp_mix_max_attack", None)
        # 11-01 (stage 2 of the crash work): the safety shield, the hybrid leader's threat override and the attack gate
        # during training, and a separate skill library for the opponents (all off by default)
        if getattr(cfg, "shield", None):
            kw["shield_teams"] = {"own": (0,), "both": (0, 1)}[cfg.shield]
            kw["shield_t"], kw["shield_margin"] = float(cfg.shield_t), float(cfg.shield_margin)
        if getattr(cfg, "threat_defend", False):
            kw["threat_defend"] = True
        if getattr(cfg, "gate_km", None) is not None:
            kw["gate_attack_km"] = float(cfg.gate_km)
        if getattr(cfg, "opp_skills", None):
            kw["opp_skills"] = load_skill_library(cfg.opp_skills)
        # 11-09 research extensions (all off by default): B2 situation token, B1 opponent pool (scripted mixes with
        # Table I's mix held out, rule commanders with random ranges, earlier learned commanders)
        if getattr(cfg, "obs_aug", False):
            kw["obs_aug"] = True
        if getattr(cfg, "opp_pool", None):
            kw["opp_pool"] = tuple(cfg.opp_pool)
            kw["rule_att_range"], kw["rule_def_range"] = tuple(cfg.rule_att_range), tuple(cfg.rule_def_range)
            if cfg.rule_exclude:
                kw["rule_exclude"] = tuple(cfg.rule_exclude)
            if cfg.league:
                kw["league"] = [{g: P.from_state_dicts(dict(np.load(os.path.join(d, f"commander_{g}.npz"))))[0]
                                 for g in GROUP_KEYS} for d in cfg.league]
        if getattr(cfg, "target_select", False):
            kw["target_select"] = True
        if getattr(cfg, "opp_mix_exclude", None):
            kw["opp_mix_exclude"] = tuple(cfg.opp_mix_exclude)
        # training_level 2: the evaluate.py spawn, as s2s.train_hier (HHMARL train.py passes level + 1)
        self.env = HierEnv(jsbsim_root, skills, training_level=2, **kw)
        # observation segments of the actors and of the agent-centric critic state (B2: five tokens per aircraft)
        self.seg = P.AUG_SEGMENTS if self.env.obs_aug else P.CMD_SEGMENTS
        self.state_seg = self.seg * 3
        self.E, self.T, self.A = cfg.num_envs, cfg.rollout, 3
        self.B = self.E * self.T
        self.opt = optax.inject_hyperparams(optax.adam)(learning_rate=cfg.lr0, eps=1e-5)
        self.shared_critic = getattr(cfg, "critic", "per_policy") == "shared"
        self.joint = getattr(cfg, "minibatch_mode", "per_policy") == "joint"
        self.CK = ("shared",) if self.shared_critic else GROUP_KEYS          # critic parameter keys
        self._build()

    @staticmethod
    def _set_lr(o, lr):
        hp = dict(o.hyperparams)
        hp["learning_rate"] = jnp.asarray(lr, dtype=jnp.asarray(hp["learning_rate"]).dtype)
        return o._replace(hyperparams=hp)

    def _build(self):
        env, cfg, E, T, A = self.env, self.cfg, self.E, self.T, self.A
        SSEG = self.state_seg
        reset_v = jax.vmap(env.reset)
        step_v = jax.vmap(env.step)

        def act_one(pa, obs, key):
            acts, lps = [], []
            for a in range(A):
                lg = P.commander_logits(pa[GROUP_KEYS[GROUPS[a]]], obs[a])
                x = jax.random.categorical(jax.random.fold_in(key, a), lg)
                acts.append(x)
                lps.append(jax.nn.log_softmax(lg)[x])
            return jnp.stack(acts).astype(jnp.int32), jnp.stack(lps)
        act_v = jax.vmap(act_one, in_axes=(None, 0, 0))

        def values(pc, obs):
            """obs (E, A, 42) -> V^i (E, A), each aircraft's value from its policy's critic (--critic shared: HHMARL's
            V(s) on the roster-order state, the same for the three aircraft)."""
            if self.shared_critic:
                v = jax.vmap(lambda s: P.critic_value(pc["shared"], s, None, SSEG))(obs.reshape(obs.shape[0], -1))
                return jnp.broadcast_to(v[:, None], (obs.shape[0], A))
            st = agent_centric(obs)
            return jnp.stack([jax.vmap(lambda s, p=pc[GROUP_KEYS[GROUPS[a]]]: P.critic_value(p, s, None, SSEG))(st[:, a])
                              for a in range(A)], 1)

        def rollout(pa, pc, env_state, obs, alive, key):
            def body(carry, _):
                env_state, obs, alive, key = carry
                key, k_a, k_e, k_r = jax.random.split(key, 4)
                acts, logp = act_v(pa, obs, jax.random.split(k_a, E))
                val = values(pc, obs)
                s2, obs2, _, rew, adone, term, trunc, info = step_v(env_state, acts, jax.random.split(k_e, E))
                done = term | trunc
                v_final = values(pc, obs2)                       # bootstrap of a time-limit truncation
                rs, ro, _ = reset_v(jax.random.split(k_r, E))
                sel = lambda r, x: jnp.where(done.reshape((-1,) + (1,) * (x.ndim - 1)), r, x)
                s3 = jax.tree_util.tree_map(sel, rs, s2)
                obs3 = sel(ro, obs2)
                alive3 = jnp.where(done[:, None], True, ~adone)
                f32 = lambda x: x.astype(jnp.float32)
                fin = lambda x: jnp.nan_to_num(f32(x), nan=0.0, posinf=0.0, neginf=0.0)
                tr = {"obs": obs, "act": acts, "logp": f32(logp), "val": f32(val), "rew": fin(rew),
                      "active": f32(alive), "aterm": f32(alive & adone), "term": f32(term), "trunc": f32(trunc),
                      "v_final": fin(v_final), "opp_dead": info["opp_dead"], "own_dead": info["own_dead"], "done": done,
                      "kind": env_state["opp_kind"] if "opp_kind" in env_state else jnp.zeros(E, jnp.int32)}
                return (s3, obs3, alive3, key), tr
            (env_state, obs, alive, key), traj = jax.lax.scan(body, (env_state, obs, alive, key), None, length=T)
            return env_state, obs, alive, traj, values(pc, obs).astype(jnp.float32)

        def gae(traj, last_val):
            """GAE with each aircraft's own value (T, E, A); a lost aircraft's return ends there."""
            g, lam = cfg.gamma, cfg.lam
            V = traj["val"]
            nxt = jnp.concatenate([traj["val"][1:], last_val[None]], 0)
            nxt = jnp.where(traj["trunc"][:, :, None] > 0, traj["v_final"], nxt)
            own_on = 1.0 - traj["aterm"]
            boot = (1.0 - traj["term"])[:, :, None] * own_on
            cont = (1.0 - jnp.maximum(traj["term"], traj["trunc"]))[:, :, None] * own_on
            delta = traj["rew"] + g * nxt * boot - V

            def back(gv, x):
                d, c = x
                gv = d + g * lam * c * gv
                return gv, gv
            _, adv = jax.lax.scan(back, jnp.zeros((E, A), jnp.float32), (delta, cont), reverse=True)
            return adv, adv + V

        def policy_data(traj, adv, ret, g):
            """The transitions of policy g's aircraft as one batch, advantages standardized over its acting samples."""
            ag = AGENTS[g]
            take = lambda x: jnp.concatenate([x[:, :, a] for a in ag], 0).reshape((len(ag) * self.B,) + x.shape[3:])
            o = traj["obs"]
            st = (jnp.broadcast_to(o.reshape(o.shape[:2] + (1, -1)), o.shape[:3] + (o.shape[3] * A,)) if self.shared_critic
                  else agent_centric(o))
            d = {"obs": take(o), "state": take(st), "act": take(traj["act"]),
                 "logp": take(traj["logp"]), "adv": take(adv), "ret": take(ret), "active": take(traj["active"])}
            m = d["active"]
            n = jnp.maximum(m.sum(), 1.0)
            mu = (d["adv"] * m).sum() / n
            sd = jnp.sqrt((((d["adv"] - mu) ** 2) * m).sum() / n)
            d["adv"] = (d["adv"] - mu) / (sd + 1e-5)
            return d

        def train_policy(n, p, pc_g, o_a, o_c, d, key, ent_coef, kl_coef, lr):
            """30 epochs of 256-sample minibatches over one policy's batch (n rows): actor and its critic."""
            nmb = -(-n // MB)
            pad = nmb * MB - n
            o_a, o_c = self._set_lr(o_a, lr), self._set_lr(o_c, lr)

            def loss_a(p, mb):
                la = jax.nn.log_softmax(jax.vmap(lambda o: P.commander_logits(p, o))(mb["obs"]))
                lp = jnp.take_along_axis(la, mb["act"][:, None], axis=1)[:, 0]
                ent = -jnp.sum(jnp.exp(la) * la, axis=1)
                lr_ = lp - mb["logp"]
                ratio = jnp.exp(lr_)
                w = mb["w"]
                nw = jnp.maximum(w.sum(), 1.0)
                pg = (policy_loss(cfg.algo, ratio, mb["adv"], cfg.eps) * w).sum() / nw
                en = (ent * w).sum() / nw
                kl = (((ratio - 1) - lr_) * w).sum() / nw
                clip = ((jnp.abs(ratio - 1.0) > cfg.eps) * w).sum() / nw
                return pg - ent_coef * en + kl_coef * kl, (pg, en, kl, clip)

            def loss_c(pc_g, mb):
                v = jax.vmap(lambda s: P.critic_value(pc_g, s, None, SSEG))(mb["state"])
                raw = (v - mb["ret"]) ** 2
                over = (raw > cfg.vf_clip).astype(jnp.float32)
                w = mb["w"]
                nw = jnp.maximum(w.sum(), 1.0)
                return cfg.vf_coef * (jnp.minimum(raw, cfg.vf_clip) * w).sum() / nw, (over * w).sum() / nw

            def epoch(carry, k):
                u = jax.random.uniform(k, (n,))
                order = jnp.argsort(jnp.where(d["active"] > 0, u, 1.0 + u))      # acting samples first, shuffled
                idx = jnp.concatenate([order, jnp.zeros(pad, order.dtype)])
                w = jnp.concatenate([d["active"][order], jnp.zeros(pad, jnp.float32)])
                mbs = {kk: v[idx].reshape((nmb, MB) + v.shape[1:]) for kk, v in d.items()}
                mbs["w"] = w.reshape(nmb, MB)

                def mb_step(carry, mb):
                    p, pc_g, o_a, o_c = carry
                    (la, aux), ga = jax.value_and_grad(loss_a, has_aux=True)(p, mb)
                    (lc, over), gc = jax.value_and_grad(loss_c, has_aux=True)(pc_g, mb)
                    ua, o_a2 = self.opt.update(ga, o_a, p)
                    uc, o_c2 = self.opt.update(gc, o_c, pc_g)
                    finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree_util.tree_leaves((ga, gc))]))
                    used = mb["w"].sum() > 0                    # minibatches past the acting samples: no update
                    ok = finite & used
                    keep = lambda new, old: jax.tree_util.tree_map(lambda a_, b_: jnp.where(ok, a_, b_), new, old)
                    p, pc_g = keep(optax.apply_updates(p, ua), p), keep(optax.apply_updates(pc_g, uc), pc_g)
                    o_a, o_c = keep(o_a2, o_a), keep(o_c2, o_c)
                    return (p, pc_g, o_a, o_c), jnp.stack([la, lc, aux[0], aux[1], aux[2], aux[3], over,
                                                           (used & ~finite).astype(jnp.float32), used.astype(jnp.float32)])
                return jax.lax.scan(mb_step, carry, mbs)
            (p, pc_g, o_a, o_c), m = jax.lax.scan(epoch, (p, pc_g, o_a, o_c), jax.random.split(key, cfg.epochs))
            return p, pc_g, o_a, o_c, m.reshape(-1, m.shape[-1])

        def train_joint(pa, pc, oa, oc, traj, adv, ret, key, ent_coef, kl_coef, lr):
            """--minibatch_mode joint: s2s.train_hier's update (minibatches of cfg.minibatch env steps with all aircraft,
            joint advantage standardization, one KL coefficient, one Adam over both actors / all critics) with this
            trainer's critics (per policy and agent-centric, or --critic shared)."""
            oa, oc = self._set_lr(oa, lr), self._set_lr(oc, lr)
            m = traj["active"]
            n = jnp.maximum(m.sum(), 1.0)
            mu = (adv * m).sum() / n
            sd = jnp.sqrt((((adv - mu) ** 2) * m).sum() / n)
            adv = (adv - mu) / (sd + 1e-5)
            B = self.B
            o = traj["obs"].reshape(B, A, -1)
            flat = {"obs": o, "state": o.reshape(B, -1) if self.shared_critic else agent_centric(o),
                    "act": traj["act"].reshape(B, A), "logp": traj["logp"].reshape(B, A), "adv": adv.reshape(B, A),
                    "ret": ret.reshape(B, A), "active": traj["active"].reshape(B, A)}
            mbsz = cfg.minibatch
            nmb = -(-B // mbsz)
            pad = nmb * mbsz - B

            def loss_a(pa, mb):
                tot, ent_t, kl_t, clip_t = 0.0, 0.0, 0.0, 0.0
                w = mb["w"]
                nw = jnp.maximum(w.sum(), 1.0)
                for a in range(A):
                    la = jax.nn.log_softmax(jax.vmap(lambda ob: P.commander_logits(pa[GROUP_KEYS[GROUPS[a]]], ob))(mb["obs"][:, a]))
                    lp = jnp.take_along_axis(la, mb["act"][:, a:a + 1], axis=1)[:, 0]
                    ent = -jnp.sum(jnp.exp(la) * la, axis=1)
                    lr_ = lp - mb["logp"][:, a]
                    ratio = jnp.exp(lr_)
                    msk = mb["active"][:, a] * w
                    nm = jnp.maximum(msk.sum(), 1.0)
                    tot = tot + (policy_loss(cfg.algo, ratio, mb["adv"][:, a], cfg.eps) * msk).sum() / nm
                    ent_t = ent_t + (ent * msk).sum() / nm
                    kl_t = kl_t + (((ratio - 1) - lr_) * w).sum() / nw
                    clip_t = clip_t + ((jnp.abs(ratio - 1.0) > cfg.eps) * w).sum() / nw
                return tot / A - ent_coef * (ent_t / A) + kl_coef * (kl_t / A), (tot / A, ent_t / A, kl_t / A, clip_t / A)

            def loss_c(pc, mb):
                if self.shared_critic:
                    v = jax.vmap(lambda s: P.critic_value(pc["shared"], s, None, SSEG))(mb["state"])[:, None]
                else:
                    v = jnp.stack([jax.vmap(lambda s, p=pc[GROUP_KEYS[GROUPS[a]]]: P.critic_value(p, s, None, SSEG))(
                        mb["state"][:, a]) for a in range(A)], 1)
                raw = (v - mb["ret"]) ** 2
                over = (raw > cfg.vf_clip).astype(jnp.float32)
                msk = mb["active"] * mb["w"][:, None]
                nn_ = jnp.maximum(msk.sum(), 1.0)
                return cfg.vf_coef * (jnp.minimum(raw, cfg.vf_clip) * msk).sum() / nn_, (over * msk).sum() / nn_

            def epoch(carry, k):
                perm = jax.random.permutation(k, B)
                idx = jnp.concatenate([perm, jnp.zeros(pad, perm.dtype)])
                w = jnp.concatenate([jnp.ones(B, jnp.float32), jnp.zeros(pad, jnp.float32)])
                mbs = {kk: v[idx].reshape((nmb, mbsz) + v.shape[1:]) for kk, v in flat.items()}
                mbs["w"] = w.reshape(nmb, mbsz)

                def mb_step(carry, mb):
                    pa, pc, oa, oc = carry
                    (la, aux), ga = jax.value_and_grad(loss_a, has_aux=True)(pa, mb)
                    (lc, over), gc = jax.value_and_grad(loss_c, has_aux=True)(pc, mb)
                    ua, oa2 = self.opt.update(ga, oa, pa)
                    uc, oc2 = self.opt.update(gc, oc, pc)
                    ok = jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree_util.tree_leaves((ga, gc))]))
                    keep = lambda new, old: jax.tree_util.tree_map(lambda a_, b_: jnp.where(ok, a_, b_), new, old)
                    pa, pc = keep(optax.apply_updates(pa, ua), pa), keep(optax.apply_updates(pc, uc), pc)
                    oa, oc = keep(oa2, oa), keep(oc2, oc)
                    return (pa, pc, oa, oc), jnp.stack([la, lc, aux[0], aux[1], aux[2], aux[3], over,
                                                        1.0 - ok.astype(jnp.float32), jnp.asarray(1.0)])
                return jax.lax.scan(mb_step, carry, mbs)
            (pa, pc, oa, oc), mm = jax.lax.scan(epoch, (pa, pc, oa, oc), jax.random.split(key, cfg.epochs))
            return pa, pc, oa, oc, mm.reshape(-1, mm.shape[-1])

        self._train_joint = jax.jit(train_joint)
        self._rollout = jax.jit(rollout)
        self._gae = jax.jit(gae)
        self._reset_v = jax.jit(reset_v)
        self._data = {g: jax.jit(functools.partial(policy_data, g=g)) for g in GROUP_KEYS}
        self._train = {g: jax.jit(functools.partial(train_policy, len(AGENTS[g]) * self.B)) for g in GROUP_KEYS}

    def run(self, out_dir):
        cfg = self.cfg
        os.makedirs(out_dir, exist_ok=True)
        key = jax.random.PRNGKey(cfg.seed)
        key, k0, k1, kc0, kc1, kr = jax.random.split(key, 6)
        od, seg, sseg = self.env.obs_dim, self.seg, self.state_seg
        na = self.env.n_actions                                 # B4: 6 = option x target
        pa = {"f16": P.init_commander_actor(k0, od, na, segments=seg), "A4": P.init_commander_actor(k1, od, na, segments=seg)}
        pc = ({"shared": P.init_commander_critic(kc0, 3 * od, sseg)} if self.shared_critic else
              {"f16": P.init_commander_critic(kc0, 3 * od, sseg), "A4": P.init_commander_critic(kc1, 3 * od, sseg)})
        if self.joint:                                   # one Adam over both actors / all critics (s2s.train_hier)
            oa, oc = self.opt.init(pa), self.opt.init(pc)
        else:
            oa = {g: self.opt.init(pa[g]) for g in GROUP_KEYS}
            oc = {k: self.opt.init(pc[k]) for k in self.CK}
        kl_coef = {g: cfg.kl_coef for g in GROUP_KEYS}
        step = 0
        if cfg.resume and os.path.exists(os.path.join(out_dir, "meta.json")):
            meta = json.load(open(os.path.join(out_dir, "meta.json")))
            load = lambda f: P.from_state_dicts(dict(np.load(os.path.join(out_dir, f))))[0]
            pa = {g: load(f"commander_{g}.npz") for g in GROUP_KEYS}
            pc = {k: load(f"critic_{k}.npz") for k in self.CK}
            with open(os.path.join(out_dir, "opt_state.pkl"), "rb") as f:
                st = pickle.load(f)
            oa = jax.tree_util.tree_map(jnp.asarray, st["oa"])
            oc = jax.tree_util.tree_map(jnp.asarray, st["oc"])
            step, kl_coef = int(meta["step"]), {g: float(v) for g, v in meta["kl_coef_per_policy"].items()}
        env_state, obs, _ = self._reset_v(jax.random.split(kr, self.E))
        alive = jnp.ones((self.E, self.A), bool)
        log = open(os.path.join(out_dir, "train_log.jsonl"), "a")
        t_start = time.time()
        last_save = step
        acc = {"n": 0, "win": 0, "loss": 0, "mutual": 0, "kills": 0.0, "deaths": 0.0, "ret": 0.0, "len": 0.0,
               "kn": np.zeros(3), "kw": np.zeros(3), "kk": np.zeros(3), "kd": np.zeros(3)}
        ep_ret = np.zeros(self.E)
        ep_len = np.zeros(self.E)
        stats = {}
        while step < cfg.total_steps:
            t0 = time.time()
            lr = decayed(step, cfg.lr0, cfg.lr1, 0, cfg.lr_steps)
            ent = decayed(step, cfg.ent0, cfg.ent1, 0, cfg.ent_steps)
            key, k_ro, k_f, k_a = jax.random.split(key, 4)
            env_state, obs, alive, traj, last_val = self._rollout(pa, pc, env_state, obs, alive, k_ro)
            adv, ret = self._gae(traj, last_val)
            if self.joint:
                pa, pc, oa, oc, mj = self._train_joint(pa, pc, oa, oc, traj, adv, ret, k_f, ent, kl_coef["f16"], lr)
                per = (("f16", np.asarray(mj)),)
            else:
                per = []
                for g, kk in (("f16", k_f), ("A4", k_a)):
                    d = self._data[g](traj, adv, ret)
                    ck = "shared" if self.shared_critic else g
                    pa[g], pc[ck], oa[g], oc[ck], m = self._train[g](pa[g], pc[ck], oa[g], oc[ck], d, kk, ent,
                                                                     kl_coef[g], lr)
                    per.append((g, np.asarray(m)))
            for g, m in per:
                used = m[:, 8] > 0
                mean_kl = float(m[used, 4].mean()) if used.any() else 0.0
                if cfg.kl_coef > 0:                          # RLlib's update_kl, per policy (joint: one coefficient)
                    if mean_kl > 2.0 * cfg.kl_target:
                        kl_coef[g] *= 1.5
                    elif mean_kl < 0.5 * cfg.kl_target:
                        kl_coef[g] *= 0.5
                    if self.joint:
                        kl_coef["A4"] = kl_coef["f16"]
                s = stats.setdefault(g, {"actor_loss": [], "critic_loss": [], "entropy": [], "kl": [], "clip": [],
                                         "vf_clipped": [], "mb_per_epoch": [], "skips": 0})
                s["actor_loss"].append(float(m[used, 0].mean()))
                s["critic_loss"].append(float(m[used, 1].mean()))
                s["entropy"].append(float(m[used, 3].mean()))
                s["kl"].append(mean_kl)
                s["clip"].append(float(m[used, 5].mean()))
                s["vf_clipped"].append(float(m[used, 6].mean()))
                s["mb_per_epoch"].append(float(used.sum()) / cfg.epochs)
                s["skips"] += int(m[:, 7].sum())
            step += self.B
            rew = np.asarray(traj["rew"]).mean(-1)
            done = np.asarray(traj["done"])
            od, wd = np.asarray(traj["opp_dead"]), np.asarray(traj["own_dead"])
            kd = np.asarray(traj["kind"])
            for t in range(self.T):
                ep_ret += rew[t]
                ep_len += 1
                dn = done[t]
                if dn.any():
                    acc["n"] += int(dn.sum())
                    w_, l_ = od[t][dn] == 3, wd[t][dn] == 3
                    acc["win"] += int(w_.sum())
                    acc["loss"] += int(l_.sum())
                    acc["mutual"] += int((w_ & l_).sum())
                    acc["kills"] += float(od[t][dn].sum())
                    acc["deaths"] += float(wd[t][dn].sum())
                    acc["ret"] += float(ep_ret[dn].sum())
                    np.add.at(acc["kn"], kd[t][dn], 1)
                    np.add.at(acc["kw"], kd[t][dn], w_.astype(float))
                    np.add.at(acc["kk"], kd[t][dn], od[t][dn].astype(float))
                    np.add.at(acc["kd"], kd[t][dn], wd[t][dn].astype(float))
                    acc["len"] += float(ep_len[dn].sum())
                    ep_ret[dn] = 0.0
                    ep_len[dn] = 0.0
            dt = time.time() - t0
            if acc["n"] >= cfg.log_episodes:
                n = acc["n"]
                rec = {"step": step, "episodes": n, "win": acc["win"] / n, "loss": acc["loss"] / n,
                       "mutual": acc["mutual"] / n, "kills_per_ep": acc["kills"] / n, "deaths_per_ep": acc["deaths"] / n,
                       "mean_ep_reward": acc["ret"] / n, "mean_ep_length": acc["len"] / n,
                       "actor_loss": float(np.mean(sum((v["actor_loss"] for v in stats.values()), []))),
                       "critic_loss": float(np.mean(sum((v["critic_loss"] for v in stats.values()), []))),
                       "entropy": float(np.mean(sum((v["entropy"] for v in stats.values()), []))),
                       "kl": float(np.mean(sum((v["kl"] for v in stats.values()), []))), "kl_coef": kl_coef["f16"],
                       "vf_clipped_frac": float(np.mean(sum((v["vf_clipped"] for v in stats.values()), []))),
                       "nonfinite_skips": sum(v["skips"] for v in stats.values()), "lr": lr, "ent_coef": ent,
                       "per_policy": {g: {"kl": float(np.mean(v["kl"])), "kl_coef": kl_coef[g], "entropy": float(np.mean(v["entropy"])),
                                          "clip_frac": float(np.mean(v["clip"])), "vf_clipped_frac": float(np.mean(v["vf_clipped"])),
                                          "minibatches_per_epoch": float(np.mean(v["mb_per_epoch"]))} for g, v in stats.items()},
                       "steps_per_sec": self.B / dt, "elapsed_min": (time.time() - t_start) / 60}
                if self.env.opp_pool is not None:                # B1: win rate by opponent kind
                    rec["win_by_kind"] = {nm: (float(acc["kw"][k] / acc["kn"][k]) if acc["kn"][k] else None)
                                          for k, nm in enumerate(("script", "rule", "league"))}
                    rec["episodes_by_kind"] = acc["kn"].astype(int).tolist()
                    rec["kills_by_kind"] = [round(float(acc["kk"][k] / acc["kn"][k]), 3) if acc["kn"][k] else None for k in range(3)]
                    rec["deaths_by_kind"] = [round(float(acc["kd"][k] / acc["kn"][k]), 3) if acc["kn"][k] else None for k in range(3)]
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
                acc = {k: (np.zeros(3) if k in ("kn", "kw", "kk", "kd") else 0) for k in acc}
                stats = {}
            if step - last_save >= cfg.save_every or step >= cfg.total_steps:
                self.save(out_dir, pa, pc, oa, oc, step, kl_coef)
                last_save = step
        log.close()

    def save(self, out_dir, pa, pc, oa, oc, step, kl_coef):
        for g in GROUP_KEYS:
            save_npz(os.path.join(out_dir, f"commander_{g}.npz"), P.to_numpy(pa[g]))
        for k in self.CK:
            save_npz(os.path.join(out_dir, f"critic_{k}.npz"), P.to_numpy(pc[k]))
        save_npz(os.path.join(out_dir, "critic.npz"), P.to_numpy(pc[self.CK[0]]))     # for export_commander
        save_pickle(os.path.join(out_dir, "opt_state.pkl"), {"oa": jax.device_get(oa), "oc": jax.device_get(oc)})
        save_json(os.path.join(out_dir, "meta.json"),                 # last: the step of a complete checkpoint
                  {"step": int(step), "kl_coef": float(kl_coef["f16"]),
                   "kl_coef_per_policy": {g: float(v) for g, v in kl_coef.items()}, "algorithm": self.cfg.algo,
                   "task": "hier_spec", "skills": self.cfg.skills, "trainer": "rllib_style",
                   "critic": "shared" if self.shared_critic else "per_policy",
                   "minibatch_mode": "joint" if self.joint else "per_policy"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skills", required=True, help="dir holding <task>_L4_<model> runs (JAX or HHMARL)")
    ap.add_argument("--algo", default="spo")
    ap.add_argument("--num_envs", type=int, default=40)
    ap.add_argument("--rollout", type=int, default=75)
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
    ap.add_argument("--skill_sampling", action="store_true")
    ap.add_argument("--opp_weights", type=float, nargs=3, default=None)
    ap.add_argument("--horizon", type=int, default=None)
    ap.add_argument("--win_reward", type=float, default=0.0)
    ap.add_argument("--draw_penalty", type=float, default=0.0)
    ap.add_argument("--opp_mix_alpha", type=float, nargs=3, default=None)
    ap.add_argument("--opp_mix_max_attack", type=float, default=None)
    ap.add_argument("--throttle_max", type=float, default=None)
    ap.add_argument("--num_missiles", type=int, default=None)
    ap.add_argument("--ammo_choices", type=int, nargs="+", default=None)
    ap.add_argument("--critic", default="per_policy", choices=["per_policy", "shared"])
    ap.add_argument("--minibatch_mode", default="per_policy", choices=["per_policy", "joint"])
    ap.add_argument("--minibatch", type=int, default=85, help="--minibatch_mode joint: env steps per minibatch")
    ap.add_argument("--shield", default=None, choices=["own", "both"], help="11-01: safety shield during training")
    ap.add_argument("--shield_t", type=float, default=6.0)
    ap.add_argument("--shield_margin", type=float, default=300.0)
    ap.add_argument("--threat_defend", action="store_true", help="11-01: defend when threatened from behind")
    ap.add_argument("--gate_km", type=float, default=None, help="11-01: attack only within this range of an enemy")
    ap.add_argument("--opp_skills", default=None, help="11-01: skill library flown by the opponents")
    ap.add_argument("--obs_aug", action="store_true", help="11-09 B2: situation token in the commander observation")
    ap.add_argument("--opp_pool", type=float, nargs=3, default=None,
                    help="11-09 B1: weights of scripted mix / rule commander / league opponents, one kind per episode")
    ap.add_argument("--opp_mix_exclude", type=float, nargs=4, default=None,
                    help="11-09 B1: a e d r, never draw scripted mixes within L1 distance r of (a, e, d)")
    ap.add_argument("--rule_att_range", type=float, nargs=2, default=(2.0, 8.0), help="B1 rule opponents (km)")
    ap.add_argument("--rule_def_range", type=float, nargs=2, default=(1.0, 5.0), help="B1 rule opponents (km)")
    ap.add_argument("--rule_exclude", type=float, nargs=4, default=None,
                    help="B1: att def da dd (km), never draw rule ranges with |att-a|<da and |def-d|<dd")
    ap.add_argument("--league", nargs="+", default=None, help="B1: commander run dirs of the league opponents")
    ap.add_argument("--target_select", action="store_true", help="11-09 B4: option x target (nearest / second-nearest)")
    ap.add_argument("--out", required=True)
    cfg = ap.parse_args()
    import jsbsim
    os.makedirs(cfg.out, exist_ok=True)
    json.dump(dict(vars(cfg), trainer="rllib_style", minibatch_per_policy=MB), open(os.path.join(cfg.out, "config.json"), "w"),
              indent=1)
    tr = RLlibHierTrainer(cfg, os.path.dirname(jsbsim.__file__), load_skill_library(cfg.skills))
    tr.run(cfg.out)


if __name__ == "__main__":
    main()
