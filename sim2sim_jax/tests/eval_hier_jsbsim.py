"""Table I evaluation of a commander (or, with --mode flat, a flat FC policy) in HHMARL's JSBSim env, without writing
into the HHMARL folder.

Uses repro/evaluate.py (_write_battle_config, _run_episodes, summarize) with a temporary root whose
env/configs mirrors HHMARL's configs plus the generated n-vs-n battle config; HHMARL_RUNS_DIR points at a
runs dir holding the policy and the <task>_L4_<model> skills (of the commander, or flown by the opponents).
Flat policies use the flat_spec template and evaluate.py's flat horizon (10x the commander's: 10000 low-level steps).
usage: python tests/eval_hier_jsbsim.py --runs_dir DIR --policy NAME --n 3 --episodes 300 [--strategy aggressive]
       [--mode flat] [--config_set paper4]   (paper4: v4 skills with continuous actions)
       [--shield own [--shield_t 6 --shield_margin 300]]   (11-01: s2s.hier_env's safety shield on the learning team)
       [--own_skills DIR]   (11-01: the learning team's skills from another runs dir, e.g. hh_runs_v4safe; opponents keep
                             the skills of --runs_dir, like eval_hier_jax --skills <safe> --opp_skills runs_v4)
       [--threat_defend] [--gate_km 4] [--rule cond [--rule_att_km 5 --rule_def_km 3]] [--fence_km 34]
                            (11-01: s2s.hier_env's hybrid leader / rule commander on the learning team)
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HH = os.path.join(os.path.dirname(ROOT), "HHMARL_AirCombat")


def make_root(template, n, strategy, horizon):
    tmp = tempfile.mkdtemp(prefix="s2s_hhroot_")
    os.makedirs(os.path.join(tmp, "env", "configs"))
    src = os.path.join(HH, "env", "configs")
    for f in os.listdir(src):
        os.symlink(os.path.join(src, f), os.path.join(tmp, "env", "configs", f))
    os.symlink(os.path.join(HH, "env", "base_actor"), os.path.join(tmp, "env", "base_actor"))
    sys.path.insert(0, HH)
    import repro.evaluate as ev
    ev.CFG_DIR = os.path.join(tmp, "env", "configs")
    name = f"eval_{template}_{n}vs{n}_{strategy}_h{horizon}"
    target = os.path.join(ev.CFG_DIR, f"{name}.yaml")
    if os.path.islink(target):
        os.unlink(target)
    ev._write_battle_config(template, n, strategy, horizon, name)
    return tmp, name


def _patch_root(tmp):
    import env.utils as eu
    eu.get_root_dir = lambda: tmp
    import env.missions as em
    import env.models as emo
    em.get_root_dir = lambda: tmp
    emo.get_root_dir = lambda: tmp
    _np_cross = np.cross

    def cross(x, y, *r, **k):
        x_, y_ = np.asarray(x), np.asarray(y)
        if x_.shape == (2,) and y_.shape == (2,):
            return x_[0] * y_[1] - x_[1] * y_[0]
        return _np_cross(x, y, *r, **k)
    np.cross = cross


def _install_shield(shield_t, margin):
    """s2s.hier_env.HierEnv._shield in HHMARL (11-01): every low-level step of a learning aircraft (HierTask; the
    scripted opponents are HierModel and keep their skills), the altitude predicted shield_t s ahead is checked against
    [altitude_limit + margin, altitude_limit_max - margin]; outside it, wings-level recovery controls replace the skill's
    action (pull-up at full throttle near the floor, push-over at half throttle near the ceiling, no firing) until the
    aircraft is back inside the band by 200 m and climbing / descending away from the limit, after at least 20 steps.
    Same law, constants and units as the JAX version. Returns the counter dict of shield-on low-level steps."""
    import env.missions as em
    from env.catalog import Catalog as c
    HT = em.HierTask
    get_ll0, reset0 = HT.get_ll_action, HT.reset
    st = {"mode": {}, "on": 0, "lo": 2500.0 + margin, "hi": 10000.0 - margin}

    def reset(self, env):
        st["mode"].clear()
        st["lo"] = float(getattr(env.config, "altitude_limit", 2500)) + margin
        st["hi"] = float(getattr(env.config, "altitude_limit_max", 10000)) - margin
        return reset0(self, env)

    def get_ll_action(self, obs, agent):
        act = get_ll0(self, obs, agent)
        g = agent.get_property_value
        h, vu = g(c.position_h_sl_m), -0.3048 * g(c.velocities_v_down_fps)
        phi, p, vc = g(c.attitude_roll_rad), g(c.velocities_p_rad_sec), 0.3048 * g(c.velocities_vc_fps)
        lo, hi = st["lo"], st["hi"]
        mode0, t = st["mode"].get(agent.aid, (0, 0))
        done = ((mode0 == 1 and vu > 0.0 and h > lo + 200.0) or (mode0 == 2 and vu < 0.0 and h < hi - 200.0)) and t >= 20
        mode = 0 if done else mode0
        if mode == 0:
            pred = h + vu * shield_t
            mode = 1 if pred < lo else (2 if pred > hi else 0)
        t = (t + 1 if mode == mode0 else 1) if mode > 0 else 0
        st["mode"][agent.aid] = (mode, t)
        if mode == 0:
            return act
        st["on"] += 1
        up = min(max(math.cos(phi), 0.0), 1.0)
        pull = 0.45 * min(max((220.0 / max(vc, 1.0)) ** 2, 0.35), 1.0)
        rec = [min(max(-0.8 * phi - 0.15 * p, -0.7), 0.7), -pull * up if mode == 1 else 0.3 * up, 0.0,
               1.0 if mode == 1 else 0.0, -1.0]
        return np.asarray(rec, dtype=np.asarray(act).dtype)

    HT.reset, HT.get_ll_action = reset, get_ll_action
    return st


# s2s.hier_env.FENCE_LAW (B3, 11-09): bank limit (deg), pull per load factor, vertical-speed feedback, held airspeed (m/s)
FENCE_LAW = {"f16": (70.0, 0.6, 0.004, 190.0), "A4": (80.0, 0.3, 0.004, 190.0)}


def _install_geofence(look, on_m, off_m):
    """s2s.hier_env.HierEnv._geofence in HHMARL (11-09, B3): every low-level step of a learning aircraft, its position
    predicted look s ahead along the horizontal velocity is checked against on_m from the map centre; beyond it, the
    per-airframe turn law (FENCE_LAW) banks toward the centre, holds the load factor and the airspeed, until the predicted
    position is within off_m after at least 20 steps. Install before _install_shield (the shield acts on top of it).
    Returns the counter dict of geofence-on low-level steps."""
    import env.missions as em
    from env.catalog import Catalog as c
    HT = em.HierTask
    get_ll0, reset0 = HT.get_ll_action, HT.reset
    st = {"mode": {}, "on": 0}

    def reset(self, env):
        st["mode"].clear()
        return reset0(self, env)

    def get_ll_action(self, obs, agent):
        act = get_ll0(self, obs, agent)
        n, e, _ = agent.get_position()
        vn, ve, _ = agent.get_velocity()
        rp = math.hypot(n + vn * look, e + ve * look)
        mode0, t = st["mode"].get(agent.aid, (0, 0))
        mode = (0 if (rp < off_m and t >= 20) else 1) if mode0 == 1 else (1 if rp > on_m else 0)
        t = t + 1 if mode > 0 else 0
        st["mode"][agent.aid] = (mode, t)
        if mode == 0:
            return act
        st["on"] += 1
        g = agent.get_property_value
        bank, c1, kv, vt = FENCE_LAW[getattr(agent, "model", "f16")]
        phi, p = g(c.attitude_roll_rad), g(c.velocities_p_rad_sec)
        vu, vc = -0.3048 * g(c.velocities_v_down_fps), 0.3048 * g(c.velocities_vc_fps)
        d = (math.atan2(-e, -n) - agent.get_rpy()[2] + math.pi) % (2 * math.pi) - math.pi
        phi_d = min(max(1.5 * d, -math.radians(bank)), math.radians(bank))
        ail = min(max(0.8 * (phi_d - phi) - 0.15 * p, -0.7), 0.7)
        sched = min(max((220.0 / max(vc, 1.0)) ** 2, 0.35), 1.0)
        pull = min(max(0.10 + c1 * (1.0 / max(math.cos(phi), 0.25) - 1.0) - kv * vu, 0.0), 0.9) * sched
        elev = -pull * min(max(math.cos(phi), 0.0), 1.0)
        thr = min(max(0.45 + 0.03 * (vt - vc), 0.0), 1.0)
        return np.asarray([ail, elev, 0.0, 2.0 * thr - 1.0, -1.0], dtype=np.asarray(act).dtype)

    HT.reset, HT.get_ll_action = reset, get_ll_action
    return st


def _own_skills(runs_dir):
    """The learning team's skills (HierTask.load_model) come from runs_dir; everything else (the commander policy, the
    opponents' HierModel skills) from HHMARL_RUNS_DIR as before."""
    import env.missions as em
    load0 = em.HierTask.load_model

    def load_model(self):
        old = os.environ.get("HHMARL_RUNS_DIR")
        os.environ["HHMARL_RUNS_DIR"] = runs_dir
        try:
            return load0(self)
        finally:
            os.environ["HHMARL_RUNS_DIR"] = old

    em.HierTask.load_model = load_model


def _install_leader(threat_defend, gate_m, rule, att_m, def_m, fence_m=None):
    """s2s.hier_env._rule_options on the learning team (HierTask.set_policy), same order as the JAX step: the rule
    commander replaces the policy's option (rule), a threatened aircraft defends (threat_defend: an alive enemy within
    def_m whose nose points at us within 30 deg while it is more than 90 deg off our nose), attack becomes engage when
    the nearest alive enemy is farther than gate_m. Rule options: defend if threatened, else attack within att_m, else
    engage. Positions and velocities are (north, east, up, vn, ve, vu) as in JAX."""
    import env.missions as em
    from env.utils import get_AO_TA_R
    set0 = em.HierTask.set_policy

    def set_policy(self, action, agent, env):
        fi = np.concatenate([agent.get_position(), agent.get_velocity()])
        threat, dn = False, math.inf
        for opp in agent.opponents:
            if not opp.alive:
                continue
            fj = np.concatenate([opp.get_position(), opp.get_velocity()])
            ata_ij, _, d = get_AO_TA_R(fi, fj)
            ata_ji = get_AO_TA_R(fj, fi)[0]
            dn = min(dn, d)
            threat = threat or (d < def_m and ata_ji < math.radians(30.0) and ata_ij > math.radians(90.0))
        a = int(action)
        if rule:
            a = 2 if threat else (0 if dn < att_m else 1)
        if threat_defend and threat:
            a = 2
        if gate_m is not None and a == 0 and dn > gate_m:
            a = 1
        if fence_m is not None and a == 2 and math.hypot(*fi[:2]) > fence_m:   # geofence: engage instead of defend
            a = 1
        return set0(self, a, agent, env)

    em.HierTask.set_policy = set_policy


def _install_situation():
    """s2s.hier_env.HierEnv._situation in HHMARL (11-09, B2): the commander observation of a learning aircraft
    (HierTask.get_obs) gets the situation token - alive shares of its team and of the enemy team, its own and its alive
    team's share of cannon bursts left, its altitude predicted 6 s ahead within the altitude band (0 floor, 1 ceiling)
    and its margin to the map edge (1 centre, 0 edge) - and the observation space grows by it, so that an exported
    situation-token commander (fc1 over 48 inputs, five tokens) loads. Same definitions and units as the JAX token."""
    import env.missions as em
    from env.catalog import Catalog as c
    from gymnasium import spaces
    HT = em.HierTask
    init0, obs0 = HT.__init__, HT.get_obs

    def __init__(self, *a, **k):
        init0(self, *a, **k)
        self.observation_space = spaces.Box(low=-1, high=1.0, shape=(self.observation_space.shape[0] + 6,))
        self.commander_obs_segments = tuple(self.commander_obs_segments) + (6,)

    def get_obs(self, env, agent, **kwargs):
        o = obs0(self, env, agent, **kwargs)
        g = agent.get_property_value
        team = [agent] + list(agent.partners)
        alive = [x for x in team if x.alive]
        share = lambda x: float(x.cannon.cannon_shots) / float(x.cannon.max_shots)
        lo = float(getattr(env.config, "altitude_limit", 2500))
        hi = float(getattr(env.config, "altitude_limit_max", 10000))
        h, vu = g(c.position_h_sl_m), -0.3048 * g(c.velocities_v_down_fps)
        n, e = agent.get_position()[:2]
        tok = [len(alive) / len(team), sum(1 for x in agent.opponents if x.alive) / len(agent.opponents), share(agent),
               sum(share(x) for x in alive) / max(len(alive), 1), min(max((h + 6.0 * vu - lo) / (hi - lo), -0.5), 1.5),
               min(max(1.0 - math.hypot(n, e) / (self.map_size / 2), -0.5), 1.0)]
        return np.concatenate([o, np.asarray(tok, np.float32)]).astype(np.float32)

    HT.__init__, HT.get_obs = __init__, get_obs


def _install_target_select():
    """s2s.hier_env's target_select in HHMARL (11-09, B4): the commander's action is option + 3 x target rank (0 the
    nearest, 1 the second-nearest alive enemy, distance-sorted like the commander observation); the target is fixed when
    the option is set and the learning aircraft's low-level observation (BaseMission.get_obs -> get_closest_opp) is
    taken against it while it is alive, against the nearest enemy otherwise. The commander observation (HierTask.get_obs
    uses BaseMission.get_closest_opp) is unchanged. Install after _install_leader (the rules see the option part)."""
    import env.missions as em
    from gymnasium import spaces
    HT = em.HierTask
    las0, set0, reset0 = HT.load_act_space, HT.set_policy, HT.reset
    closest = em.BaseMission.get_closest_opp

    def load_act_space(self):
        las0(self)
        self.action_space = spaces.Discrete(6)

    def reset(self, env):
        self._tgt = {}
        return reset0(self, env)

    def set_policy(self, action, agent, env):
        a = int(action)
        opps = closest(self, agent)
        rank = a // 3
        tgts = self.__dict__.setdefault("_tgt", {})
        tgts[agent.aid] = (opps[rank][0] if rank < len(opps) else opps[0][0]) if (opps and agent.alive) else None
        return set0(self, a % 3, agent, env)

    def get_closest_opp(self, agent):
        opps = closest(self, agent)
        t = self.__dict__.get("_tgt", {}).get(agent.aid)
        if t is not None and t.alive:
            opps = [o for o in opps if o[0] is t] + [o for o in opps if o[0] is not t]
        return opps

    HT.load_act_space, HT.set_policy, HT.reset, HT.get_closest_opp = load_act_space, set_policy, reset, get_closest_opp


def _run_episodes_tgt(job):
    """repro.evaluate._run_episodes for a target-selecting commander: the same loop, the option counts read the option
    part of the 6 actions (evaluate.py indexes three counters with the raw action)."""
    import random
    mode, task, policy_dir, seeds, env_kwargs = job
    import torch
    torch.set_num_threads(1)
    from algorithm.networks import act_with_policies, load_actors_from_checkpoint
    from env.env_spec import make_marl_env
    from env.utils import get_runs_dir, load_pretrained_actors
    env = make_marl_env(task=task, **env_kwargs)
    ckpt = load_pretrained_actors(os.path.relpath(policy_dir, get_runs_dir()))
    args, actors = load_actors_from_checkpoint(ckpt, env.get_obs_size(), env.get_action_space(), env.get_agent_models())
    keys, inner = env.agent_keys, env.env
    models = env.get_agent_models()
    out = []
    for seed in seeds:
        obs_dict, _ = env.reset(seed=int(seed))
        np.random.seed(int(seed))
        random.seed(int(seed))
        done, steps = False, 0
        opt_counts = {m: np.zeros(3) for m in set(models)}
        while not done:
            obs = np.array([obs_dict[k] for k in keys], dtype=np.float32)
            with torch.no_grad():
                act, _, _, _ = act_with_policies(args, actors, torch.as_tensor(obs).unsqueeze(0), deterministic=True)
            act = act[0].numpy()
            for i, k in enumerate(keys):
                if inner.agents[k].alive:
                    opt_counts[models[i]][int(act[i][0]) % 3] += 1
            obs_dict, _, term, trunc, _ = env.step({k: int(act[i][0]) for i, k in enumerate(keys)})
            steps += 1
            done = term["all"] or trunc["all"]
        opp = [inner.agents[a] for a in inner.opp_agent_ids]
        own = [inner.agents[a] for a in inner.rl_agent_ids]
        out.append({"seed": int(seed), "steps": steps,
                    "opp_dead": sum(not a.alive for a in opp), "opp_shot": sum(a.shotdown for a in opp),
                    "own_dead": sum(not a.alive for a in own), "own_shot": sum(a.shotdown for a in own),
                    "n_opp": len(opp), "n_own": len(own), "options": {m: c.tolist() for m, c in opt_counts.items()}})
    env.close()
    return out


def _ckpt_actions(path):
    """Number of commander actions of an exported checkpoint (3, or 6 for a target-selecting commander)."""
    import torch
    ck = torch.load(os.path.join(path, "checkpoint.pt"), map_location="cpu", weights_only=False)
    return int(ck["actors_state_dict"]["actor_0.output.weight"].shape[0])


def _is_situation_ckpt(path):
    """True for an exported commander with the situation token (five observation segments)."""
    import torch
    ck = torch.load(os.path.join(path, "checkpoint.pt"), map_location="cpu", weights_only=False)
    return len((ck.get("arch") or {}).get("obs_segments") or ()) == 5 and ck.get("task", "hier_spec") == "hier_spec"


_INSTALLED = None      # a pool process runs several chunks: patch HierTask once (11-16, the situation token stacked)


def worker(job):
    global _INSTALLED
    tmp, runs_dir, task, policy, seeds, mode, config_set, shield, own_skills, leader = job[:10]
    geofence = job[10] if len(job) > 10 else None
    os.environ.update(HHMARL_CONFIG_SET=config_set, HHMARL_RUNS_DIR=runs_dir, JSBSIM_DEBUG="0")
    if _INSTALLED is None:
        sys.path.insert(0, HH)
        _patch_root(tmp)
        import repro.evaluate                                    # noqa: F401  (imported before the patches, as before)
        if mode == "hier" and _is_situation_ckpt(os.path.join(runs_dir, policy)):
            _install_situation()
        ge = _install_geofence(*geofence) if geofence else None  # 11-09 B3: inside the shield
        st = _install_shield(*shield) if shield else None
        if own_skills:
            _own_skills(own_skills)
        if leader:
            _install_leader(*leader)
        tgt = mode == "hier" and _ckpt_actions(os.path.join(runs_dir, policy)) == 6
        if tgt:                                                  # 11-09 B4: outermost set_policy wrapper
            _install_target_select()
        _INSTALLED = (job[:4] + job[5:], st, ge, tgt)
    key, st, ge, tgt = _INSTALLED
    assert key == job[:4] + job[5:], "one evaluation configuration per pool"
    import repro.evaluate as ev
    sh0, ge0 = (st["on"] if st else 0), (ge["on"] if ge else 0)
    level = 2 if mode == "hier" else 3
    eps = (_run_episodes_tgt if tgt else ev._run_episodes)((mode, task, os.path.join(runs_dir, policy), seeds,
                                                            {"hierarchy_level": level, "training_level": 2, "rendering": False}))
    return eps, (st["on"] - sh0 if st else 0), (ge["on"] - ge0 if ge else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--mode", default="hier", choices=["hier", "flat"])
    ap.add_argument("--template", default=None, help="default: hier_spec / flat_spec")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--strategy", default="aggressive")
    ap.add_argument("--horizon", type=int, default=None, help="default: 1000 (hier) / 10000 (flat)")
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed0", type=int, default=100000)
    ap.add_argument("--config_set", default="paper3", help="HHMARL config set: paper3 (v3) or paper4 (v4)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--shield", default=None, choices=["own"], help="safety shield on the learning team (hier only)")
    ap.add_argument("--shield_t", type=float, default=6.0)
    ap.add_argument("--shield_margin", type=float, default=300.0)
    ap.add_argument("--own_skills", default=None, help="runs dir of the learning team's skills (default: --runs_dir)")
    ap.add_argument("--threat_defend", action="store_true", help="hybrid leader: defend when threatened from behind")
    ap.add_argument("--gate_km", type=float, default=None, help="hybrid leader: attack only within this range")
    ap.add_argument("--rule", default=None, choices=["cond"], help="rule commander on the learning team")
    ap.add_argument("--rule_att_km", type=float, default=5.0)
    ap.add_argument("--rule_def_km", type=float, default=3.0)
    ap.add_argument("--fence_km", type=float, default=None, help="geofence: engage instead of defend beyond this radius")
    ap.add_argument("--geofence", default=None, choices=["own"], help="11-09 B3: flight-level geofence turn law")
    ap.add_argument("--geofence_look", type=float, default=20.0)
    ap.add_argument("--geofence_on_km", type=float, default=37.0)
    ap.add_argument("--geofence_off_km", type=float, default=33.0)
    a = ap.parse_args()
    assert not (a.shield and a.mode != "hier"), "--shield needs --mode hier"
    a.template = a.template or f"{a.mode}_spec"
    a.horizon = a.horizon or (1000 if a.mode == "hier" else 10000)
    tmp, task = make_root(a.template, a.n, a.strategy, a.horizon)
    seeds = np.arange(a.seed0, a.seed0 + a.episodes)
    leader = ((a.threat_defend, None if a.gate_km is None else 1000.0 * a.gate_km, a.rule == "cond",
               1000.0 * a.rule_att_km, 1000.0 * a.rule_def_km, None if a.fence_km is None else 1000.0 * a.fence_km)
              if (a.threat_defend or a.gate_km is not None or a.rule or a.fence_km is not None) else None)
    assert not (leader and a.mode != "hier"), "leader options need --mode hier"
    chunks = [c for c in np.array_split(seeds, a.workers * 2) if len(c)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(worker, [(tmp, os.path.abspath(a.runs_dir), task, a.policy, c, a.mode, a.config_set,
                                 (a.shield_t, a.shield_margin) if a.shield else None,
                                 os.path.abspath(a.own_skills) if a.own_skills else None, leader,
                                 (a.geofence_look, 1000.0 * a.geofence_on_km, 1000.0 * a.geofence_off_km) if a.geofence else None)
                                for c in chunks])
    eps = [e for r, _, _ in res for e in r]
    sys.path.insert(0, HH)
    import repro.evaluate as ev
    s = ev.summarize(eps)
    s.update({"sim": "jsbsim", "mode": a.mode, "policy": a.policy, "n": a.n, "strategy": a.strategy, "horizon": a.horizon,
              "config_set": a.config_set, "wall_s": time.time() - t0})
    if a.own_skills:
        s["own_skills"] = a.own_skills
    if leader:   # evaluate.py counts the policy's options, not the executed ones (JAX counts executed options)
        s.update(threat_defend=a.threat_defend, gate_km=a.gate_km, rule=a.rule, rule_att_km=a.rule_att_km,
                 rule_def_km=a.rule_def_km, fence_km=a.fence_km)
    if a.shield:   # seconds of shield control per learning aircraft and battle (s2s: shield_s_own), 0.1 s steps
        s.update(shield=a.shield, shield_t=a.shield_t, shield_margin=a.shield_margin,
                 shield_s_own=0.1 * sum(on for _, on, _ in res) / max(1, sum(e["n_own"] for e in eps)))
    if a.geofence:   # seconds under the geofence per learning aircraft and battle (s2s: geofence_s_own)
        s.update(geofence=a.geofence, geofence_look=a.geofence_look, geofence_on_km=a.geofence_on_km,
                 geofence_off_km=a.geofence_off_km,
                 geofence_s_own=0.1 * sum(g for _, _, g in res) / max(1, sum(e["n_own"] for e in eps)))
    print(json.dumps(s))
    if a.out:
        json.dump({"summary": s, "episodes": eps}, open(a.out, "w"))


if __name__ == "__main__":
    main()
