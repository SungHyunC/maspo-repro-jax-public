"""Check of the JSBSim -> JAX state transfer of tests/plan_hier_jsbsim.py (11-20).

fdm  : one aircraft (f16, A4), JSBSim and the JAX FDM in lock-step from the same reset with the same random HHMARL-range
       controls (tests/divergence_growth.py) for --pre frames; then the JSBSim state is copied (fdm_state) and compared
       leaf by leaf with the lock-step JAX state; then JSBSim, the lock-step JAX state and the copy fly on with the same
       controls for 1-3 commander steps (150 frames each): position separation (ft) and velocity / attitude differences
       of copy-vs-JSBSim and lock-step-vs-JSBSim (= the normal JAX-vs-JSBSim parity).
env  : Table I battles in HHMARL (the --policy commander, seeds seed0..): at commander step t (0 and mid-battle) the state
       of all six aircraft is copied into a JAX HierEnv state (battle_snapshot + assemble); the JAX commander observation
       of the copy is compared with HHMARL's; then both simulators advance 1-3 commander steps with the same options (the
       commander's on HHMARL's observation; the opponents' options read back from HHMARL and given to JAX as opp_opt) and
       cannon hit probability 1 in both (deterministic hits): position (m), velocity (m/s), attitude (rad) differences of
       all aircraft alive in both, status / ammunition agreement. Reference (parity level): the same from t = 0 with the
       JAX state built by HierEnv.reset_from from HHMARL's initial conditions (as tests/parity_hier.py).
usage: python tests/check_transfer_jsbsim.py fdm [--pre 1000 3000] [--ics 3]
       python tests/check_transfer_jsbsim.py env --policy hh_runs_v4/hier_base_maspo_rllib_s3_30M [--seeds 3] [--at 0 40 120]
"""
import argparse
import collections
import os
import random
import sys
import time
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HH = os.path.join(os.path.dirname(ROOT), "HHMARL_AirCombat")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
os.environ.setdefault("JSBSIM_DEBUG", "0")

import plan_hier_jsbsim as PJ  # noqa: E402

R_FT = 20_925_646.3


def _leaf_report(x, s, paths, sizes):
    """max abs / relative difference per top-level field of two flattened FDM states"""
    out = collections.defaultdict(lambda: [0.0, 0.0, ""])
    labels = [p for p, n in zip(paths, sizes) for _ in range(n)]
    for p, a, b in zip(labels, x, s):
        d = abs(a - b)
        k = p[0] if p[0] != "P" else ("P:pid" if p[1].startswith("_pid/") else "P")
        if d > out[k][0]:
            out[k][0], out[k][2] = d, "/".join(p[1:])
        out[k][1] = max(out[k][1], d / max(abs(b), 1e-12) if d > 0 else 0.0)
    return out


def fdm_check(a):
    import jax
    from compare_jsbsim import JROOT, make_jsb
    from s2s.fdm import Aircraft
    for model in a.models:
        ac = Aircraft(model, JROOT)
        step, setc = jax.jit(ac.step), jax.jit(ac.set_controls)
        for ic in range(a.ics):
            rng = np.random.default_rng(300 + ic)
            lon, lat = rng.uniform(-0.13, 0.13, 2)
            h, psi, u = float(rng.integers(22000, 28000)), float(rng.integers(0, 350)), float(rng.integers(500, 1000))
            fdm = make_jsb(model, lon, lat, h, psi, u)
            s0 = ac.initial_state(lon, lat, h, psi, u)
            np_one = jax.tree_util.tree_map(np.asarray, s0)
            meta, lay = PJ.aircraft_layout(ac, np_one)
            pm = fdm.get_property_manager()
            exists = {k: bool(pm.hasNode(k)) for k in meta["P_keys"]}
            agent = types.SimpleNamespace(ac_sim=fdm, _s2s_rec=collections.deque(maxlen=2))
            flatten = lambda one: np.concatenate([np.ravel(np.asarray(PJ._get(one, p), np.float64)) for p in meta["paths"]])
            s, k, ctrl = s0, 0, None

            def frame(fs, js, x=None):
                """one frame of JSBSim (fs, with the history recorder) and of the JAX states js / x"""
                nonlocal k, ctrl
                if k % 10 == 0:
                    act = rng.integers([0, 0, 0, 0], [17, 11, 9, 9])
                    ctrl = (-0.8 + act[0] * 0.1, -0.8 + act[1] * 0.16, -0.5 + act[2] * 0.125, 0.3 + act[3] * 0.075)
                    for p, v in zip(("fcs/aileron-cmd-norm", "fcs/elevator-cmd-norm", "fcs/rudder-cmd-norm",
                                     "fcs/throttle-cmd-norm"), ctrl):
                        fs[p] = v
                    js = setc(js, *ctrl)
                    x = None if x is None else setc(x, *ctrl)
                g = fs.get_property_value
                agent._s2s_rec.append(np.array([g(p) for p in PJ.REC_PROPS]))
                fs.run()
                fs["propulsion/tank/contents-lbs"] = 1500
                k += 1
                return step(js), (None if x is None else step(x))

            # transfer right at the reset (no frame run yet), then after the --pre frames
            marks = sorted(set([0] + list(a.pre)))
            for n_pre in marks:
                while k < n_pre:
                    s, _ = frame(fdm, s)
                vals = PJ.fdm_state(agent, meta, exists)
                xf = np.concatenate([np.ravel(np.asarray(vals[p], np.float64)) for p in meta["paths"]])
                sn = jax.tree_util.tree_map(np.asarray, s)
                if np.dot(sn["q_i"], vals[("q_i",)]) < 0:        # q and -q: the same attitude (and qdot flips too)
                    sn["q_i"], sn["qdot"] = -sn["q_i"], -sn["qdot"]
                for key, _ in meta["pids"]:                      # in_prev2: only read by ab3 integrators (these are ab2)
                    sn["P"][key + "/in_prev2"] = vals[("P", key + "/in_prev2")]
                sf = flatten(sn)
                rep = _leaf_report(xf, sf, meta["paths"], [int(np.prod(x)) for x in lay[1]])
                worst = {kk: f"{v[0]:.1e}/{v[1]:.1e}" + (f" ({v[2]})" if kk.startswith("P") else "")
                         for kk, v in rep.items() if v[0] > 0}
                print(f"[{model} ic {ic}] frame {n_pre}: copy vs lock-step JAX, max abs/rel diff per field: {worst}",
                      flush=True)
                if n_pre == max(marks):
                    break
            # fly on: JSBSim, lock-step JAX (s) and the copy (x), 3 commander steps
            x = PJ.unflatten_fdm(xf, lay, np_one["gr"])
            x = jax.tree_util.tree_map(jax.numpy.asarray, x)
            k0 = k
            res = []
            while k < k0 + 450:
                s, x = frame(fdm, s, x)
                if (k - k0) % 150 == 0:
                    res.append(_sep(fdm, s, x))
            txt = " | ".join(f"+{i + 1} step: copy {c[0]:.1e} ft {c[1]:.1e} fps {c[2]:.1e} rad, lock-step {l[0]:.1e} ft "
                             f"{l[1]:.1e} fps {l[2]:.1e} rad" for i, (c, l) in enumerate(res))
            print(f"[{model} ic {ic}] after frame {k0}: {txt}", flush=True)


def _sep(fdm, s, x):
    """(position ft, velocity fps, attitude rad) differences of the JAX states x (copy) and s (lock-step) to JSBSim"""
    g = fdm.get_property_value
    ref = (g("position/lat-geod-deg"), g("position/long-gc-deg"), g("position/h-sl-ft"))
    vref = np.array([g("velocities/v-north-fps"), g("velocities/v-east-fps"), g("velocities/v-down-fps")])
    aref = np.array([g("attitude/roll-rad"), g("attitude/pitch-rad"), g("attitude/heading-true-rad")])
    out = []
    for st in (x, s):
        P = st["P"]
        pos = (float(P["position/lat-geod-deg"]), float(P["position/long-gc-deg"]), float(P["position/h-sl-ft"]))
        dlat = np.radians(pos[0] - ref[0]) * R_FT
        dlon = np.radians(pos[1] - ref[1]) * R_FT * np.cos(np.radians(ref[0]))
        v = np.array([float(P["velocities/v-north-fps"]), float(P["velocities/v-east-fps"]),
                      float(P["velocities/v-down-fps"])])
        att = np.array([float(P["attitude/roll-rad"]), float(P["attitude/pitch-rad"]),
                        float(P["attitude/heading-true-rad"])])
        da = np.abs((att - aref + np.pi) % (2 * np.pi) - np.pi)
        out.append((float(np.sqrt(dlat ** 2 + dlon ** 2 + (pos[2] - ref[2]) ** 2)), float(np.max(np.abs(v - vref))),
                    float(np.max(da))))
    return out


def env_check(a):
    import jax
    import jax.numpy as jnp
    import jsbsim
    import torch
    from eval_hier_jsbsim import _patch_root, make_root
    from s2s.hier_env import HierEnv, battle_roster
    from s2s.train_hier import load_skill_library
    torch.set_num_threads(1)
    policy_dir = os.path.abspath(a.policy)
    runs_dir = os.path.dirname(policy_dir)
    os.environ.update(HHMARL_CONFIG_SET="paper4", HHMARL_RUNS_DIR=runs_dir)
    tmp, task = make_root("hier_spec", 3, "aggressive", 1000)
    _patch_root(tmp)
    import repro.evaluate  # noqa: F401
    from algorithm.networks import act_with_policies, load_actors_from_checkpoint
    from env.env_spec import make_marl_env
    from env.utils import get_runs_dir, load_pretrained_actors
    PJ.install_recorder()
    roster = battle_roster(3)
    names = [r[0] for r in roster]
    lib = load_skill_library(runs_dir)
    jenv = HierEnv(os.path.dirname(jsbsim.__file__), lib, roster=roster, horizon=1000, training_level=2, hit_prob=1.0)
    metas, layout, tmpl = PJ.fdm_layout(jenv)
    step = jax.jit(jenv.step)
    obs_of = jax.jit(jenv.obs)
    reads = jax.jit(lambda s: (jenv.feats(jenv.reads(s)), jenv.reads(s)))
    reset_from = jax.jit(jenv.reset_from)
    env = make_marl_env(task=task, hierarchy_level=2, training_level=2, rendering=False)
    inner = env.env
    ckpt = load_pretrained_actors(os.path.relpath(policy_dir, get_runs_dir()))
    args, actors = load_actors_from_checkpoint(ckpt, env.get_obs_size(), env.get_action_space(), env.get_agent_models())
    exists = {}

    def cmd_act(obs_dict):
        obs = np.array([obs_dict[k] for k in env.agent_keys], dtype=np.float32)
        with torch.no_grad():
            act, _, _, _ = act_with_policies(args, actors, torch.as_tensor(obs).unsqueeze(0), deterministic=True)
        return obs, act[0].numpy()[:, 0].astype(np.int64)

    def copy_state(raw=False):
        """the planner's copy (plan_hier_jsbsim: battle_snapshot + exact_reset at a battle's first decision); raw: the
        property copy also at the first decision"""
        snap = PJ.battle_snapshot(inner, names, metas, exists)
        if not raw and snap["ll_steps"] == 0:
            PJ.exact_reset(snap, reset_from, metas)
        return jax.tree_util.tree_map(lambda v: jnp.asarray(v[0]), PJ.assemble([snap], layout, tmpl))

    def diffs(x, y):
        """max over aircraft alive in both: position m, velocity m/s, attitude rad (JAX features / reads)"""
        (fx, mx), (fy, my) = reads(x), reads(y)
        al = (np.asarray(x["status"]) == 0) & (np.asarray(y["status"]) == 0)
        if not al.any():
            return (np.nan, np.nan, np.nan)
        fx, fy = np.asarray(fx)[al], np.asarray(fy)[al]
        att = lambda m: np.stack([np.asarray(m["phi"]), np.asarray(m["theta"]), np.asarray(m["psi"])], 1)[al]
        da = np.abs((att(mx) - att(my) + np.pi) % (2 * np.pi) - np.pi)
        return (float(np.max(np.linalg.norm(fx[:, :3] - fy[:, :3], axis=1))),
                float(np.max(np.linalg.norm(fx[:, 3:] - fy[:, 3:], axis=1))), float(np.max(da)))

    rows = []
    for seed in range(a.seed0, a.seed0 + a.seeds):
        for t_at in a.at:
            obs_dict, _ = env.reset(seed=seed)
            np.random.seed(seed)
            random.seed(seed)
            ics = {aid: dict(inner.agents[aid].init_state) for aid in names}
            t, done = 0, False
            while t < t_at and not done:
                _, act = cmd_act(obs_dict)
                obs_dict, _, term, trunc, _ = env.step({k: int(act[i]) for i, k in enumerate(env.agent_keys)})
                t += 1
                done = term["all"] or trunc["all"]
            if done:
                print(f"seed {seed}: battle over before step {t_at}", flush=True)
                continue
            if t_at == 0:            # the parity reference (= the planner's state at a first decision, exact_reset):
                arr = lambda key: jnp.asarray([float(ics[aid][key]) for aid in names], jnp.float64)
                s0, _, _ = reset_from(arr("ic_long_gc_deg"), arr("ic_lat_geod_deg"), arr("ic_h_sl_ft"),
                                      arr("ic_psi_true_deg"), arr("ic_u_fps"))      # HierEnv.reset_from from HHMARL's ICs
                sources = {"reset_from": s0, "copy_raw": copy_state(raw=True)}
            else:
                sources = {"copy": copy_state()}
            hh_obs, act = cmd_act(obs_dict)
            dob = {k: float(np.max(np.abs(np.asarray(obs_of(v)) - hh_obs))) for k, v in sources.items()}
            alive_n = sum(inner.agents[x].alive for x in names)
            for ag in inner.agents.values():             # deterministic hits from here on (JAX: hit_prob 1)
                ag.cannon._Rhit_prob = 1.0
            res = {k: [] for k in sources}
            for kstep in range(3):
                if kstep:
                    _, act = cmd_act(obs_dict)
                obs_dict, _, term, trunc, _ = env.step({k: int(act[i]) for i, k in enumerate(env.agent_keys)})
                opp = jnp.asarray([PJ._opt_of(inner.agents[x]) for x in names], jnp.int32)
                y = copy_state()
                for k in sources:
                    sources[k] = step(sources[k], jnp.asarray(act, jnp.int32), jax.random.PRNGKey(kstep), opp)[0]
                    st_ok = bool(np.all(np.asarray(sources[k]["status"]) == np.asarray(y["status"])))
                    sh_ok = bool(np.all(np.asarray(sources[k]["c_shots"]) == np.asarray(y["c_shots"])))
                    res[k].append(diffs(sources[k], y) + (st_ok, sh_ok))
                if term["all"] or trunc["all"]:
                    break
            for k in sources:
                txt = " | ".join(f"+{i + 1}: {r[0]:.1e} m {r[1]:.1e} m/s {r[2]:.1e} rad"
                                 f"{'' if r[3] and r[4] else ' STATUS/AMMO DIFFER'}" for i, r in enumerate(res[k]))
                print(f"seed {seed} step {t_at:4d} ({alive_n} alive) {k:10s}: obs diff {dob[k]:.1e} | {txt}", flush=True)
                rows.append((seed, t_at, k, dob[k], res[k]))
    # summary per source and start (max over seeds)
    print("summary (max over battles): start, source, obs diff, then per commander step: position m / velocity m/s / "
          "attitude rad")
    for t_at in a.at:
        for k in ("reset_from", "copy_raw", "copy"):
            rr = [r for r in rows if r[1] == t_at and r[2] == k]
            if not rr:
                continue
            per = []
            for i in range(3):
                v = [r[4][i] for r in rr if len(r[4]) > i]
                if v:
                    per.append(tuple(np.nanmax([x[j] for x in v]) for j in range(3)) + (all(x[3] and x[4] for x in v),))
            print(f"  t={t_at:4d} {k:10s} obs {max(r[3] for r in rr):.1e} | " + " | ".join(
                f"+{i + 1}: {p[0]:.1e} / {p[1]:.1e} / {p[2]:.1e}{'' if p[3] else ' (status/ammo differ)'}"
                for i, p in enumerate(per)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["fdm", "env"])
    ap.add_argument("--models", nargs="+", default=["f16", "A4"])
    ap.add_argument("--ics", type=int, default=3)
    ap.add_argument("--pre", type=int, nargs="+", default=[1000, 3000])
    ap.add_argument("--policy", default="hh_runs_v4/hier_base_maspo_rllib_s3_30M")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=100000)
    ap.add_argument("--at", type=int, nargs="+", default=[0, 40, 120])
    a = ap.parse_args()
    t0 = time.time()
    fdm_check(a) if a.what == "fdm" else env_check(a)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
