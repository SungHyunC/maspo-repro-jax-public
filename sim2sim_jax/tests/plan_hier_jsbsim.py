"""Rollout planning at test time with JSBSim as the real world (11-20): the planner of tests/plan_hier_jax.py (sequential
multiagent rollout, K rollouts x H commander steps per option with common random numbers, opponents modelled as the
random 40/40/20 leader mix, change only when the paired gain exceeds z standard errors, no critic) on the JSBSim battles
of tests/eval_hier_jsbsim.py (HHMARL AircraftEnvHierSpec, Table I n-vs-n, aggressive opponents, horizon 1000, battle k =
seed0 + k, the per-battle seeding of repro/evaluate.py _run_episodes). At every commander decision of a battle the JSBSim
state of all aircraft is copied into a JAX HierEnv state (mapping below), the JAX planner chooses the learning team's
options on it, and they are applied in JSBSim. --plan_off: the commander's own options (argmax on the JAX observation of
the copied state) through the same path; with an exact copy these are the options of repro/evaluate.py, so --plan_off
reproduces the stored JSBSim Table I battles one by one (results_v4/table1_jsbsim_x_<tag>_3v3.json, --compare).

Processes: the main process runs the JAX planner (GPU in the batch job) once per decision round on every battle that waits
for a decision (one vmapped call, batch padded to a bucket size: --max_batch or a power of two >= --min_batch); spawned
worker processes run the JSBSim battles (one HHMARL env per battle, several battles per worker, interleaved). Every battle
keeps its own Python / numpy random state, so a battle does not depend on the interleaving. Planner keys: fold_in(seed,
commander step) of --plan_seed (independent of the batching). Workers do not import JAX.

State mapping (JSBSim FGFDMExec of each aircraft -> its entry of HierEnv state["fdm"][model], s2s.fdm.Aircraft layout):
  r_i, v_i, w_i        position/eci-{x,y,z}-ft, velocities/eci-{x,y,z}-fps, velocities/{p,q,r}i-rad_sec (ECI, body)
  epa, t               position/epa-rad, simulation/sim-time-sec
  q_i                  quaternion of Ti2b = Propagate.Tec2b * Ti2ec(epa) (FGMatrix33::GetQuaternion; q or -q, the same
                       attitude); JSBSim renormalizes its quaternion only when |q| - 1 >= 1e-10, the copy is unit
  qdot                 FGQuaternion::GetQDot(q_i, w_i), recomputed
  hist_v, hist_a       inertial velocity / acceleration before the last two frames (Adams-Bashforth histories of
                       FGPropagate; not exposed by JSBSim): recorded by a wrapper of AircraftSim.run_physics
  (first decision)     right after a reset no frame has run: the histories (JSBSim keeps the first RunIC frame's
                       acceleration) and the fuel flow (JSBSim sets fuel-flow-rate-pps at the first frame) are not
                       observable, so the FDM states of the battle's first decision come from HierEnv.reset_from with
                       HHMARL's initial conditions (the parity reset of tests/parity_hier.py) instead (exact_reset)
  pqridot, uvwidot     accelerations/{p,q,r}idot-rad_sec2, accelerations/{u,v,w}idot-ft_sec2 (of the last frame)
  uvwdot, body_accel   accelerations/{u,v,w}dot-ft_sec2; forces/fb{x,y,z}-total-lbs / inertia/mass-slugs
  P[...]               every property of the JAX property dict read by name (FCS outputs incl. actuator / kinematic
                       states, auxiliary values of the last frame the FCS reads, aero coefficients, controls)
                       exceptions: F-16 PID internals (not exposed): in_prev = the PID input of the last frame (= its
                       property); itotal = the JAX initial state's (0 / 6.25e-6 / 0 for roll-rate / g-load / yaw-load: the
                       FCS integrates once in the RunIC frames, where vc is still 0, the same for every initial condition,
                       and never again: the triggers are 1 above 20 / 5 / 10 kts); in_prev2 = in_prev (only used by ab3
                       integrators, these PIDs are ab2); fcs/mag-flap-pos-rad (not in JSBSim) = |flap-pos-rad|;
                       A-4 keys of F-16-only FCS inputs (alpha-norm, fbw-override, hook/canopy-engage) keep the JAX default
  eng                  propulsion/engine/n1, n2; n2norm = (n2 - IdleN2) / (MaxN2 - IdleN2) (FGTurbine::N2norm);
                       ff = 3600 * fuel-flow-rate-pps (FuelFlow_pph); aug = throttle-pos-norm > 1 (augmented F-16) else 0
  tanks, cg_prev       propulsion/tank[i]/contents-lbs (after HHMARL's refill), inertia/cg-{x,y,z}-in (last MassBalance)
  fw_lift              forces/fwz-aero-lbs (vFw(eLift), the lift of the last frame used for aero/cl-squared)
  gr                   the JAX default (ground reactions are off in the commander env: every aircraft crashes at 2.5 km)
  a destroyed aircraft's frozen state is copied with non-finite values set to 0 (it is masked everywhere in s2s).
Battle bookkeeping (HHMARL -> s2s): status (0 alive / 1 crash / 2 shot down, same codes); cannon status + 1 (INACTIVE -1 ->
C_INACTIVE 0, LAUNCHED 0 -> 1, HIT 1 -> 2, MISS 2 -> 3); c_shots = cannon_shots; c_shot_step = shot_step (low-level clock);
c_t = burst time _t; c_target = roster index of hit_target (-1 none); steps / ll_steps = env.steps / env.ll_steps (commander
steps, cannon clock); opt = the option of policy_to_use; alive_last = env._alive_last_step. Not copied (no JAX counterpart
needed): the opponents' next options (drawn by the planner's own opponent model, as in plan_hier_jax.py).

Checks: tests/check_transfer_jsbsim.py (state copy vs JSBSim / lock-step JAX), --plan_off --compare (battle by battle).
A stopped run resumes: finished battles are kept in <out>.partial.jsonl and skipped when the same command runs again.
--record_opts FILE (optional, 11-30): every commander decision of the battles run by this process, as JSON {"agents",
"options", ..., "battles": [{"seed", "episode" (the battle's record), "decisions": [{"step", "ll_step", "alive",
"chosen" (applied to the learning team), "base" (the commander's own option on the copied state: changed = chosen !=
base), "cmd" (HHMARL's own commander option)}]}]}, per aircraft in agent order; report_v4/seed_replays/watch_ext.py
--options_from replays a battle with these options in the renderer. Off unless given (nothing else changes).
usage: python tests/plan_hier_jsbsim.py --policy hh_runs_v4/hier_base_maspo_rllib_s3_30M --episodes 100 \
         --plan_h 10 --plan_k 8 --plan_z 1 [--plan_off] [--workers 8] [--max_batch 100] [--compare stored.json] --out X.json
       CPU tests: CUDA_VISIBLE_DEVICES= ... --host_devices 8 --min_batch 8 [--max_wall 1700]
"""
import argparse
import collections
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HH = os.path.join(os.path.dirname(ROOT), "HHMARL_AirCombat")
sys.path.insert(0, os.path.join(ROOT, "tests"))

TASKS = ("cannon", "track", "escape")
C_MAP = {-1: 0, 0: 1, 1: 2, 2: 3}        # HHMARL CannonSim status -> s2s.hier_env C_* codes
TRIADS = ("left-aileron", "right-aileron", "elevator", "rudder", "flap", "speedbrake", "spoiler")
REC_PROPS = ("velocities/eci-x-fps", "velocities/eci-y-fps", "velocities/eci-z-fps",
             "accelerations/uidot-ft_sec2", "accelerations/vidot-ft_sec2", "accelerations/widot-ft_sec2")
IC_KEYS = ("ic_long_gc_deg", "ic_lat_geod_deg", "ic_h_sl_ft", "ic_psi_true_deg", "ic_u_fps")   # HierEnv.reset_from order


# ------------------------------------------------------------------------------------------------------------------------
# numpy copies of s2s.fdm helpers (the workers do not import JAX)

def quat_from_mat(m):
    """s2s.fdm.quat_from_mat (FGMatrix33::GetQuaternion, no normalisation)."""
    m11, m12, m13 = m[0, 0], m[0, 1], m[0, 2]
    m21, m22, m23 = m[1, 0], m[1, 1], m[1, 2]
    m31, m32, m33 = m[2, 0], m[2, 1], m[2, 2]
    t = [1.0 + m11 + m22 + m33, 1.0 + m11 - m22 - m33, 1.0 - m11 + m22 - m33, 1.0 - m11 - m22 + m33]
    idx = int(np.argmax(t))
    s = 0.5 * math.sqrt(max(t[idx], 0.0))
    if idx == 0:
        return np.array([s, 0.25 * (m23 - m32) / s, 0.25 * (m31 - m13) / s, 0.25 * (m12 - m21) / s])
    if idx == 1:
        return np.array([0.25 * (m23 - m32) / s, s, 0.25 * (m12 + m21) / s, 0.25 * (m31 + m13) / s])
    if idx == 2:
        return np.array([0.25 * (m31 - m13) / s, 0.25 * (m12 + m21) / s, s, 0.25 * (m23 + m32) / s])
    return np.array([0.25 * (m12 - m21) / s, 0.25 * (m13 + m31) / s, 0.25 * (m23 + m32) / s, s])


def quat_qdot(q, w):
    """s2s.fdm.quat_qdot (FGQuaternion::GetQDot)."""
    p, qq, r = w
    return np.array([-0.5 * (q[1] * p + q[2] * qq + q[3] * r), 0.5 * (q[0] * p - q[3] * qq + q[2] * r),
                     0.5 * (q[3] * p + q[0] * qq - q[1] * r), 0.5 * (-q[2] * p + q[1] * qq + q[0] * r)])


# ------------------------------------------------------------------------------------------------------------------------
# JSBSim -> s2s state (worker side)

def install_recorder():
    """Wrap AircraftSim.run_physics / reload in this process: before every JSBSim frame of an alive aircraft keep its
    inertial velocity and acceleration (the last two frames), i.e. the Adams-Bashforth histories of FGPropagate."""
    import env.sim as hs
    AS = hs.AircraftSim
    if getattr(AS, "_s2s_recorder", False):
        return
    run0, reload0 = AS.run_physics, AS.reload

    def run_physics(self):
        if self.alive:
            g = self.ac_sim.get_property_value
            self._s2s_rec.append(np.array([g(p) for p in REC_PROPS]))
        return run0(self)

    def reload(self, *a, **k):
        self._s2s_rec = collections.deque(maxlen=2)
        return reload0(self, *a, **k)

    AS.run_physics, AS.reload, AS._s2s_recorder = run_physics, reload, True


def fdm_state(agent, meta, exists):
    """{path: value} of one aircraft's s2s.fdm state (paths of meta["paths"]) from its JSBSim instance."""
    fx = agent.ac_sim
    g = fx.get_property_value
    vec = lambda *names: np.array([g(n) for n in names], np.float64)
    out = {("t",): g("simulation/sim-time-sec")}
    epa = g("position/epa-rad")
    ce, se = math.cos(epa), math.sin(epa)
    ti2ec = np.array([[ce, se, 0.0], [-se, ce, 0.0], [0.0, 0.0, 1.0]])
    q = quat_from_mat(np.asarray(fx.get_propagate().get_Tec2b(), np.float64) @ ti2ec)
    w = vec("velocities/pi-rad_sec", "velocities/qi-rad_sec", "velocities/ri-rad_sec")
    v = vec(*REC_PROPS[:3])
    a = vec(*REC_PROPS[3:])
    rec = getattr(agent, "_s2s_rec", ())
    if len(rec) >= 2:
        hv, ha = np.stack([rec[-1][:3], rec[-2][:3]]), rec[-1][3:]
    elif len(rec) == 1:
        hv, ha = np.stack([rec[-1][:3], rec[-1][:3]]), rec[-1][3:]
    else:                                   # right after a reset (FGPropagate::InitializeDerivatives)
        hv, ha = np.stack([v, v]), a
    out.update({("epa",): epa, ("q_i",): q, ("w_i",): w, ("r_i",): vec("position/eci-x-ft", "position/eci-y-ft",
                                                                         "position/eci-z-ft"),
                ("v_i",): v, ("qdot",): quat_qdot(q, w), ("hist_v",): hv, ("hist_a",): ha,
                ("pqridot",): vec("accelerations/pidot-rad_sec2", "accelerations/qidot-rad_sec2",
                                  "accelerations/ridot-rad_sec2"),
                ("uvwidot",): a,
                ("uvwdot",): vec("accelerations/udot-ft_sec2", "accelerations/vdot-ft_sec2", "accelerations/wdot-ft_sec2"),
                ("body_accel",): vec("forces/fbx-total-lbs", "forces/fby-total-lbs", "forces/fbz-total-lbs")
                / g("inertia/mass-slugs"),
                ("cg_prev",): vec("inertia/cg-x-in", "inertia/cg-y-in", "inertia/cg-z-in"),
                ("fw_lift",): g("forces/fwz-aero-lbs"),
                ("tanks",): vec(*["propulsion/tank/contents-lbs" if i == 0 else f"propulsion/tank[{i}]/contents-lbs"
                                  for i in range(meta["n_tanks"])])})
    P = {k: (g(k) if exists[k] else meta["P0"][k]) for k in meta["P_keys"]}
    for base in TRIADS:                     # FGFCS keeps no |pos| for these: s2s.fdm.set_prop's linked value
        k = f"fcs/mag-{base}-pos-rad"
        if k in P and not exists[k] and f"fcs/{base}-pos-rad" in P:
            P[k] = abs(P[f"fcs/{base}-pos-rad"])
    for key, inp in meta["pids"]:           # FGPID internals (see the module docstring)
        x = -P[inp[1:]] if inp.startswith("-") else P[inp]
        P[key + "/in_prev"], P[key + "/in_prev2"], P[key + "/itotal"] = x, x, meta["P0"][key + "/itotal"]
    for k, x in P.items():
        out[("P", k)] = x
    n2 = g("propulsion/engine/n2")
    out.update({("eng", "n1"): g("propulsion/engine/n1"), ("eng", "n2"): n2,
                ("eng", "n2norm"): (n2 - meta["idlen2"]) / meta["n2_factor"],
                ("eng", "ff"): 3600.0 * g("propulsion/engine/fuel-flow-rate-pps"),
                ("eng", "aug"): 1.0 if (meta["aug2"] and P["fcs/throttle-pos-norm"] > 1.0) else 0.0})
    return out


def _opt_of(agent):
    """option index of the aircraft's current low-level policy (HierTask / HierModel policy_to_use)"""
    ms = agent.mission
    pol = getattr(ms, "policy_to_use", {}).get(agent.aid)
    if pol is None:
        return 0
    lib = ms.policies_by_model.get(agent.model, ms.policies)
    for i, t in enumerate(TASKS):
        if lib[t] is pol:
            return i
    return 0


def battle_snapshot(inner, names, metas, exists):
    """The s2s.hier_env state of one HHMARL battle (numpy): per airframe a (n_aircraft, D) block of flattened FDM states
    in roster order, and the battle bookkeeping."""
    fdm = {m: [] for m in metas}
    rows = {k: [] for k in ("status", "c_status", "c_shots", "c_shot_step", "c_t", "c_target", "opt", "alive_last")}
    for aid in names:
        ag = inner.agents[aid]
        m = ag.model
        if m not in exists:
            pm = ag.ac_sim.get_property_manager()
            exists[m] = {k: bool(pm.hasNode(k)) for k in metas[m]["P_keys"]}
        vals = fdm_state(ag, metas[m], exists[m])
        flat = np.concatenate([np.ravel(np.asarray(vals[p], np.float64)) for p in metas[m]["paths"]])
        if not ag.alive:
            flat = np.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0)
        fdm[m].append(flat)
        cn = ag.cannon
        rows["status"].append(int(ag.get_status()))
        rows["c_status"].append(C_MAP[int(cn._status)])
        rows["c_shots"].append(int(cn.cannon_shots))
        rows["c_shot_step"].append(int(cn.shot_step))
        rows["c_t"].append(float(getattr(cn, "_t", 0.0)))
        tgt = getattr(cn, "hit_target", None)
        rows["c_target"].append(names.index(tgt.aid) if tgt is not None and tgt.aid in names else -1)
        rows["opt"].append(_opt_of(ag))
        rows["alive_last"].append(aid in inner._alive_last_step)
    out = {k: np.asarray(v) for k, v in rows.items()}
    out["fdm"] = {m: np.stack(v) for m, v in fdm.items() if v}
    out["steps"], out["ll_steps"] = int(inner.steps), int(inner.ll_steps)
    out["ics"] = np.array([[float(inner.agents[aid].init_state[k]) for k in IC_KEYS] for aid in names])
    return out


# ------------------------------------------------------------------------------------------------------------------------
# worker: JSBSim battles

class Battle:
    """One HHMARL battle with its own random state (repro/evaluate.py _run_episodes for one seed, stepped from outside)."""

    def __init__(self, env):
        self.env, self.inner, self.keys = env, env.env, env.agent_keys
        self.models = env.get_agent_models()

    def start(self, seed):
        self.seed, self.t0 = int(seed), time.time()
        self.obs_dict, _ = self.env.reset(seed=self.seed)
        np.random.seed(self.seed)           # scripted opponents and the cannon use the global RNGs (evaluate.py)
        random.seed(self.seed)
        self.rs, self.nrs = random.getstate(), np.random.get_state()
        self.steps, self.done = 0, False
        self.opt_counts = {m: np.zeros(3) for m in set(self.models)}
        self.changed = self.decided = self.mismatch = 0

    def step(self, options):
        random.setstate(self.rs)
        np.random.set_state(self.nrs)
        for i, k in enumerate(self.keys):
            if self.inner.agents[k].alive:
                self.opt_counts[self.models[i]][int(options[i])] += 1
        self.obs_dict, _, term, trunc, _ = self.env.step({k: int(options[i]) for i, k in enumerate(self.keys)})
        self.rs, self.nrs = random.getstate(), np.random.get_state()
        self.steps += 1
        self.done = bool(term["all"] or trunc["all"])

    def record(self):
        opp = [self.inner.agents[a] for a in self.inner.opp_agent_ids]
        own = [self.inner.agents[a] for a in self.inner.rl_agent_ids]
        return {"seed": self.seed, "steps": self.steps,
                "opp_dead": sum(not a.alive for a in opp), "opp_shot": sum(a.shotdown for a in opp),
                "own_dead": sum(not a.alive for a in own), "own_shot": sum(a.shotdown for a in own),
                "n_opp": len(opp), "n_own": len(own), "options": {m: c.tolist() for m, c in self.opt_counts.items()},
                "own_crash": sum(a.crashed for a in own), "opp_crash": sum(a.crashed for a in opp),
                "changed": self.changed, "decided": self.decided, "cmd_mismatch": self.mismatch,
                "wall_s": time.time() - self.t0}


def worker_main(conn, cfg):
    """Battles in HHMARL: per round, send the waiting battles' states (and finished battles), get their options."""
    os.environ.update(HHMARL_CONFIG_SET=cfg["config_set"], HHMARL_RUNS_DIR=cfg["runs_dir"], JSBSIM_DEBUG="0",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    sys.path.insert(0, HH)
    from eval_hier_jsbsim import _patch_root
    _patch_root(cfg["tmp"])
    import repro.evaluate  # noqa: F401  (as in eval_hier_jsbsim.worker)
    import torch
    torch.set_num_threads(1)
    from algorithm.networks import act_with_policies, load_actors_from_checkpoint
    from env.env_spec import make_marl_env
    from env.utils import get_runs_dir, load_pretrained_actors
    install_recorder()
    kw = {"hierarchy_level": 2, "training_level": 2, "rendering": False}
    slots = [Battle(make_marl_env(task=cfg["task"], **kw)) for _ in range(cfg["quota"])]
    e0 = slots[0].env
    ckpt = load_pretrained_actors(os.path.relpath(cfg["policy_dir"], get_runs_dir()))
    args, actors = load_actors_from_checkpoint(ckpt, e0.get_obs_size(), e0.get_action_space(), e0.get_agent_models())
    names, metas, exists = cfg["names"], cfg["metas"], {}
    assert [e0.env.agents[a].model for a in names] == cfg["models"], "roster mismatch"
    live, done_recs, t_step = [], [], 0.0

    def request(b):
        """state of a battle waiting for its decision (+ HHMARL's own commander observation and greedy options)"""
        obs = np.array([b.obs_dict[k] for k in b.keys], dtype=np.float32)
        with torch.no_grad():
            act, _, _, _ = act_with_policies(args, actors, torch.as_tensor(obs).unsqueeze(0), deterministic=True)
        alive = np.array([b.inner.agents[k].alive for k in b.keys])
        return {"seed": b.seed, "snap": battle_snapshot(b.inner, names, metas, exists), "obs": obs,
                "cmd": act[0].numpy()[:, 0].astype(np.int64), "alive": alive}

    conn.send({"req": [], "done": [], "free": len(slots), "t_step": 0.0})
    while True:
        msg = conn.recv()
        if msg.get("stop"):
            break
        t0 = time.time()
        for b in live:
            o = msg["opts"][b.seed]
            ch, base = np.asarray(o["chosen"]), np.asarray(o["base"])
            alive = np.array([b.inner.agents[k].alive for k in b.keys])
            b.changed += int(np.sum((ch != base) & alive))
            b.decided += int(np.sum(alive))
            b.mismatch += int(np.sum((base != o["cmd"]) & alive))
            b.step(ch)
        for seed in msg.get("new", []):
            b = next(x for x in slots if x not in live)
            b.start(seed)
            live.append(b)
        reqs = []
        for b in list(live):
            if b.done or (cfg["max_wall"] and time.time() > cfg["deadline"]):
                rec = b.record()
                rec["finished"] = b.done
                done_recs.append(rec)
                live.remove(b)
            else:
                reqs.append(request(b))
        t_step = time.time() - t0
        conn.send({"req": reqs, "done": done_recs, "free": len(slots) - len(live), "t_step": t_step})
        done_recs = []
    for b in slots:
        b.env.close()


# ------------------------------------------------------------------------------------------------------------------------
# main: the JAX planner

def aircraft_layout(ac, one):
    """meta (for the workers) and (treedef, shapes, offsets) of one aircraft's s2s.fdm state `one` (numpy pytree of
    Aircraft ac), flattened without the ground-reaction state"""
    import jax
    from s2s.fdm import _prop_name
    one = {k: v for k, v in one.items() if k != "gr"}
    flat, treedef = jax.tree_util.tree_flatten_with_path(one)
    paths = [tuple(str(getattr(k, "key", k)) for k in path) for path, _ in flat]
    shapes = [np.shape(x) for _, x in flat]
    assert all(np.asarray(x).dtype == np.float64 for _, x in flat), "non-float64 FDM leaf"
    comps = [c for ch in ac.ac["fcs"] for c in ch["components"]]
    pids = [(f"_pid/{_prop_name(c['name'])}", c["inputs"][0]) for c in comps if c["type"] == "pid"]
    assert all(c["int_type"] != "ab3" for c in comps if c["type"] == "pid"), "ab3 PID: in_prev2 is needed"
    P0 = {k: float(v) for k, v in one["P"].items()}
    meta = {"paths": paths, "P_keys": [k for k in P0 if not k.startswith("_pid/")], "P0": P0, "pids": pids,
            "n_tanks": len(ac.tank_cap), "idlen2": float(ac.eng["idlen2"]), "n2_factor": float(ac.n2_factor),
            "aug2": bool(ac.eng["augmented"] and ac.eng["augmethod"] == 2)}
    return meta, (treedef, shapes, np.cumsum([0] + [int(np.prod(s)) for s in shapes]))


def _get(tree, path):
    """leaf of a nested dict at a path of keys"""
    for k in path:
        tree = tree[k]
    return tree


def unflatten_fdm(flat, lay, gr):
    """(..., D) flattened FDM states -> s2s.fdm state pytree (numpy) with the ground-reaction state gr (broadcast)"""
    import jax
    treedef, shapes, off = lay
    lead = flat.shape[:-1]
    fd = treedef.unflatten([flat[..., off[i]:off[i + 1]].reshape(lead + shp) for i, shp in enumerate(shapes)])
    fd["gr"] = jax.tree_util.tree_map(lambda v: np.broadcast_to(v, lead + np.shape(v)[len(lead):]), gr)
    return fd


def flatten_fdm(fd, paths):
    """s2s.fdm states with a leading aircraft axis -> (n_aircraft, D) in the order of paths"""
    n = np.shape(_get(fd, paths[0]))[0]
    return np.concatenate([np.asarray(_get(fd, p), np.float64).reshape(n, -1) for p in paths], axis=1)


def exact_reset(snap, reset_fn, metas):
    """First decision of a battle (no JSBSim frame run since the reset): JSBSim's Adams-Bashforth histories and fuel
    flow are not observable yet, its reset is: the FDM states of HierEnv.reset_from with HHMARL's initial conditions
    (the parity reset of tests/parity_hier.py, the same state to round-off) replace the copied ones."""
    import jax
    ic = snap["ics"]
    s0 = jax.tree_util.tree_map(np.asarray, reset_fn(*(ic[:, j] for j in range(len(IC_KEYS))))[0])
    for m in snap["fdm"]:
        snap["fdm"][m] = flatten_fdm(s0["fdm"][m], metas[m]["paths"])
    return snap


def fdm_layout(penv):
    """Per airframe: meta and flattened layout of one aircraft's s2s.fdm state; plus the state template of one battle."""
    import jax
    s0, _, _ = penv.reset_from(*(np.zeros(penv.N) for _ in range(2)), np.full(penv.N, 25000.0), np.zeros(penv.N),
                               np.full(penv.N, 800.0))
    tmpl = jax.tree_util.tree_map(np.asarray, s0)
    metas, layout = {}, {}
    for m in penv.models:
        metas[m], layout[m] = aircraft_layout(penv.ac[m], jax.tree_util.tree_map(lambda x: x[0], tmpl["fdm"][m]))
    return metas, layout, tmpl


def assemble(snaps, layout, tmpl):
    """list of battle snapshots -> batched s2s.hier_env state (numpy, leading battle axis)"""
    import jax
    B = len(snaps)
    s = {"fdm": {}}
    for m, lay in layout.items():
        flat = np.stack([x["fdm"][m] for x in snaps])                          # (B, n_m, D)
        gr = jax.tree_util.tree_map(lambda v: np.broadcast_to(v, (B,) + np.shape(v)), tmpl["fdm"][m]["gr"])
        s["fdm"][m] = unflatten_fdm(flat, lay, gr)
    for k, v in tmpl.items():
        if k == "fdm":
            continue
        if k in ("steps", "ll_steps"):
            s[k] = np.asarray([x[k] for x in snaps], dtype=v.dtype)
        else:
            s[k] = np.stack([x[k] for x in snaps]).astype(v.dtype)
    return s


def bucket(n, a, ndev=1):
    """batch size for n waiting battles: --max_batch when n is above half of it, else a power of two >= --min_batch
    (a multiple of the host devices)"""
    if n > a.max_batch // 2:
        return a.max_batch
    b = max(1, a.min_batch)
    while b < n:
        b *= 2
    return min(-(-b // ndev) * ndev, a.max_batch)


def summarize_eps(eps, team_n):
    sys.path.insert(0, HH)
    import repro.evaluate as ev
    fin = [e for e in eps if e.get("finished", True)]
    s = ev.summarize(fin) if fin else {"episodes": 0}
    n = max(1, len(fin))
    dec = sum(e["decided"] for e in eps)                 # per-decision statistics: all battles, unfinished ones too
    s.update({"unfinished": len(eps) - len(fin),
              "own_crashes_per_ep": sum(e["own_crash"] for e in fin) / n,
              "opp_crashes_per_ep": sum(e["opp_crash"] for e in fin) / n,
              "changed_share": sum(e["changed"] for e in eps) / max(1, dec),
              "cmd_mismatch_share": sum(e["cmd_mismatch"] for e in eps) / max(1, dec),
              "cmd_mismatch_battles": sum(e["cmd_mismatch"] > 0 for e in eps)})
    return s


def compare(eps, path):
    """per-battle comparison with a stored JSBSim evaluation (eval_hier_jsbsim.py --out) of the same seeds"""
    ref = {e["seed"]: e for e in json.load(open(path))["episodes"]}
    keys = ("steps", "opp_dead", "opp_shot", "own_dead", "own_shot")
    both = [e for e in eps if e.get("finished", True) and e["seed"] in ref]
    same = [e for e in both if all(e[k] == ref[e["seed"]][k] for k in keys)]
    same_opt = [e for e in same if e["options"] == ref[e["seed"]]["options"]]
    outc = lambda e: "win" if e["opp_dead"] == e["n_opp"] else ("loss" if e["own_dead"] == e["n_own"] else "draw")
    tab = collections.Counter((outc(ref[e["seed"]]), outc(e)) for e in both)
    win_r = np.array([outc(ref[e["seed"]]) == "win" for e in both])
    win_n = np.array([outc(e) == "win" for e in both])
    b01, b10 = int(np.sum(~win_r & win_n)), int(np.sum(win_r & ~win_n))
    from math import comb
    k, n = min(b01, b10), b01 + b10
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"ref": path, "paired": len(both), "identical": len(same), "identical_with_options": len(same_opt),
            "ref_win": float(win_r.mean()) if len(both) else None, "win": float(win_n.mean()) if len(both) else None,
            "outcome_table": {f"{a}->{b}": c for (a, b), c in sorted(tab.items())},
            "win_discordant": [b01, b10], "mcnemar_exact_p": p,
            "differing_seeds": [e["seed"] for e in both if e not in same][:50]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="HHMARL commander run dir, e.g. hh_runs_v4/hier_base_maspo_rllib_s3_30M")
    ap.add_argument("--skills", default=None, help="skill library of the planner's model (default: the policy's runs dir)")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--strategy", default="aggressive")
    ap.add_argument("--horizon", type=int, default=1000)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=100000)
    ap.add_argument("--config_set", default="paper4")
    ap.add_argument("--workers", type=int, default=None, help="JSBSim worker processes (default: CPUs of the taskset)")
    ap.add_argument("--max_batch", type=int, default=None, help="battles in flight = largest planner batch (default all)")
    ap.add_argument("--min_batch", type=int, default=8, help="smallest planner batch (padding; fewer recompilations)")
    ap.add_argument("--host_devices", type=int, default=1,
                    help="CPU tests: shard the planner batch over this many XLA host devices (pmap; JAX on CPU only)")
    ap.add_argument("--max_wall", type=float, default=0.0,
                    help="tests: after this many seconds, battles still running are stopped (reported as unfinished)")
    ap.add_argument("--plan_off", action="store_true", help="the commander's own options through the same path")
    ap.add_argument("--plan_h", type=int, default=10)
    ap.add_argument("--plan_k", type=int, default=8)
    ap.add_argument("--plan_z", type=float, default=1.0)
    ap.add_argument("--plan_gamma", type=float, default=0.995)
    ap.add_argument("--plan_opp", type=float, nargs=3, default=(0.4, 0.4, 0.2), help="the planner's opponent mix")
    ap.add_argument("--plan_seed", type=int, default=4242)
    ap.add_argument("--compare", default=None, help="stored JSBSim evaluation of the same commander (per-battle check)")
    ap.add_argument("--jax_cache", default=None, help="persistent XLA compilation cache dir (shared by the commanders)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--record_opts", default=None,
                    help="optional: write every decision's options (applied / commander's own) per battle to this JSON")
    a = ap.parse_args()
    if a.host_devices > 1:
        os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") +
                                   f" --xla_force_host_platform_device_count={a.host_devices}").strip()
    import jax
    import jax.numpy as jnp
    import jsbsim
    if a.jax_cache:
        os.makedirs(a.jax_cache, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", os.path.abspath(a.jax_cache))
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 5.0)
    from eval_hier_jax import STRATS, load_commander
    from eval_hier_jsbsim import make_root
    sys.path.insert(0, ROOT)
    from s2s import policy as P
    from s2s.hier_env import HierEnv, battle_roster
    from s2s.train_hier import load_skill_library

    t_start = time.time()
    policy_dir = os.path.abspath(a.policy)
    runs_dir = os.path.dirname(policy_dir)
    cmd = load_commander(argparse.Namespace(jax_run=None, flat=False, hh_ckpt=os.path.join(policy_dir, "checkpoint.pt")))
    assert P.cmd_n_actions(cmd["f16"]) == 3 and P.cmd_segments(cmd["f16"]) == P.CMD_SEGMENTS, "paper commanders only"
    roster = battle_roster(a.n)
    lib = load_skill_library(os.path.abspath(a.skills or runs_dir))
    penv = HierEnv(os.path.dirname(jsbsim.__file__), lib, roster=roster, horizon=a.horizon,
                   opp_weights=tuple(a.plan_opp), training_level=2)
    models = [r[1] for r in roster if r[2] == 0]
    A, H, K, G = len(models), a.plan_h, a.plan_k, a.plan_gamma
    metas, layout, tmpl = fdm_layout(penv)

    # ---- the planner (tests/plan_hier_jax.py: base_act / rollout / plan, without the critic option). The commander's
    # weights are an argument (not a constant of the compiled program), so that --jax_cache serves every commander.
    def base_act(cp, obs):
        return jnp.stack([jnp.argmax(P.commander_logits(cp[m], obs[i])) for i, m in enumerate(models)]).astype(jnp.int32)

    def rollout(cp, s, obs, a0, k):
        k1, k2 = jax.random.split(k)
        s1, obs1, _, r, _, term, trunc, _ = penv.step(s, a0, k1)

        def body(c, kk):
            s_, o_, ret, done, disc = c
            s2, o2, _, r2, _, t2, tr2, _ = penv.step(s_, base_act(cp, o_), kk)
            ret = ret + jnp.where(done, 0.0, disc * r2.sum())
            keep = lambda n, o: jnp.where(done, o, n)
            return (jax.tree_util.tree_map(keep, s2, s_), keep(o2, o_), ret, done | t2 | tr2, disc * G), None
        (_, _, ret, _, _), _ = jax.lax.scan(body, (s1, obs1, r.sum(), term | trunc, jnp.asarray(G)),
                                            jax.random.split(k2, H - 1))
        return ret

    def plan(cp, s, obs, key):
        base = base_act(cp, obs)
        if a.plan_off:
            return base, base
        alive = s["status"][jnp.asarray(penv.learn)] == 0
        keys = jax.random.split(key, K)
        chosen = base
        for i in range(A):                                   # aircraft one at a time (multiagent rollout)
            opts = jnp.repeat(jnp.arange(3, dtype=jnp.int32), K)
            kk = jnp.tile(keys, (3, 1))                      # the same K keys for every option
            sc = jax.vmap(lambda o, k: rollout(cp, s, obs, chosen.at[i].set(o), k))(opts, kk).reshape(3, K)
            d = sc - sc[chosen[i]]
            md = d.mean(1)
            se = (jnp.std(d, axis=1, ddof=1) if K > 1 else jnp.zeros(3)) / np.sqrt(K)
            ok = md > a.plan_z * se
            best = jnp.where(jnp.any(ok), jnp.argmax(jnp.where(ok, md, -jnp.inf)), chosen[i])
            chosen = chosen.at[i].set(jnp.where(alive[i], best, chosen[i]).astype(jnp.int32))
        return chosen, base

    kbase = jax.random.PRNGKey(a.plan_seed)

    def decide(cp, s, seeds, steps):
        obs = jax.vmap(penv.obs)(s)
        keys = jax.vmap(lambda x, y: jax.random.fold_in(jax.random.fold_in(kbase, x), y))(seeds, steps)
        chosen, base = jax.vmap(lambda s_, o_, k_: plan(cp, s_, o_, k_))(s, obs, keys)
        return chosen, base, obs

    ndev = jax.local_device_count() if a.host_devices > 1 else 1
    if ndev > 1:
        decide_p = jax.pmap(decide, in_axes=(None, 0, 0, 0))

        def decide_fn(cp, s, seeds, steps):
            r = lambda x: x.reshape((ndev, x.shape[0] // ndev) + x.shape[1:])
            out = decide_p(cp, jax.tree_util.tree_map(r, s), r(seeds), r(steps))
            return jax.tree_util.tree_map(lambda x: x.reshape((-1,) + x.shape[2:]), out)
    else:
        decide_fn = jax.jit(decide)
    cmd_dev = jax.device_put(cmd)
    reset_one = jax.jit(penv.reset_from)

    # ---- the JSBSim workers
    tmp, task = make_root("hier_spec", a.n, a.strategy, a.horizon)
    ncpu = len(os.sched_getaffinity(0))
    W = a.workers or ncpu
    seeds = list(range(a.seed0, a.seed0 + a.episodes))
    # resume (a batch slot may stop the job): every finished battle is appended to <out>.partial.jsonl; a restarted run
    # skips them (a battle depends only on its seed: same JSBSim battle, same planner keys)
    part_path = a.out + ".partial.jsonl"
    done_prev = {}
    if os.path.exists(part_path):
        for ln in open(part_path):
            if ln.strip():
                e = json.loads(ln)
                if e.get("finished", True) and a.seed0 <= e["seed"] < a.seed0 + a.episodes:
                    done_prev[e["seed"]] = e
        seeds = [x for x in seeds if x not in done_prev]
        print(f"resume: {len(done_prev)} battles already finished in {part_path}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    part_f = open(part_path, "a")
    a.max_batch = a.max_batch or a.episodes
    if ndev > 1:
        a.max_batch = -(-a.max_batch // ndev) * ndev
        a.min_batch = max(a.min_batch, ndev)
    W = max(0, min(W, a.max_batch, len(seeds)))
    quota = -(-min(a.max_batch, len(seeds)) // W) if W else 0
    names = [r[0] for r in roster]
    cfg = {"tmp": tmp, "task": task, "runs_dir": runs_dir, "policy_dir": policy_dir, "config_set": a.config_set,
           "quota": quota, "names": names, "models": [r[1] for r in roster], "metas": metas,
           "max_wall": a.max_wall, "deadline": t_start + a.max_wall}
    ctx = mp.get_context("spawn")
    pipes, procs = [], []
    for _ in range(W):
        here, there = ctx.Pipe()
        p = ctx.Process(target=worker_main, args=(there, cfg), daemon=True)
        p.start()
        pipes.append(here)
        procs.append(p)
    print(f"{W} JSBSim workers x {quota} battles, planner on {jax.devices()[0].platform} x {ndev}, "
          f"{'plan off' if a.plan_off else f'h{H}k{K}z{a.plan_z:g}'}, {a.episodes} battles from seed {a.seed0}", flush=True)

    pool = collections.deque(seeds)
    in_flight = [0] * W
    eps, rounds = [], []
    rec_opts = {}                                        # --record_opts: seed -> decisions
    obs_diff = {"max": 0.0, "n_over_1e-4": 0, "n": 0}
    active = [True] * W
    msgs = [pipes[w].recv() for w in range(W)]
    t_last = time.time()
    while any(active):
        reqs, owner = [], []
        for w in range(W):
            if not active[w]:
                continue
            m = msgs[w]
            eps.extend(m["done"])
            in_flight[w] -= len(m["done"])
            for e in m["done"]:
                if e.get("finished", True):
                    part_f.write(json.dumps(e) + "\n")
                    part_f.flush()
            for r in m["req"]:
                reqs.append(r)
                owner.append(w)
        n_real = len(reqs)
        t0 = time.time()
        opts = {}
        if n_real:
            for r in reqs:
                if r["snap"]["ll_steps"] == 0:
                    exact_reset(r["snap"], reset_one, metas)
            bsz = bucket(n_real, a, ndev)
            pad = reqs + [reqs[0]] * (bsz - n_real)
            s = jax.device_put(assemble([r["snap"] for r in pad], layout, tmpl))
            sd = jnp.asarray([r["seed"] for r in pad], jnp.uint32)
            st = jnp.asarray([r["snap"]["steps"] for r in pad], jnp.uint32)
            chosen, base, obs = jax.device_get(decide_fn(cmd_dev, s, sd, st))
            for j, r in enumerate(reqs):
                d = np.abs(obs[j] - r["obs"])[r["alive"]]
                dm = float(d.max()) if d.size else 0.0
                obs_diff["max"] = max(obs_diff["max"], dm)
                obs_diff["n_over_1e-4"] += int(dm > 1e-4)
                obs_diff["n"] += 1
                opts[r["seed"]] = {"chosen": chosen[j].tolist(), "base": base[j].tolist(), "cmd": r["cmd"].tolist()}
                if a.record_opts:
                    rec_opts.setdefault(int(r["seed"]), []).append(
                        {"step": int(r["snap"]["steps"]), "ll_step": int(r["snap"]["ll_steps"]),
                         "alive": [bool(x) for x in r["alive"]], **{k: [int(x) for x in v]
                                                                   for k, v in opts[r["seed"]].items()}})
        t_plan = time.time() - t0
        t_step = max((msgs[w]["t_step"] for w in range(W) if active[w]), default=0.0)
        if n_real:
            rounds.append((n_real, bsz, round(t_plan, 3), round(t_step, 3)))
        for w in range(W):
            if not active[w]:
                continue
            new = []
            while pool and in_flight[w] < quota and msgs[w]["free"] - len(new) > 0 and \
                    not (a.max_wall and time.time() > t_start + a.max_wall):
                new.append(pool.popleft())
            in_flight[w] += len(new)
            if in_flight[w] == 0 and not new:
                pipes[w].send({"stop": True})
                active[w] = False
                continue
            pipes[w].send({"opts": {r["seed"]: opts[r["seed"]] for r in msgs[w]["req"]}, "new": new})
        for w in range(W):
            if active[w]:
                msgs[w] = pipes[w].recv()
        if time.time() - t_last > 60 or not any(active):
            t_last = time.time()
            fin = [e for e in eps if e.get("finished", True)]
            print(f"{time.time() - t_start:.0f} s: round {len(rounds)}, {n_real} waiting (batch {bsz if n_real else 0}),"
                  f" plan {t_plan:.2f} s, JSBSim {t_step:.2f} s, {len(fin)} finished, wins {sum(e['opp_dead'] == e['n_opp'] for e in fin)},"
                  f" obs diff max {obs_diff['max']:.1e}", flush=True)
    for p in procs:
        p.join(timeout=60)
    part_f.close()
    rr = np.array(rounds, dtype=np.float64) if rounds else np.zeros((0, 4))
    dec = sum(e["steps"] for e in eps)                   # timing: the battles run by this process
    fin = [e for e in eps if e.get("finished", True)]
    eps = sorted(list(done_prev.values()) + eps, key=lambda e: e["seed"])
    s = summarize_eps(eps, a.n)
    s["resumed_battles"] = len(done_prev)
    s.update({"sim": "jsbsim", "planner": "jax", "policy": a.policy, "n": a.n, "strategy": a.strategy,
              "horizon": a.horizon, "seed0": a.seed0, "config_set": a.config_set,
              "plan": {"off": a.plan_off, "h": H, "k": K, "gamma": G, "critic": False, "z": a.plan_z,
                       "opp_model": list(a.plan_opp), "seed": a.plan_seed, "skills": a.skills or runs_dir},
              "obs_diff": obs_diff, "workers": W, "max_batch": a.max_batch, "min_batch": a.min_batch,
              "platform": jax.devices()[0].platform, "host_devices": ndev,
              "timing": {"wall_s": time.time() - t_start, "rounds": len(rounds), "decisions": dec,
                         "plan_s_total": float(rr[:, 2].sum()), "jsbsim_s_total": float(rr[:, 3].sum()),
                         "plan_s_per_round": float(rr[:, 2].mean()) if len(rr) else None,
                         "plan_s_per_decision": float(rr[:, 2].sum() / max(1, rr[:, 0].sum())),
                         "jsbsim_s_per_round": float(rr[:, 3].mean()) if len(rr) else None,
                         "battle_wall_s_mean": float(np.mean([e["wall_s"] for e in fin])) if fin else None,
                         "battle_decisions_mean": float(np.mean([e["steps"] for e in fin])) if fin else None}})
    if a.compare:
        s["compare"] = compare(eps, a.compare)
    print(json.dumps(s))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"summary": s, "episodes": eps, "rounds": rounds}, open(a.out, "w"))
    if a.record_opts:
        by_seed = {e["seed"]: e for e in eps}
        os.makedirs(os.path.dirname(os.path.abspath(a.record_opts)), exist_ok=True)
        json.dump({"policy": a.policy, "policy_dir": policy_dir, "n": a.n, "strategy": a.strategy, "horizon": a.horizon,
                   "config_set": a.config_set, "plan": s["plan"], "platform": s["platform"], "host_devices": ndev,
                   "agents": [r[0] for r in roster if r[2] == 0], "options": list(TASKS), "out": a.out,
                   "note": "per decision and aircraft (agent order): chosen = applied, base = the commander's own "
                           "option on the copied state (changed = chosen != base, alive only), cmd = HHMARL's own",
                   "battles": [{"seed": sd, "episode": by_seed.get(sd), "decisions": dec}
                               for sd, dec in sorted(rec_opts.items())]}, open(a.record_opts, "w"))
        print(f"options of {len(rec_opts)} battles written to {a.record_opts}", flush=True)


if __name__ == "__main__":
    main()
