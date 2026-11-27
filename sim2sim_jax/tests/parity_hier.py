"""Lock-step parity of the JAX commander env with HHMARL's AircraftEnvHierSpec (hier_spec, config set paper3).

Skills: stand-in policies (v3 L1 checkpoints aliased as L4); with PARITY_SET=paper4 the v4 (continuous-action)
L4 skills of HHMARL's runs_spec4_smoke. Opponent skill draws are pinned (same in both),
hit probability 1 (deterministic). Commander actions random. Compares commander obs, rewards, deaths, endings.
usage: [PARITY_SET=paper4] python tests/parity_hier.py [episodes] [seed]
"""
import os, sys, tempfile
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HH = os.path.join(os.path.dirname(ROOT), "HHMARL_AirCombat")
EP = int(sys.argv[1]) if len(sys.argv) > 1 else 2
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
SET = os.environ.get("PARITY_SET", "paper3")
RUNS = tempfile.mkdtemp(prefix="s2s_hruns_")
for m in ("f16", "A4"):
    for t in ("cannon", "track", "escape"):
        src = f"runs_spec4_smoke/{t}_L4_{m}" if SET == "paper4" else f"runs_spec3/{t}_L1_{m}"
        os.symlink(os.path.join(HH, src), os.path.join(RUNS, f"{t}_L4_{m}"))
os.environ.update(HHMARL_CONFIG_SET=SET, HHMARL_RUNS_DIR=RUNS, JSBSIM_DEBUG="0")
sys.path.insert(0, ROOT); sys.path.insert(1, HH)
_np_cross = np.cross
def _cross(a, b, *x, **k):
    a_, b_ = np.asarray(a), np.asarray(b)
    if a_.shape == (2,) and b_.shape == (2,):
        return a_[0] * b_[1] - a_[1] * b_[0]
    return _np_cross(a, b, *x, **k)
np.cross = _cross
import jax, jax.numpy as jnp, jsbsim, torch, random as _random
import env.sim as hsim
_orig = hsim.CannonSim.__init__
def _patched(self, *a, **k):
    _orig(self, *a, **k); self._Rhit_prob = 1.0
hsim.CannonSim.__init__ = _patched
import env.models as hmodels
PICK = {}
_orig_choices = _random.choices
def _choices(population, weights=None, k=1, **kw):
    if population == [0, 1, 2] and weights == [0.4, 0.4, 0.2]:
        return [PICK["next"]()]
    return _orig_choices(population, weights=weights, k=k, **kw)
hmodels.random.choices = _choices
AUG = os.environ.get("PARITY_AUG") == "1"                # 11-09 B2: the situation token in both envs
TGT = os.environ.get("PARITY_TGT") == "1"                # 11-09 B4: target selection (6 commander actions) in both
GEO = os.environ.get("PARITY_GEO") == "1"                # 11-09 B3: flight-level geofence (fence at 8 km to trigger)
SHD = os.environ.get("PARITY_SHIELD") == "1"             # with the shield on top
if AUG or TGT or GEO or SHD:
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    from eval_hier_jsbsim import _install_situation, _install_target_select, _install_geofence, _install_shield, FENCE_LAW
    if GEO and os.environ.get("PARITY_GEO_NOPATCH") != "1":    # NOPATCH: negative control (JAX fenced, HHMARL not)
        _install_geofence(20.0, 8000.0, 5000.0)
    if SHD:
        _install_shield(6.0, 300.0)
    if AUG:
        _install_situation()
    if TGT and os.environ.get("PARITY_TGT_NOPATCH") != "1":     # NOPATCH: negative control (HHMARL keeps nearest)
        _install_target_select()
        if os.environ.get("PARITY_TGT_NOPATCH") == "2":           # decode the option only, skills keep the nearest enemy
            import env.missions as _em
            _em.HierTask.get_closest_opp = _em.BaseMission.get_closest_opp
from env.env_spec import make_marl_env
from s2s.hier_env import HierEnv
from s2s import policy as Pp

henv = make_marl_env(task="hier_spec", hierarchy_level=2, training_level=1, rendering=False)
inner = henv.env
skills = {m: {t: Pp.from_state_dicts({k: v.numpy() for k, v in torch.load(os.path.join(RUNS, f"{t}_L4_{m}", "checkpoint.pt"),
          map_location="cpu", weights_only=False)["actors_state_dict"].items()})[0] for t in ("cannon", "track", "escape")}
          for m in ("f16", "A4")}
jkw = {}
if GEO:
    import s2s.hier_env as _he
    assert _he.FENCE_LAW == FENCE_LAW
    jkw.update(geofence_teams=(0,), geofence_on_km=8.0, geofence_off_km=5.0)
if SHD:
    jkw.update(shield_teams=(0,))
jenv = HierEnv(os.path.dirname(jsbsim.__file__), skills, hit_prob=1.0, obs_aug=AUG, target_select=TGT, **jkw)
assert jenv.continuous == (SET == "paper4")
reset_from = jax.jit(jenv.reset_from)
step = jax.jit(jenv.step)
rng = np.random.default_rng(SEED)
order = [a for a in inner.agents]          # roster order B1 B2 B3 R4 R5 R6
worst, mism, n = 0.0, 0, 0
for ep in range(EP):
    obs_h, _ = henv.reset(seed=SEED * 100 + ep)
    ics = [inner.agents[a].init_state for a in order]
    arr = lambda k: jnp.asarray([float(ic[k]) for ic in ics], jnp.float64)
    s, obs_j, st_j = reset_from(arr("ic_long_gc_deg"), arr("ic_lat_geod_deg"), arr("ic_h_sl_ft"), arr("ic_psi_true_deg"), arr("ic_u_fps"))
    d0 = max(np.max(np.abs(np.asarray(obs_j[i]) - obs_h[k])) for i, k in enumerate(henv.agent_keys))
    print(f"episode {ep}: reset obs diff {d0:.2e}" + (f" (obs dim {len(next(iter(obs_h.values())))}, token {np.round(next(iter(obs_h.values()))[42:], 3)})" if AUG else ""))
    for t in range(100):
        acts = rng.integers(0, 6 if TGT else 3, 3)
        opp = rng.integers(0, 3, 6)
        alive = [inner.agents[a].alive for a in order]
        seq = [int(opp[i]) for i in range(6) if alive[i] and order[i].startswith("R")]
        it = iter(seq)
        PICK["next"] = lambda: next(it)
        obs_h, rew_h, term_h, trunc_h, info_h = henv.step({k: int(acts[i]) for i, k in enumerate(henv.agent_keys)})
        s, obs_j, st_j, rew_j, ad_j, term_j, trunc_j, info_j = step(s, jnp.asarray(acts), jax.random.PRNGKey(t), jnp.asarray(opp, jnp.int32))
        n += 1
        do = max(np.max(np.abs(np.asarray(obs_j[i]) - obs_h[k])) for i, k in enumerate(henv.agent_keys))
        dr = max(abs(float(rew_j[i]) - float(rew_h[k])) for i, k in enumerate(henv.agent_keys))
        st_h = [int(inner.agents[a].get_status()) for a in order]
        st_jx = [int(x) for x in np.asarray(s["status"])]
        worst = max(worst, do)
        bad = do > 1e-4 or dr > 1e-4 or st_h != st_jx or bool(term_h["all"]) != bool(term_j) or bool(trunc_h["all"]) != bool(trunc_j)
        if bad:
            mism += 1
            if mism <= 6:
                print(f"  step {t+1}: obs diff {do:.3e} rew diff {dr:.3e} status hh {st_h} jax {st_jx} term {bool(term_h['all'])}/{bool(term_j)} trunc {bool(trunc_h['all'])}/{bool(trunc_j)}"
                      f" rew hh {[round(rew_h[k],4) for k in henv.agent_keys]} jax {[round(float(x),4) for x in rew_j]}")
        if term_h["all"] or trunc_h["all"]:
            print(f"  ended at commander step {t+1}: status {st_h} (jax {st_jx}) term {bool(term_h['all'])} trunc {bool(trunc_h['all'])}")
            break
print(f"{SET}: {n} commander steps, worst obs diff {worst:.3e}, mismatched steps {mism}"
      + (f", geofence steps in the last episode (JAX) {np.asarray(s['fe_steps']).tolist()}" if GEO else ""))
