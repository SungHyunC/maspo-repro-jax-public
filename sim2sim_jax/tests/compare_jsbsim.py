"""Frame-by-frame comparison of the JAX FDM with JSBSim 1.3.0 under HHMARL's reset and control path.

usage: python tests/compare_jsbsim.py [f16|A4] [n_frames] [seed]
"""
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["JSBSIM_DEBUG"] = "0"
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jsbsim  # noqa: E402

from s2s.fdm import Aircraft  # noqa: E402

JROOT = os.path.dirname(jsbsim.__file__)


def make_jsb(model, lon, lat, h_ft, psi, u):
    fdm = jsbsim.FGFDMExec(JROOT)
    fdm.set_debug_level(0)
    fdm.load_model(model)
    fdm.set_dt(0.01)
    for k, v in {"ic/long-gc-deg": 0.0, "ic/lat-geod-deg": 0.0, "ic/h-sl-ft": 20000, "ic/psi-true-deg": 0.0,
                 "ic/u-fps": 800.0, "ic/v-fps": 0.0, "ic/w-fps": 0.0, "ic/p-rad_sec": 0.0, "ic/q-rad_sec": 0.0,
                 "ic/r-rad_sec": 0.0, "ic/roc-fpm": 0.0, "ic/terrain-elevation-ft": 0, "gear/gear-cmd-norm": 0.0}.items():
        fdm[k] = v
    fdm["propulsion/tank/contents-lbs"] = 1500
    for k, v in {"ic/long-gc-deg": lon, "ic/lat-geod-deg": lat, "ic/h-sl-ft": h_ft, "ic/psi-true-deg": psi,
                 "ic/u-fps": u}.items():
        fdm[k] = v
    assert fdm.run_ic()
    prop = fdm.get_propulsion()
    for i in range(prop.get_num_engines()):
        prop.get_engine(i).init_running()
    prop.get_steady_state()
    return fdm


# (JSBSim property, JAX property key)
PROPS = ["position/long-gc-deg", "position/lat-geod-deg", "position/h-sl-ft",
         "velocities/v-north-fps", "velocities/v-east-fps", "velocities/v-down-fps",
         "velocities/u-fps", "velocities/v-fps", "velocities/w-fps",
         "velocities/p-rad_sec", "velocities/q-rad_sec", "velocities/r-rad_sec",
         "attitude/roll-rad", "attitude/pitch-rad", "attitude/heading-true-rad",
         "aero/alpha-rad", "aero/beta-rad", "aero/qbar-psf", "velocities/mach", "velocities/vc-fps",
         "accelerations/n-pilot-x-norm", "accelerations/n-pilot-y-norm", "accelerations/n-pilot-z-norm",
         "propulsion/engine/thrust-lbs", "fcs/elevator-pos-rad", "fcs/aileron-pos-rad", "fcs/rudder-pos-rad",
         "gear/gear-pos-norm", "atmosphere/density-altitude"]


def jsb_vals(fdm, props):
    out = []
    for p in props:
        try:
            out.append(fdm[p])
        except Exception:
            out.append(np.nan)
    return np.array(out)


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "f16"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    rng = np.random.default_rng(seed)
    lon, lat = rng.uniform(-0.13, 0.13, 2)
    h = float(rng.integers(22000, 28000))
    psi = float(rng.integers(0, 350))
    u = float(rng.integers(500, 1000))
    props = [p for p in PROPS if not (model == "A4" and p == "fcs/aileron-pos-rad")]

    fdm = make_jsb(model, lon, lat, h, psi, u)
    ac = Aircraft(model, JROOT)
    t0 = time.time()
    s = ac.initial_state(lon, lat, h, psi, u)
    step = jax.jit(ac.step)
    setc = jax.jit(ac.set_controls)
    print(f"[{model}] init {time.time() - t0:.1f}s  IC lon={lon:.4f} lat={lat:.4f} h={h:.0f}ft psi={psi:.0f} u={u:.0f}")

    def jax_vals(s):
        return np.array([float(s["P"][p]) if p in s["P"] else np.nan for p in props])

    a, b = jsb_vals(fdm, props), jax_vals(s)
    print("after reset (JSBSim | JAX | diff):")
    for p, x, y in zip(props, a, b):
        print(f"  {p:36s} {x: .9g} | {y: .9g} | {y - x: .3g}")
    extra = [("propulsion/engine/n2", float(s["eng"]["n2"])), ("inertia/cg-x-in", float(s["cg_prev"][0])),
             ("position/ecef-x-ft", float(s["r_i"][0])), ("position/ecef-z-ft", float(s["r_i"][2]))]
    for p, y in extra:
        print(f"  {p:36s} {fdm[p]: .12g} | {y: .12g} | {y - fdm[p]: .3g}")

    worst = np.zeros(len(props))
    t0 = time.time()
    for k in range(n):
        if k % 10 == 0:
            act = rng.integers([0, 0, 0, 0], [17, 11, 9, 9])
            ail = -0.8 + act[0] * 0.1
            ele = -0.8 + act[1] * 0.16
            rud = -0.5 + act[2] * 0.125
            thr = 0.3 + act[3] * 0.075
            for p, v in (("fcs/aileron-cmd-norm", ail), ("fcs/elevator-cmd-norm", ele),
                         ("fcs/rudder-cmd-norm", rud), ("fcs/throttle-cmd-norm", thr)):
                fdm[p] = v
            s = setc(s, ail, ele, rud, thr)
        fdm.run()
        fdm["propulsion/tank/contents-lbs"] = 1500
        s = step(s)
        a, b = jsb_vals(fdm, props), jax_vals(s)
        d = np.abs(b - a)
        worst = np.maximum(worst, np.nan_to_num(d))
        if k in (0, 1, 2, 9, 99, n - 1):
            print(f"frame {k + 1}:")
            for p, x, y in zip(props, a, b):
                print(f"  {p:36s} {x: .9g} | {y: .9g} | {y - x: .3g}")
    print(f"{n} frames in {time.time() - t0:.1f}s. worst abs diff over the run:")
    for p, w in zip(props, worst):
        print(f"  {p:36s} {w:.3g}")


if __name__ == "__main__":
    main()
