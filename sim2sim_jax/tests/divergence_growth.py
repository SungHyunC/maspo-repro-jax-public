"""Is the long-run JAX-vs-JSBSim divergence a modelling error or chaos? (sim-to-sim evidence, 2026-10-20)

For each initial condition, three runs with the same random control sequence (HHMARL control ranges, a new command
every 10 frames, 100 Hz) are flown for `seconds`:
  JSB   JSBSim 1.3.0 under HHMARL's reset (the reference),
  JAX   the JAX FDM (s2s.fdm) from the same initial condition,
  JSB'  JSBSim again, with the initial forward speed changed by 1e-9 ft/s (a round-off-sized perturbation).
The 3-D position separation |JAX - JSB| and |JSB' - JSB| (ft) is recorded every frame. If the JAX model were wrong, its
separation would grow from the first frames on; if both grow alike from round-off level, the divergence is the flight
dynamics amplifying 1e-12-sized differences (chaos), which no re-implementation - not even JSBSim itself - avoids.
Writes results_evidence/divergence_<model>.npz and prints the times at which each separation passes 1, 100, 1000 ft.
usage: python tests/divergence_growth.py [f16|A4] [n_initial_conditions] [seconds]
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
os.environ["JSBSIM_DEBUG"] = "0"
import jax  # noqa: E402

from compare_jsbsim import JROOT, make_jsb  # noqa: E402
from s2s.fdm import Aircraft  # noqa: E402

R_FT = 20_925_646.3     # mean Earth radius in ft (separation of nearby points)


def pos_jsb(fdm):
    return np.array([fdm["position/lat-geod-deg"], fdm["position/long-gc-deg"], fdm["position/h-sl-ft"]])


def pos_jax(s):
    P = s["P"]
    return np.array([float(P["position/lat-geod-deg"]), float(P["position/long-gc-deg"]), float(P["position/h-sl-ft"])])


def sep_ft(a, b):
    dlat = np.radians(a[0] - b[0]) * R_FT
    dlon = np.radians(a[1] - b[1]) * R_FT * np.cos(np.radians(a[0]))
    return float(np.sqrt(dlat ** 2 + dlon ** 2 + (a[2] - b[2]) ** 2))


def first_cross(x, thr, dt):
    i = np.argmax(x > thr)
    return float(i * dt) if x[i] > thr else float("nan")


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "f16"
    nic = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    secs = float(sys.argv[3]) if len(sys.argv) > 3 else 60.0
    n = int(round(secs * 100))
    ac = Aircraft(model, JROOT)
    step = jax.jit(ac.step)
    setc = jax.jit(ac.set_controls)
    out = {"jax": [], "jsb2": [], "alt": []}
    print(f"[{model}] {nic} initial conditions x {secs:.0f} s; times (s) at which the separation passes 1 / 100 / 1000 ft")
    for ic in range(nic):
        rng = np.random.default_rng(100 + ic)
        lon, lat = rng.uniform(-0.13, 0.13, 2)
        h = float(rng.integers(22000, 28000))
        psi = float(rng.integers(0, 350))
        u = float(rng.integers(500, 1000))
        f1 = make_jsb(model, lon, lat, h, psi, u)
        f2 = make_jsb(model, lon, lat, h, psi, u + 1e-9)
        s = ac.initial_state(lon, lat, h, psi, u)
        dj, d2, alt = np.zeros(n), np.zeros(n), np.zeros(n)
        for k in range(n):
            if k % 10 == 0:
                act = rng.integers([0, 0, 0, 0], [17, 11, 9, 9])
                ail, ele = -0.8 + act[0] * 0.1, -0.8 + act[1] * 0.16
                rud, thr = -0.5 + act[2] * 0.125, 0.3 + act[3] * 0.075
                for f in (f1, f2):
                    for p, v in (("fcs/aileron-cmd-norm", ail), ("fcs/elevator-cmd-norm", ele),
                                 ("fcs/rudder-cmd-norm", rud), ("fcs/throttle-cmd-norm", thr)):
                        f[p] = v
                s = setc(s, ail, ele, rud, thr)
            for f in (f1, f2):
                f.run()
                f["propulsion/tank/contents-lbs"] = 1500
            s = step(s)
            a = pos_jsb(f1)
            dj[k], d2[k], alt[k] = sep_ft(pos_jax(s), a), sep_ft(pos_jsb(f2), a), a[2]
        out["jax"].append(dj)
        out["jsb2"].append(d2)
        out["alt"].append(alt)
        cj = [first_cross(dj, t, 0.01) for t in (1, 100, 1000)]
        c2 = [first_cross(d2, t, 0.01) for t in (1, 100, 1000)]
        print(f"  IC {ic}: altitude {alt.min():7.0f}-{alt.max():7.0f} ft | JAX vs JSBSim  {cj[0]:5.1f} {cj[1]:5.1f} {cj[2]:5.1f}"
              f" | JSBSim(+1e-9 ft/s) vs JSBSim  {c2[0]:5.1f} {c2[1]:5.1f} {c2[2]:5.1f}"
              f" | separation at 1 s: {dj[99]:.1e} / {d2[99]:.1e} ft, at 10 s: {dj[999]:.1e} / {d2[999]:.1e} ft")
    os.makedirs(os.path.join(ROOT, "results_evidence"), exist_ok=True)
    np.savez(os.path.join(ROOT, "results_evidence", f"divergence_{model}.npz"),
             jax=np.array(out["jax"]), jsb2=np.array(out["jsb2"]), alt=np.array(out["alt"]), dt=0.01)


if __name__ == "__main__":
    main()
