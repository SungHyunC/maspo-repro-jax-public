"""Find where the JAX FDM and JSBSim first drift apart under random controls.

Prints the first frame at which the state difference crosses 1e-9 / 1e-6 / 1e-3 (relative), the flight
condition there, and every shared property that already differs. Also runs JSBSim against itself with
a 1e-12 fps perturbation of the initial speed to show how fast round-off grows in the same manoeuvre.
usage: python tests/diverge_diag.py [f16|A4] [seed] [n_frames]
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
os.environ["JSBSIM_DEBUG"] = "0"
import jax  # noqa: E402

from compare_jsbsim import make_jsb, JROOT  # noqa: E402
from s2s.fdm import Aircraft  # noqa: E402

KEYS = ["velocities/u-fps", "velocities/v-fps", "velocities/w-fps", "velocities/p-rad_sec",
        "velocities/q-rad_sec", "velocities/r-rad_sec", "attitude/roll-rad", "attitude/pitch-rad",
        "position/h-sl-ft"]
SCALE = np.array([100.0, 100.0, 100.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1000.0])


def controls(rng, n):
    acts = []
    for k in range(n):
        if k % 10 == 0:
            a = rng.integers([0, 0, 0, 0], [17, 11, 9, 9])
            cur = (-0.8 + a[0] * 0.1, -0.8 + a[1] * 0.16, -0.5 + a[2] * 0.125, 0.3 + a[3] * 0.075)
        acts.append(cur)
    return acts


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "f16"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 11
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 10000
    rng = np.random.default_rng(seed)
    lon, lat = rng.uniform(-0.13, 0.13, 2)
    h = float(rng.integers(22000, 28000))
    psi = float(rng.integers(0, 350))
    u = float(rng.integers(500, 1000))
    acts = controls(rng, n)

    fa = make_jsb(model, lon, lat, h, psi, u)
    fb = make_jsb(model, lon, lat, h, psi, u + 1e-12 * u)
    ac = Aircraft(model, JROOT)
    s = ac.initial_state(lon, lat, h, psi, u)
    step = jax.jit(ac.step)
    setc = jax.jit(ac.set_controls)
    shared = [k for k in s["P"] if not k.startswith("_")]
    marks = {1e-9: None, 1e-6: None, 1e-3: None}
    marks_self = {1e-9: None, 1e-6: None, 1e-3: None}
    out_of_band = None
    inband_max = 0.0
    stop_at_band = len(sys.argv) > 4 and sys.argv[4] == "band"
    for k in range(n):
        ail, ele, rud, thr = acts[k]
        if k % 10 == 0:
            for f in (fa, fb):
                f["fcs/aileron-cmd-norm"], f["fcs/elevator-cmd-norm"] = ail, ele
                f["fcs/rudder-cmd-norm"], f["fcs/throttle-cmd-norm"] = rud, thr
            s = setc(s, ail, ele, rud, thr)
        for f in (fa, fb):
            f.run()
            f["propulsion/tank/contents-lbs"] = 1500
        s = step(s)
        a = np.array([fa[p] for p in KEYS])
        b = np.array([float(s["P"][p]) for p in KEYS])
        c = np.array([fb[p] for p in KEYS])
        d = np.max(np.abs(a - b) / SCALE)
        dself = np.max(np.abs(a - c) / SCALE)
        hm = fa["position/h-sl-ft"] * 0.3048
        if out_of_band is None and (hm < 2500 or hm > 10000):
            out_of_band = k + 1
            print(f"in-band max diff (scaled) up to frame {k + 1}: {inband_max:.3g}")
            if stop_at_band:
                break
        if out_of_band is None:
            inband_max = max(inband_max, d)
        for th in marks:
            if marks[th] is None and d > th:
                marks[th] = k + 1
                ctx = {p: fa[p] for p in ("position/h-sl-ft", "aero/alpha-deg", "velocities/mach",
                                          "velocities/vc-kts", "gear/gear-pos-norm", "fcs/elevator-pos-rad",
                                          "attitude/roll-rad", "propulsion/engine/thrust-lbs")}
                print(f"JAX vs JSBSim diff > {th:g} at frame {k + 1} ({(k + 1) * 0.01:.2f} s): "
                      + ", ".join(f"{p.split('/')[-1]}={v:.4g}" for p, v in ctx.items()))
                if th == 1e-9:
                    diffs = []
                    for p in shared:
                        try:
                            x = fa[p]
                        except Exception:
                            continue
                        y = float(s["P"][p])
                        if abs(x - y) > 1e-9 * max(1.0, abs(x)):
                            diffs.append((p, x, y))
                    for p, x, y in diffs[:25]:
                        print(f"    {p:40s} jsb={x: .10g} jax={y: .10g}")
        for th in marks_self:
            if marks_self[th] is None and dself > th:
                marks_self[th] = k + 1
    if out_of_band is None:
        print(f"in-band max diff (scaled) over all {n} frames: {inband_max:.3g}")
    print(f"left the 2.5-10 km band at frame {out_of_band}")
    print("JSBSim vs JSBSim(u+1e-12 rel) first crossings:", marks_self)
    print("JAX vs JSBSim first crossings:              ", marks)


if __name__ == "__main__":
    main()
