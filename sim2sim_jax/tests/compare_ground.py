"""Ground impact: the JAX FDM (s2s.ground contact points) vs JSBSim 1.3.0, frame by frame, under HHMARL's reset
(gear commanded up). The aircraft starts low and is pushed into the ground with a constant elevator command, then
both simulators run on for a few seconds after the first contact.
usage: python tests/compare_ground.py [f16|A4] [h_ft] [elevator] [u_fps] [seconds] [seed] [aileron] [gear_down 0/1]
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

model = sys.argv[1] if len(sys.argv) > 1 else "f16"
h = float(sys.argv[2]) if len(sys.argv) > 2 else 3000.0
ele = float(sys.argv[3]) if len(sys.argv) > 3 else 0.8
u = float(sys.argv[4]) if len(sys.argv) > 4 else 800.0
secs = float(sys.argv[5]) if len(sys.argv) > 5 else 8.0
seed = int(sys.argv[6]) if len(sys.argv) > 6 else 0
ail = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
gear_down = len(sys.argv) > 8 and sys.argv[8] == "1"
rng = np.random.default_rng(seed)
lon, lat = rng.uniform(-0.1, 0.1, 2)
psi = float(rng.integers(0, 350))

fdm = make_jsb(model, lon, lat, h, psi, u)
ac = Aircraft(model, JROOT)
s = ac.initial_state(lon, lat, h, psi, u)
step, setc = jax.jit(ac.step), jax.jit(ac.set_controls)
wow_props = ac.gr.wow_props
for p, v in (("fcs/aileron-cmd-norm", ail), ("fcs/elevator-cmd-norm", ele), ("fcs/rudder-cmd-norm", 0.0),
             ("fcs/throttle-cmd-norm", 0.6)):
    fdm[p] = v
s = setc(s, ail, ele, 0.0, 0.6)
if gear_down:          # lower the gear in both (HHMARL raises it): the BOGEY contacts then act too
    fdm["gear/gear-cmd-norm"] = 1.0
    P = dict(s["P"])
    P["gear/gear-cmd-norm"] = jax.numpy.asarray(1.0, dtype=jax.numpy.float64)
    s = dict(s)
    s["P"] = P


def state_jsb():
    return (fdm["position/h-sl-ft"], fdm["velocities/vt-fps"], np.degrees(fdm["attitude/pitch-rad"]),
            np.degrees(fdm["attitude/roll-rad"]), fdm["velocities/q-rad_sec"], fdm["gear/gear-pos-norm"],
            "".join("1" if fdm[p] else "0" for p in wow_props))


def state_jax(s):
    P = s["P"]
    return (float(P["position/h-sl-ft"]), float(P["velocities/vt-fps"]), np.degrees(float(P["attitude/pitch-rad"])),
            np.degrees(float(P["attitude/roll-rad"])), float(P["velocities/q-rad_sec"]), float(P["gear/gear-pos-norm"]),
            "".join("1" if float(P[p]) else "0" for p in wow_props))


print(f"[{model}] IC h={h:.0f} ft u={u:.0f} fps psi={psi:.0f}, elevator {ele} aileron {ail} gear down {gear_down}")
first = {"jsb": None, "jax": None}
rows = []
n = int(secs * 100)
for k in range(n):
    fdm.run()
    fdm["propulsion/tank/contents-lbs"] = 1500
    s = step(s)
    a, b = state_jsb(), state_jax(s)
    for key, st in (("jsb", a), ("jax", b)):
        if first[key] is None and "1" in st[6]:
            first[key] = k + 1
    rows.append((k + 1, a, b))
    if not np.isfinite(b[0]) or not np.isfinite(a[0]):
        print(f"non-finite state at frame {k + 1}")
        break
imp = min(f for f in first.values() if f is not None) if any(first.values()) else None
print(f"first contact frame: JSBSim {first['jsb']}, JAX {first['jax']}")
print(" frame | JSBSim: h ft, vt fps, pitch, roll, q, gear, WOW | JAX: same | diff h, vt, pitch")
for k, a, b in rows:
    near = imp is not None and (imp - 3 <= k <= imp + 10 or (k > imp and (k - imp) % 25 == 0))
    if near or k in (1, n) or (imp is None and k % 100 == 0):
        print(f" {k:5d} | {a[0]:9.1f} {a[1]:7.1f} {a[2]:6.1f} {a[3]:7.1f} {a[4]:7.3f} {a[5]:4.2f} {a[6]} | "
              f"{b[0]:9.1f} {b[1]:7.1f} {b[2]:6.1f} {b[3]:7.1f} {b[4]:7.3f} {b[5]:4.2f} {b[6]} | "
              f"{b[0] - a[0]:8.2f} {b[1] - a[1]:7.2f} {b[2] - a[2]:6.2f}")
if imp is not None:
    post = [(a, b) for k, a, b in rows if k >= imp]
    same_wow = sum(a[6] == b[6] for a, b in post)
    dmax = [max(abs(b[i] - a[i]) for a, b in post) for i in range(5)]
    first_div = next((k for k, a, b in rows if k >= imp and (abs(b[0] - a[0]) > 0.1 or abs(b[2] - a[2]) > 0.1)), None)
    print(f"after contact ({len(post)} frames): same WOW pattern in {same_wow}; max |diff| h {dmax[0]:.3g} ft, "
          f"vt {dmax[1]:.3g} fps, pitch {dmax[2]:.3g} deg, roll {dmax[3]:.3g} deg, q {dmax[4]:.3g} rad/s; "
          f"first frame with h or pitch off by > 0.1: {first_div}")
    for name, idx in (("speed (fps)", 1), ("altitude (ft)", 0)):
        ja, jb = np.array([a[idx] for a, _ in post]), np.array([b[idx] for _, b in post])
        print(f"after contact, {name}: JSBSim min {ja.min():.1f} max {ja.max():.1f} end {ja[-1]:.1f} | "
              f"JAX min {jb.min():.1f} max {jb.max():.1f} end {jb[-1]:.1f}")
