"""Load maspo-replay/1 battle files (R/replays/README.md) and sample them at arbitrary times.

Pure numpy (works in Blender's Python and in a normal interpreter).
Positions: x east, y north, z altitude MSL (m) = Blender world frame (1 BU = 1 m).
Attitude: model with +X right wing, +Y nose, +Z canopy -> world = Rz(-psi) Rx(theta) Ry(phi).
"""
import json
import math

import numpy as np


def _quat_from_euler_zxy(psi, theta, phi):
    """Quaternion (w, x, y, z) of Rz(-psi) * Rx(theta) * Ry(phi); angles in radians (arrays ok)."""
    hz, hx, hy = -psi / 2.0, theta / 2.0, phi / 2.0
    qz = np.stack([np.cos(hz), np.zeros_like(hz), np.zeros_like(hz), np.sin(hz)], -1)
    qx = np.stack([np.cos(hx), np.sin(hx), np.zeros_like(hx), np.zeros_like(hx)], -1)
    qy = np.stack([np.cos(hy), np.zeros_like(hy), np.sin(hy), np.zeros_like(hy)], -1)
    return _qmul(_qmul(qz, qx), qy)


def _qmul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def _slerp(q0, q1, u):
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + u * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(max(-1.0, min(1.0, d)))
    s = math.sin(th)
    return (math.sin((1 - u) * th) * q0 + math.sin(u * th) * q1) / s


class Track:
    def __init__(self, info, tr, dt):
        self.id = info["id"]
        self.team = info.get("team", "blue")
        self.airframe = info.get("airframe", "F16").lower().replace("-", "")
        self.color = info.get("color")
        self.dt = dt
        g = lambda k, default=0.0: np.asarray(tr.get(k, [default] * len(tr["x"])), dtype=float)
        self.pos = np.stack([g("x"), g("y"), g("z")], -1)
        self.vel = np.stack([g("vx"), g("vy"), g("vz")], -1)
        self.roll, self.pitch, self.heading = g("roll"), g("pitch"), g("heading")
        self.alive = g("alive", 1).astype(int)
        self.fire = g("fire", 0).astype(int)
        self.opt = g("opt", -1).astype(int)
        self.shield = g("shield", 0).astype(int)
        self.tas = g("tas")
        self.g = g("g", 1.0)
        self.ammo = g("ammo", 0)
        self.n = len(self.pos)
        self.quat = _quat_from_euler_zxy(np.radians(self.heading), np.radians(self.pitch), np.radians(self.roll))
        for i in range(1, self.n):  # hemisphere continuity
            if np.dot(self.quat[i - 1], self.quat[i]) < 0:
                self.quat[i] = -self.quat[i]
        alive_idx = np.nonzero(self.alive)[0]
        self.last_alive = int(alive_idx[-1]) if len(alive_idx) else -1
        self.t_death = (self.last_alive + 1) * dt if self.last_alive < self.n - 1 else None

    def _idx(self, t):
        f = t / self.dt
        i = int(math.floor(f))
        i = max(0, min(self.n - 2, i))
        u = min(1.0, max(0.0, f - i))
        return i, u

    def position(self, t):
        """Cubic Hermite with the recorded velocities (C1-smooth, exact at samples); frozen after death."""
        if self.t_death is not None and t >= self.t_death:
            return self.pos[min(self.last_alive + 1, self.n - 1)].copy()
        t_last = (self.n - 1) * self.dt
        if t > t_last:  # past the end of the recording: coast on the last velocity (clip epilogues only)
            return self.pos[-1] + self.vel[-1] * (t - t_last)
        i, u = self._idx(t)
        p0, p1, v0, v1 = self.pos[i], self.pos[i + 1], self.vel[i] * self.dt, self.vel[i + 1] * self.dt
        u2, u3 = u * u, u * u * u
        return ((2 * u3 - 3 * u2 + 1) * p0 + (u3 - 2 * u2 + u) * v0 + (-2 * u3 + 3 * u2) * p1 + (u3 - u2) * v1)

    def velocity(self, t):
        i, u = self._idx(t)
        return self.vel[i] * (1 - u) + self.vel[i + 1] * u

    def quaternion(self, t):
        if self.t_death is not None and t >= self.t_death:
            return self.quat[min(self.last_alive + 1, self.n - 1)].copy()
        i, u = self._idx(t)
        return _slerp(self.quat[i], self.quat[i + 1], u)

    def is_alive(self, t):
        return self.t_death is None or t < self.t_death

    def value(self, arr, t):
        i = int(math.floor(t / self.dt + 1e-6))
        i = max(0, min(self.n - 1, i))
        return arr[i]

    def nose(self, t):
        q = self.quaternion(t)
        return rotate(q, np.array([0.0, 1.0, 0.0]))


def rotate(q, v):
    w, x, y, z = q
    u = np.array([x, y, z])
    return 2.0 * np.dot(u, v) * u + (w * w - np.dot(u, u)) * v + 2.0 * w * np.cross(u, v)


class Battle:
    def __init__(self, path):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        self.raw = d
        self.path = path
        self.schema = d.get("schema", "?")
        self.scenario = d.get("scenario", "battle")
        self.title = d.get("title", "")
        self.synthetic = bool(d.get("synthetic", False))
        self.dt = float(d["frames"]["dt_s"])
        self.n = int(d["frames"]["n"])
        self.t_end = (self.n - 1) * self.dt
        lim = d.get("coords", {}).get("limits", {})
        self.floor = lim.get("floor_m", 2500.0)
        self.ceiling = lim.get("ceiling_m", 10000.0)
        self.map_radius = lim.get("map_radius_m", 40000.0)
        self.tracks = [Track(a, d["tracks"][a["id"]], self.dt) for a in d["aircraft"]]
        self.by_id = {t.id: t for t in self.tracks}
        self.events = d.get("events", [])
        self.result = d.get("result", {})

    def alive_tracks(self, t):
        return [tr for tr in self.tracks if tr.is_alive(t)]

    def losses(self):
        """[(t, aircraft_id, kind, extra)] for kills and crashes."""
        out = []
        for e in self.events:
            if e["type"] == "kill":
                out.append((e["t"], e["victim"], "kill", e.get("shooter")))
            elif e["type"] == "crash":
                out.append((e["t"], e["aircraft"], "crash", e.get("cause")))
        return out

    def centroid(self, t, ids=None):
        trs = [tr for tr in self.tracks if (ids is None or tr.id in ids) and tr.is_alive(t)]
        if not trs:
            trs = self.tracks
        P = np.array([tr.position(t) for tr in trs])
        return P.mean(0), P
