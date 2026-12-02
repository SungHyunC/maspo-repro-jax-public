"""3D battle replays for the dashboard.

Loads the battles exported by the replay agent (``renewal/replays/data/*.json``, schema ``maspo-replay/1``, documented
in ``renewal/replays/README.md``) and normalises them into one structure the 3D page can draw. The loader is
schema-flexible so other exports can be dropped in:

* layouts: ``tracks {id: {field: [per-frame]}}`` (maspo-replay/1), ``tracks``/``aircraft`` lists of per-aircraft
  columnar arrays, or a per-frame list ``frames: [{t, aircraft: [{id, x, ...}] | {id: {...}}}]``;
* positions: local metres or km (x east, y north, z altitude) -- detected from the ``fields`` units or by magnitude --
  or lat/lon/alt (converted to local km around the mean position);
* attitude: roll/pitch/heading (or phi/theta/psi/yaw) in degrees or radians (units field, else magnitude);
* team ``blue``/``red``, 0/1 or the id prefix; options 0/1/2 or ``attack``/``engage``/``defend`` (also Korean);
* events: kill / shot-down, crash with cause (floor, ceiling, map edge / boundary, overload, ...), cannon bursts;
  per-frame cannon flags (``fire``/``firing``/``cannon``). Missing ``alive`` is inferred from the events.

Normalised battle (:class:`Battle`): ``t[T]`` s (uniform), ``pos[N,T,3]`` km, ``att[N,T,3]`` rad (roll, pitch,
heading; heading 0 = north, clockwise), ``alive[N,T]``, ``firing[N,T]``, ``option[N,T]`` int8 (-1 none, 0 attack,
1 engage, 2 defend), ``team[N]`` (0 blue, 1 red), ``type[N]``, ``ids[N]``, ``events`` (list of dicts) and ``meta``.

If recordings are unavailable, the viewer displays a labelled orbit animation.
"""
from __future__ import annotations

import glob
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RENEWAL = os.path.dirname(os.path.dirname(HERE))
REPLAY_DIR = os.environ.get("MASPO_REPLAY_DIR") or os.path.join(RENEWAL, "replays", "data")

ATTACK, ENGAGE, DEFEND = 0, 1, 2
OPT_KO = {-1: "", 0: "공격", 1: "교전", 2: "방어"}
OPT_EN = {-1: "", 0: "attack", 1: "engage", 2: "defend"}
CAUSE_KO = {"floor": "고도 하한", "ceiling": "고도 상한", "map_edge": "경계 이탈", "boundary": "경계 이탈",
            "overload": "과부하", "extreme_state": "수치 발산", "diverged": "수치 발산", "unknown": "원인 미상"}
OUTCOME_KO = {"win": "청군 승리", "loss": "청군 패배", "draw": "무승부 (시간 종료)", "mutual": "동시 전멸"}

# short Korean labels for the scenarios of renewal/replays/export_replay.py (unknown files fall back to the file name)
SCENARIO_KO = {
    "a_maspo_best": "MA-SPO 최강",
    "b_maspo_weak": "MA-SPO 최약",
    "b2_maspo_weak_selfcrash": "최약 · 자기 추락",
    "c_mappo_median": "MA-PPO 중앙값",
    "c2_mappo_median_loss": "MA-PPO 패배",
    "d_fcspo_flat": "FC-SPO 평면",
    "e_d1b_gaming": "D1b 게이밍",
    "f_maspo_weak_shield": "최약 + 실드",
    "g_maspo_best_10v10": "10대10",
    "h_duel_L4_vs_L3": "1대1 결투",
}
FAMILY_KO = {"MA-SPO": "MA-SPO 지휘관", "MA-PPO": "MA-PPO 지휘관", "FC-SPO": "FC-SPO 평면 정책 (지휘관 없음)",
             "D1b": "D1b 지휘관 (상대 혼합 무작위화)", "MA-SPO+shield": "MA-SPO 지휘관 + 테스트 시 안전 실드",
             "skill duel": "공격 기술 1대1 결투"}


# ----------------------------------------------------------------------------------------------------------- battle
class Battle:
    """Normalised replay. All arrays are numpy; positions in km, angles in radians."""

    def __init__(self):
        self.key = "battle"
        self.label = "전투"
        self.title = ""
        self.synthetic = False
        self.path = None
        self.mtime = None
        self.t = np.zeros(1)
        self.dt = 0.1
        self.ids: list[str] = []
        self.team = np.zeros(0, int)
        self.type: list[str] = []
        self.pos = np.zeros((0, 1, 3))
        self.att = np.zeros((0, 1, 3))
        self.alive = np.zeros((0, 1), bool)
        self.firing = np.zeros((0, 1), bool)
        self.option = np.zeros((0, 1), np.int8)
        self.tas = None          # [N,T] m/s
        self.mach = None
        self.g = None
        self.ammo = None
        self.shield = None
        self.events: list[dict] = []
        self.decision_t = np.zeros(0)        # commander decision times (hier battles)
        self.meta: dict = {}
        self.limits = {"floor_km": 2.5, "ceiling_km": 10.0, "map_radius_km": 40.0}

    # ------------------------------------------------------------------ derived
    def finish(self):
        n, T = self.alive.shape
        self.N, self.T = n, T
        self.t_end = float(self.t[-1])
        self.death_i = np.full(n, T, int)
        for k in range(n):
            if self.alive[k].any():
                first = int(np.argmax(self.alive[k]))
                dead = np.nonzero(~self.alive[k, first:])[0]
                if dead.size:
                    self.death_i[k] = first + int(dead[0])
        self.death_t = np.array([self.t[i] if i < T else np.inf for i in self.death_i])
        self.fate = [None] * n
        for e in self.events:
            if e["type"] == "kill" and e.get("victim") is not None:
                self.fate[e["victim"]] = e
            elif e["type"] == "crash" and e.get("ac") is not None:
                self.fate[e["ac"]] = e
        for k in range(n):        # an aircraft that disappears without an event
            if self.death_i[k] < T and self.fate[k] is None:
                e = {"type": "crash", "t": float(self.death_t[k]), "i": int(self.death_i[k]), "ac": k,
                     "cause": "unknown", "alt_km": float(self.pos[k, self.death_i[k], 2])}
                self.events.append(e)
                self.fate[k] = e
        self.events.sort(key=lambda e: e["t"])
        P = self.pos[:, :, :2][self.alive] if self.alive.any() else self.pos[:, :, :2].reshape(-1, 2)
        self.bbox = (float(P[:, 0].min()), float(P[:, 0].max()), float(P[:, 1].min()), float(P[:, 1].max()))
        Z = self.pos[:, :, 2][self.alive] if self.alive.any() else self.pos[:, :, 2].ravel()
        self.z_mean = float(np.mean(Z))
        self.key_events = [e for e in self.events if e["type"] in ("kill", "crash")]
        return self

    def frame_at(self, t):
        f = (t - self.t[0]) / self.dt
        if self.T < 2:
            return 0, 0.0
        i = int(math.floor(f))
        i = max(0, min(self.T - 2, i))
        return i, max(0.0, min(1.0, f - i))

    def state(self, t):
        """Interpolated state at time t: pos [N,3] km, axes [N,3,3] (columns right wing, nose, canopy), alive,
        discrete fields of the frame that ends the current step."""
        i, f = self.frame_at(t)
        j = min(self.T - 1, i + 1)
        pos = self.pos[:, i] * (1 - f) + self.pos[:, j] * f
        alive = t < self.death_t
        di = np.minimum(self.death_i, self.T - 1)
        dead = ~alive
        if dead.any():
            pos[dead] = self.pos[dead, di[dead]]
        M = axes(self.att[:, i]) * (1 - f) + axes(self.att[:, j]) * f
        if dead.any():
            M[dead] = axes(self.att[dead, di[dead]])
        M = orthonormal(M)
        k = j if f > 1e-9 else i            # discrete fields: the step that ends at frame k
        out = {"i": i, "f": f, "k": k, "pos": pos, "M": M, "alive": alive,
               "firing": self.firing[:, k] & alive, "option": self.option[:, k]}
        for name in ("tas", "mach", "g", "ammo", "shield"):
            arr = getattr(self, name)
            out[name] = None if arr is None else arr[:, k]
        return out


def axes(att):
    """att [...,3] = (roll, pitch, heading) rad -> [...,3,3] with columns (right wing, nose, canopy) in (E, N, U).
    README 'Rendering notes': aerospace z-y-x order, heading clockwise from north."""
    phi, th, psi = att[..., 0], att[..., 1], att[..., 2]
    sf, cf, st, ct, sp, cp = np.sin(phi), np.cos(phi), np.sin(th), np.cos(th), np.sin(psi), np.cos(psi)
    nose = np.stack([sp * ct, cp * ct, st], -1)
    right = np.stack([sp * st * sf + cp * cf, cp * st * sf - sp * cf, -ct * sf], -1)
    up = np.stack([cp * sf - sp * st * cf, -cp * st * cf - sp * sf, ct * cf], -1)
    return np.stack([right, nose, up], -1)


def orthonormal(M):
    nose = M[..., :, 1]
    nose = nose / np.maximum(np.linalg.norm(nose, axis=-1, keepdims=True), 1e-9)
    up = M[..., :, 2]
    up = up - nose * np.sum(up * nose, -1, keepdims=True)
    up = up / np.maximum(np.linalg.norm(up, axis=-1, keepdims=True), 1e-9)
    right = np.cross(nose, up)
    return np.stack([right, nose, up], -1)


# ----------------------------------------------------------------------------------------------- schema helpers
POS_X = ("x", "east", "pos_x", "x_m", "x_km", "e")
POS_Y = ("y", "north", "pos_y", "y_m", "y_km", "n")
POS_Z = ("z", "alt", "altitude", "h", "up", "pos_z", "z_m", "alt_m", "z_km", "alt_km", "h_sl")
LAT = ("lat", "latitude", "lat_deg")
LON = ("lon", "lng", "long", "longitude", "lon_deg")
ROLL = ("roll", "phi", "bank", "roll_deg", "roll_rad")
PITCH = ("pitch", "theta", "pitch_deg", "pitch_rad")
YAW = ("heading", "psi", "yaw", "hdg", "heading_deg", "yaw_deg", "heading_rad", "yaw_rad")
ALIVE = ("alive", "active", "is_alive")
DEAD = ("dead", "destroyed", "is_dead")
FIRE = ("fire", "firing", "cannon", "shooting", "gun", "fire_flag")
OPT = ("opt", "option", "skill", "action", "mode_opt")
TAS = ("tas", "speed", "vt", "v", "airspeed")
MACH = ("mach",)
GLOAD = ("g", "load", "nz", "load_factor", "gload")
AMMO = ("ammo", "bursts_left")
SHIELD = ("shield",)
OPT_WORDS = {"attack": 0, "공격": 0, "atk": 0, "engage": 1, "교전": 1, "eng": 1, "defend": 2, "defense": 2,
             "defence": 2, "방어": 2, "def": 2}
TYPE_WORDS = {"f16": "F-16", "f-16": "F-16", "a4": "A-4", "a-4": "A-4"}


def _pick(d, names):
    for nm in names:
        if nm in d:
            return nm, d[nm]
    low = {str(k).lower(): k for k in d}
    for nm in names:
        if nm in low:
            return low[nm], d[low[nm]]
    return None, None


def _num(v, n=None):
    """List of numbers (None -> nan) to float array."""
    try:
        a = np.asarray([np.nan if x is None else x for x in v], dtype=float)
    except (TypeError, ValueError):
        a = np.full(len(v), np.nan)
    return a


def _opt_array(v):
    out = np.full(len(v), -1, np.int8)
    for i, x in enumerate(v):
        if x is None:
            continue
        if isinstance(x, str):
            out[i] = OPT_WORDS.get(x.strip().lower(), -1)
        else:
            try:
                xi = int(x)
            except (TypeError, ValueError):
                continue
            out[i] = xi if xi in (0, 1, 2) else -1
    return out


def _team(meta, aid, k, n):
    v = meta.get("team", meta.get("side", meta.get("color_team")))
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("blue", "b", "own", "ally", "friendly", "청", "청군", "learner"):
            return 0
        if s in ("red", "r", "opp", "enemy", "opponent", "적", "적군", "hostile"):
            return 1
        try:
            return 1 if int(s) else 0
        except ValueError:
            pass
    elif v is not None:
        try:
            return 1 if int(v) else 0
        except (TypeError, ValueError):
            pass
    s = str(aid).upper()
    if s.startswith("B"):
        return 0
    if s.startswith("R"):
        return 1
    return 0 if k < n / 2 else 1


def _airframe(meta):
    v = meta.get("airframe", meta.get("type", meta.get("model", meta.get("aircraft", ""))))
    s = str(v or "").strip()
    return TYPE_WORDS.get(s.lower().replace(" ", ""), s or "기체")


def _units(doc):
    u = {}
    for key in ("fields", "units"):
        d = doc.get(key)
        if isinstance(d, dict):
            for k, v in d.items():
                u[str(k).lower()] = str(v).lower()
    return u


def _len_unit(unit_text):
    if not unit_text:
        return None
    s = unit_text.strip()
    if s.startswith("km"):
        return 1.0
    if s.startswith("ft") or "feet" in s:
        return 0.0003048
    if s.startswith("m") and not s.startswith("mach"):
        return 0.001
    return None


def _ang_unit(unit_text):
    if not unit_text:
        return None
    s = unit_text.strip()
    if s.startswith("deg") or "degree" in s:
        return math.pi / 180
    if s.startswith("rad"):
        return 1.0
    return None


def _event_type(s):
    s = str(s or "").strip().lower().replace("-", "_").replace(" ", "_")
    if s in ("kill", "shot_down", "shotdown", "destroyed", "hit_kill", "killed", "shootdown"):
        return "kill"
    if s in ("crash", "self_crash", "crashed", "lost", "termination"):
        return "crash"
    if s in ("burst", "shot", "fire", "cannon", "gun", "fire_start"):
        return "burst"
    if s in ("shield_on", "shield_off"):
        return s
    return s or None


def _cause(s):
    s = str(s or "unknown").strip().lower()
    if s in ("floor", "ground", "min_alt", "altitude_low", "low_altitude", "alt_floor", "below_floor"):
        return "floor"
    if s in ("ceiling", "max_alt", "altitude_high", "high_altitude", "above_ceiling"):
        return "ceiling"
    if s in ("map_edge", "boundary", "out_of_bounds", "geofence", "edge", "map", "out_of_map"):
        return "map_edge"
    if s in ("overload", "overg", "over_g", "g", "g_limit"):
        return "overload"
    return s


# ------------------------------------------------------------------------------------------- normalise any layout
def _collect(doc):
    """Return (ids, metas, tracks {id: {field: list}}, t or None, dt or None)."""
    metas = {}
    tracks = {}
    ids = []
    t = None
    dt = None
    fr = doc.get("frames")
    if isinstance(fr, dict):
        n = fr.get("n")
        dt = fr.get("dt_s", fr.get("dt"))
        ll = fr.get("ll")
        if dt is not None and n is not None:
            t = (np.asarray(ll, float) if (ll is not None and not fr.get("ll_is_range")) else np.arange(int(n))) * float(dt)
        elif fr.get("t") is not None:
            t = _num(fr["t"])
    if t is None:
        for key in ("t", "time", "times", "t_s"):
            if isinstance(doc.get(key), list):
                t = _num(doc[key])
                break
    if dt is None:
        dt = doc.get("dt_s", doc.get("dt"))
    ac_list = doc.get("aircraft") if isinstance(doc.get("aircraft"), list) else None
    if ac_list:
        for k, a in enumerate(ac_list):
            if isinstance(a, dict):
                aid = str(a.get("id", a.get("name", f"A{k + 1}")))
                metas[aid] = a
    tr = doc.get("tracks")
    if isinstance(tr, dict):                                      # maspo-replay/1
        for aid, d in tr.items():
            ids.append(str(aid))
            tracks[str(aid)] = d
    elif isinstance(tr, list):                                    # list of per-aircraft dicts
        for k, d in enumerate(tr):
            aid = str(d.get("id", d.get("name", f"A{k + 1}")))
            ids.append(aid)
            tracks[aid] = d.get("track", d.get("states", d))
            metas.setdefault(aid, d)
    elif ac_list and any(isinstance(a, dict) and any(isinstance(v, list) and len(v) > 2 for v in a.values())
                         for a in ac_list):                       # columnar arrays inside the aircraft list
        for k, a in enumerate(ac_list):
            aid = str(a.get("id", a.get("name", f"A{k + 1}")))
            ids.append(aid)
            tracks[aid] = a.get("track", a.get("states", a))
    elif isinstance(fr, list):                                    # per-frame list
        times = []
        rows = []
        for i, f in enumerate(fr):
            if not isinstance(f, dict):
                continue
            times.append(f.get("t", f.get("time", None)))
            states = f.get("aircraft", f.get("agents", f.get("states", f.get("planes", f.get("units", {})))))
            if isinstance(states, dict):
                states = [dict(v, id=k) for k, v in states.items()]
            rows.append(states or [])
        order = []
        for states in rows:
            for s in states:
                aid = str(s.get("id", s.get("name")))
                if aid not in order:
                    order.append(aid)
        T = len(rows)
        for aid in order:
            tracks[aid] = {}
        for i, states in enumerate(rows):
            for s in states:
                aid = str(s.get("id", s.get("name")))
                d = tracks[aid]
                for fk, fv in s.items():
                    if fk in ("id", "name"):
                        continue
                    if isinstance(fv, (list, tuple)) and fk in ("pos", "position"):
                        for c, nm in zip(fv, ("x", "y", "z")):
                            d.setdefault(nm, [None] * T)[i] = c
                        continue
                    if isinstance(fv, (int, float, str, bool)) or fv is None:
                        d.setdefault(fk, [None] * T)[i] = fv
                for mk in ("team", "side", "airframe", "type", "model"):
                    if mk in s:
                        metas.setdefault(aid, {})[mk] = s[mk]
        ids = order
        if all(x is not None for x in times) and times:
            t = _num(times)
    return ids, metas, tracks, t, dt


def normalise(doc, source=None, key=None):
    if isinstance(doc, list):
        doc = {"frames": doc}
    ids, metas, tracks, t, dt = _collect(doc)
    if not ids:
        raise ValueError("no aircraft tracks found")
    units = _units(doc)
    # per-aircraft time bases (columnar exports may carry their own t)
    lens = []
    for aid in ids:
        d = tracks[aid]
        _, xs = _pick(d, POS_X + LAT + ("pos", "position"))
        lens.append(len(xs) if xs is not None else 0)
    T = max(lens) if lens else 0
    if T == 0:
        raise ValueError("empty tracks")
    if t is None or len(t) != T:
        own = None
        for aid in ids:
            nm, tv = _pick(tracks[aid], ("t", "time", "t_s"))
            if tv is not None and len(tv) == T:
                own = _num(tv)
                break
        t = own if own is not None else np.arange(T) * float(dt or 0.1)
    t = np.asarray(t, float)
    N = len(ids)
    raw = {}

    def field(names, fill=np.nan):
        out = np.full((N, T), fill, float)
        found = False
        for k, aid in enumerate(ids):
            nm, v = _pick(tracks[aid], names)
            if v is None:
                continue
            a = _num(v)
            out[k, :min(T, len(a))] = a[:T]
            found = True
            raw.setdefault(names[0], nm)
        return out, found

    # ---------------------------------------------------------------- positions -> km
    X, fx = field(POS_X)
    Y, fy = field(POS_Y)
    Z, _ = field(POS_Z)
    if not (fx and fy):
        for k, aid in enumerate(ids):                          # 'pos': [[x,y,z],...]
            nm, v = _pick(tracks[aid], ("pos", "position", "xyz"))
            if v is not None:
                a = np.asarray([[np.nan] * 3 if p is None else p for p in v], float)
                X[k, :len(a)], Y[k, :len(a)] = a[:T, 0], a[:T, 1]
                if a.shape[1] > 2:
                    Z[k, :len(a)] = a[:T, 2]
                fx = fy = True
    used_latlon = False
    if not (fx and fy):
        LA, fla = field(LAT)
        LO, flo = field(LON)
        if fla and flo:
            lat0, lon0 = np.nanmean(LA), np.nanmean(LO)
            X = (LO - lon0) * math.cos(math.radians(lat0)) * 111.320
            Y = (LA - lat0) * 110.574
            used_latlon = True
        else:
            raise ValueError("no positions (x/y or lat/lon) found")
    if not used_latlon:
        sx = _len_unit(units.get(raw.get("x", "x"))) or _len_unit(units.get("x"))
        if sx is None:
            mag = np.nanmax(np.abs(np.concatenate([X.ravel(), Y.ravel()]))) if np.isfinite(X).any() else 0
            sx = 0.001 if mag > 500 else 1.0
        X, Y = X * sx, Y * sx
    sz = _len_unit(units.get(raw.get("z", "z"))) or _len_unit(units.get("z")) or _len_unit(units.get("alt"))
    if sz is None:
        zmag = np.nanmax(np.abs(Z)) if np.isfinite(Z).any() else 0
        sz = 0.001 if zmag > 100 else 1.0
    Z = np.nan_to_num(Z * sz, nan=6.0) if not np.isfinite(Z).all() else Z * sz
    pos = np.stack([X, Y, Z], -1)
    # ---------------------------------------------------------------- attitude -> rad
    R, fr_ = field(ROLL, 0.0)
    P, fp = field(PITCH, 0.0)
    H, fh = field(YAW, np.nan)

    def ang_scale(arr, name, found):
        if not found:
            return 1.0
        s = _ang_unit(units.get(raw.get(name, name), "")) or _ang_unit(units.get(name, ""))
        if s is None:
            m = np.nanmax(np.abs(arr)) if np.isfinite(arr).any() else 0
            s = math.pi / 180 if m > 2 * math.pi + 0.2 else 1.0
        return s

    R = np.nan_to_num(R * ang_scale(R, "roll", fr_))
    P = np.nan_to_num(P * ang_scale(P, "pitch", fp))
    if fh and np.isfinite(H).any():
        H = H * ang_scale(H, "heading", fh)
        H = np.where(np.isfinite(H), H, 0.0)
    else:                                                      # heading from the ground track
        dx = np.gradient(pos[:, :, 0], axis=1)
        dy = np.gradient(pos[:, :, 1], axis=1)
        H = np.arctan2(dx, dy)
    att = np.stack([R, P, H], -1)
    # ---------------------------------------------------------------- flags
    finite = np.isfinite(pos).all(-1)
    A, fa = field(ALIVE)
    if fa:
        alive = (np.nan_to_num(A, nan=0) > 0.5) & finite
    else:
        Dd, fd = field(DEAD)
        alive = (~(np.nan_to_num(Dd, nan=0) > 0.5) & finite) if fd else finite.copy()
    F, ff = field(FIRE, 0.0)
    firing = np.nan_to_num(F) > 0.5
    option = np.full((N, T), -1, np.int8)
    for k, aid in enumerate(ids):
        nm, v = _pick(tracks[aid], OPT)
        if v is not None:
            option[k, :min(T, len(v))] = _opt_array(v)[:T]

    def maybe(names):
        a, found = field(names)
        return a if found else None

    tas, mach, gl, ammo, shield = maybe(TAS), maybe(MACH), maybe(GLOAD), maybe(AMMO), maybe(SHIELD)
    if tas is None:                                            # from velocity components or the track
        VX, fvx = field(("vx", "v_east", "ve"))
        VY, fvy = field(("vy", "v_north", "vn"))
        VZ, fvz = field(("vz", "v_up", "vu"))
        if fvx and fvy:
            tas = np.sqrt(VX ** 2 + VY ** 2 + np.nan_to_num(VZ) ** 2)
        elif T > 2:
            dtt = np.gradient(t)
            tas = np.linalg.norm(np.gradient(pos, axis=1), axis=-1) / np.maximum(dtt, 1e-6) * 1000.0
    # ---------------------------------------------------------------- uniform time base
    if T > 2:
        d = np.diff(t)
        step = float(np.median(d))
        if step <= 0:
            step = float(dt or 0.1)
        if np.max(np.abs(d - step)) > 1e-6 * max(step, 1e-9) + 1e-9:
            tu = np.arange(t[0], t[-1] + step * 0.5, step)

            def rs(a, kind="lin"):
                if a is None:
                    return None
                out = np.empty((a.shape[0], len(tu)) + a.shape[2:], a.dtype if kind != "lin" else float)
                for k in range(a.shape[0]):
                    if kind == "lin":
                        if a.ndim == 3:
                            for c in range(a.shape[2]):
                                out[k, :, c] = np.interp(tu, t, a[k, :, c])
                        else:
                            out[k] = np.interp(tu, t, a[k])
                    else:
                        idx = np.clip(np.searchsorted(t, tu, side="right") - 1, 0, len(t) - 1)
                        out[k] = a[k, idx]
                return out
            att_u = np.unwrap(att, axis=1)
            pos, att = rs(pos), rs(att_u)
            alive, firing, option = rs(alive, "step"), rs(firing, "step"), rs(option, "step")
            tas, mach, gl, ammo, shield = rs(tas), rs(mach), rs(gl), rs(ammo, "step"), rs(shield, "step")
            t = tu
        dt_u = step
    else:
        dt_u = float(dt or 0.1)
    T = len(t)
    # ---------------------------------------------------------------- meta per aircraft
    team = np.array([_team(metas.get(aid, {}), aid, k, N) for k, aid in enumerate(ids)], int)
    types = [_airframe(metas.get(aid, {})) for aid in ids]
    # ---------------------------------------------------------------- events
    events = []
    idx_of = {aid: k for k, aid in enumerate(ids)}

    def ac(v):
        if v is None:
            return None
        if isinstance(v, (int, np.integer)) and str(v) not in idx_of:
            return int(v) if 0 <= int(v) < N else None
        return idx_of.get(str(v))

    for e in doc.get("events") or []:
        if not isinstance(e, dict):
            continue
        typ = _event_type(e.get("type", e.get("kind", e.get("event"))))
        if typ is None:
            continue
        te = e.get("t", e.get("time", e.get("t_s")))
        if te is None:
            fi = e.get("ll", e.get("frame", e.get("step")))
            te = (float(fi) * dt_u + t[0]) if fi is not None else None
        if te is None:
            continue
        te = float(te)
        i = int(round((te - t[0]) / dt_u))
        out = {"type": typ, "t": te, "i": max(0, min(T - 1, i))}
        if typ == "kill":
            out["victim"] = ac(e.get("victim", e.get("target", e.get("aircraft", e.get("id")))))
            out["shooter"] = ac(e.get("shooter", e.get("by", e.get("killer", e.get("attacker")))))
            sh = e.get("shooters")
            out["shooters"] = [ac(s) for s in sh] if isinstance(sh, list) else (
                [out["shooter"]] if out["shooter"] is not None else [])
            if out["victim"] is None:
                continue
            out["ac"] = out["victim"]
        elif typ == "crash":
            out["ac"] = ac(e.get("aircraft", e.get("id", e.get("victim"))))
            if out["ac"] is None:
                continue
            out["cause"] = _cause(e.get("cause", e.get("reason")))
            alt = e.get("alt_m", e.get("alt"))
            out["alt_km"] = float(alt) / 1000.0 if alt is not None and float(alt) > 100 else (
                float(alt) if alt is not None else float(pos[out["ac"], out["i"], 2]))
        else:
            out["ac"] = ac(e.get("aircraft", e.get("id", e.get("shooter"))))
            if "ammo_left" in e:
                out["ammo_left"] = e["ammo_left"]
            if "mode" in e:
                out["mode"] = e["mode"]
        events.append(out)
    # alive from events when the export has no per-frame flag
    if not fa:
        for e in events:
            if e["type"] in ("kill", "crash") and e.get("ac") is not None:
                alive[e["ac"], e["i"]:] = False
    B = Battle()
    B.t, B.dt, B.ids, B.team, B.type = t, dt_u, ids, team, types
    B.pos, B.att, B.alive, B.firing, B.option = pos, att, alive, firing, option
    B.tas, B.mach, B.g = tas, mach, gl
    B.ammo = None if ammo is None else np.nan_to_num(ammo, nan=-1).astype(int)
    B.shield = None if shield is None else np.nan_to_num(shield, nan=0).astype(int)
    B.events = events
    dec = doc.get("decisions") if isinstance(doc.get("decisions"), list) else []
    B.decision_t = np.array(sorted(float(d["t"]) for d in dec if isinstance(d, dict) and d.get("t") is not None))
    lim = (doc.get("coords") or {}).get("limits") or doc.get("limits") or {}
    if lim:
        B.limits = {"floor_km": float(lim.get("floor_m", 2500.0)) / 1000.0,
                    "ceiling_km": float(lim.get("ceiling_m", 10000.0)) / 1000.0,
                    "map_radius_km": float(lim.get("map_radius_m", 40000.0)) / 1000.0}
    B.key = key or doc.get("scenario") or (os.path.splitext(os.path.basename(source))[0] if source else "battle")
    B.label = SCENARIO_KO.get(B.key) or _pretty(B.key)
    B.title = str(doc.get("title") or "")
    B.path = source
    B.meta = _meta(doc, B)
    return B.finish()


def _pretty(key):
    s = str(key)
    head, _, rest = s.partition("_")
    if rest and len(head) <= 3 and head[:1].isalpha() and head[1:].isdigit() or (rest and len(head) == 1):
        s = rest
    return s.replace("_", " ")


def _meta(doc, B):
    bt = doc.get("battle") or {}
    res = doc.get("result") or {}
    val = doc.get("validation") or None
    m = {"family": doc.get("family"), "mode": bt.get("mode"), "policy": bt.get("policy"),
         "opponent_policy": bt.get("opponent_policy"), "n_per_team": bt.get("n_per_team"), "seed": bt.get("seed"),
         "opponents": bt.get("opponents"), "shield": bt.get("shield"), "outcome": res.get("outcome"),
         "t_end_s": res.get("t_end_s", float(B.t[-1])), "steps": res.get("steps"),
         "opp_dead": res.get("opp_dead"), "opp_shot": res.get("opp_shot"), "opp_crash": res.get("opp_crash"),
         "own_dead": res.get("own_dead"), "own_shot": res.get("own_shot"), "own_crash": res.get("own_crash"),
         "time_up": res.get("time_up"), "schema": doc.get("schema"), "scenario": doc.get("scenario"),
         "validation": None, "provenance": doc.get("provenance") or {}}
    if m["n_per_team"] is None:
        m["n_per_team"] = int(max(np.sum(B.team == 0), np.sum(B.team == 1))) if len(B.team) else None
    if isinstance(val, dict):
        cmp_ = val.get("comparison") or None
        m["validation"] = {"server_record": val.get("server_record"),
                           "match": None if not cmp_ else cmp_.get("match_outcome_and_counts"),
                           "match_steps": None if not cmp_ else cmp_.get("match_steps"),
                           "diff": None if not cmp_ else cmp_.get("diff_ours_vs_server"),
                           "file": val.get("server_record_file")}
    m["view_only"] = doc.get("view_only", False)
    return m


def load(path):
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    B = normalise(doc, source=path, key=os.path.splitext(os.path.basename(path))[0])
    B.mtime = os.path.getmtime(path)
    return B


# ---------------------------------------------------------------------------------------------------- library
class Entry:
    def __init__(self, key, path, mtime):
        self.key, self.path, self.mtime = key, path, mtime
        self.label = SCENARIO_KO.get(key) or _pretty(key)
        self.error = None


class Library:
    """Lists replays/data/*.json (index.json excluded), loads them lazily and caches the last few."""

    def __init__(self, folder=None):
        self.folder = folder or REPLAY_DIR
        self.cache: dict = {}
        self.entries: list[Entry] = []
        self.scan()

    def scan(self):
        out = []

        def order(p):                      # a, b, b2, c, c2, ... (the exporter's scenario letters)
            stem = os.path.splitext(os.path.basename(p))[0]
            head = stem.split("_")[0]
            return (head[:1].lower(), head[1:], stem)

        for p in sorted(glob.glob(os.path.join(self.folder, "*.json")), key=order):
            name = os.path.basename(p)
            if name.lower() in ("index.json",) or name.startswith("_"):
                continue
            try:
                mt = os.path.getmtime(p)
            except OSError:
                continue
            out.append(Entry(os.path.splitext(name)[0], p, mt))
        changed = [(e.key, e.mtime) for e in out] != [(e.key, e.mtime) for e in self.entries]
        old_err = {e.key: e.error for e in self.entries}
        for e in out:
            e.error = old_err.get(e.key) if not changed else None
        self.entries = out
        return changed

    def keys(self):
        return [e.key for e in self.entries]

    def entry(self, key):
        for e in self.entries:
            if e.key == key:
                return e
        return None

    def get(self, key):
        e = self.entry(key)
        if e is None:
            raise KeyError(key)
        c = self.cache.get(key)
        if c is not None and c.mtime == e.mtime:
            return c
        try:
            B = load(e.path)
        except Exception as exc:  # noqa: BLE001 — a file may be half written by the exporter
            e.error = f"{type(exc).__name__}: {exc}"
            raise
        e.error = None
        self.cache[key] = B
        while len(self.cache) > 3:
            self.cache.pop(next(iter(self.cache)))
        return B


def synthetic(seed=20261202):
    """Display two circular paths while the recording folder is empty."""
    t = np.arange(601) * 0.1
    tracks = {}
    aircraft = []
    for i, team in enumerate(("blue", "red")):
        aid = ("B1", "R2")[i]
        angle = 2 * np.pi * t / 60 + i * np.pi
        tracks[aid] = {"x": (4000 * np.cos(angle)).tolist(),
                       "y": (4000 * np.sin(angle)).tolist(),
                       "z": np.full(t.size, 6000 + 500 * i).tolist(),
                       "heading": (-np.degrees(angle) % 360).tolist()}
        aircraft.append({"id": aid, "team": team, "airframe": "F16"})
    doc = {"title": "합성 원형 궤적", "scenario": "synthetic",
           "battle": {"mode": "synthetic", "n_per_team": 1},
           "frames": {"n": len(t), "dt_s": 0.1}, "fields": {"x": "m", "y": "m", "z": "m", "heading": "deg"},
           "aircraft": aircraft, "tracks": tracks, "events": [], "result": {}}
    battle = normalise(doc, key="synthetic")
    battle.synthetic = True
    battle.label = battle.title = "합성 궤적 · 실제 전투 아님"
    return battle
