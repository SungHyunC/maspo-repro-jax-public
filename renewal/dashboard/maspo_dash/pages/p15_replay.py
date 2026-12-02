"""15 3D battle replay: a software-rendered orbit view (pygame only, no OpenGL) of the HHMARL/JSBSim battles that the
replay agent re-simulated into renewal/replays/data/*.json -- or, when that folder is empty, of a clearly labelled
synthetic trajectory (layout only, never a result).

Rendering: perspective camera with near-plane clipping; ground grid, the 40 km map circle and the translucent
altitude limits (2.5 km floor, 10 km ceiling) are cached per camera in a background layer; trail segments, drop lines,
aircraft triangles (flat-shaded low-poly delta jets), cannon cones and event bursts are depth-sorted together
(painter's algorithm); labels and the HUD are drawn on top.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pygame

from .. import gfx, text
from .. import replay_data as RD
from ..chart import fmt, tip
from ..layout import CHART_BOTTOM, CHART_Y, CHART_Y_CTRL, CW, EYEBROW_Y, FOOT_Y, SUB_Y, TAKE_Y, TITLE_Y, X0, X1
from ..theme import T, mix
from ..widgets import Scrubber, Segmented
from .base import Page

SIDE_W = 392
GAP = 24
TRANS_H = 74
RADIUS = 18
FOV = math.radians(44)
NEAR = 0.03                      # km
TRAIL_S = 30.0                   # trail length (s of battle time)
TRAIL_STEP_S = 0.5               # trail vertex spacing (s)
GLYPH_PX = 50.0                  # aircraft length on screen at the orbit distance
CONE_HALF = math.radians(8.0)    # WEZ cone of the README (8 deg half-angle, 3.5 km)
CONE_KM = 3.5
SPEEDS = [(0.5, "0.5×"), (1, "1×"), (2, "2×"), (4, "4×"), (8, "8×")]
EL_MIN, EL_MAX = math.radians(4), math.radians(89)
D_MIN, D_MAX = 1.5, 180.0
NB = 12                          # trail fade levels
LIGHT = np.array([-0.35, 0.42, 0.84]) / np.linalg.norm([-0.35, 0.42, 0.84])
SYNTH_BADGE = "합성 궤적 · 실제 전투 아님 (replays/data 없음)"

TITLE_REAL = "3D 리플레이: 다시 돌려 본 실제 JSBSim 공중전"
TITLE_SYN = "3D 리플레이: 합성 궤적 (실제 전투 아님)"
TAKE_REAL = "JSBSim에서 기록한 비행 궤적과 결과를 시간순으로 다시 본다"
TAKE_MODE = {"flat": "지휘관 없이 평면 정책이 0.1초마다 직접 조종한 JSBSim 전투를 그대로 다시 본다 (기술 선택 없음)",
             "duel": "공격 기술끼리 1대1로 맞붙은 JSBSim 결투를 그대로 다시 본다 (지휘관 없음)"}
TAKE_SYN = "리플레이 파일이 아직 없어 합성 궤적으로 화면 구성만 보여 준다 (실제 전투 아님)"
SUB_REAL = ("Re-simulated HHMARL/JSBSim battles, 0.1 s frames · drag to orbit, right-drag to pan, wheel to zoom, "
            "Space to play · hover an aircraft")
SUB_SYN = "Synthetic placeholder trajectory (no replay file yet) · drag to orbit, right-drag to pan, wheel to zoom"

VIEWC = {
    "light": {"sky_top": (226, 235, 247), "sky_hor": (246, 248, 252), "gnd_far": (238, 241, 246),
              "gnd_near": (223, 229, 237), "haze": (233, 237, 243), "grid": (190, 199, 211),
              "floor": (71, 85, 105, 22), "ceil": (71, 85, 105, 9)},
    "dark": {"sky_top": (7, 12, 23), "sky_hor": (25, 35, 55), "gnd_far": (21, 29, 46), "gnd_near": (10, 16, 29),
             "haze": (16, 23, 38), "grid": (44, 58, 84), "floor": (148, 170, 210, 20), "ceil": (148, 170, 210, 9)},
}

# ------------------------------------------------------------------------------------------- aircraft glyph mesh
# local frame: +X right wing, +Y nose, +Z canopy (README "Rendering notes"); length 1.1 units
_V = np.array([
    (0.00, 0.60, 0.00), (0.00, -0.42, 0.075), (0.00, -0.42, -0.05), (-0.07, -0.40, 0.00), (0.07, -0.40, 0.00),
    (0.00, 0.10, 0.09),                                                       # 0-5 fuselage
    (-0.025, 0.16, 0.0), (-0.50, -0.28, 0.0), (-0.06, -0.32, 0.0),            # 6-8 left wing
    (0.025, 0.16, 0.0), (0.50, -0.28, 0.0), (0.06, -0.32, 0.0),               # 9-11 right wing
    (0.0, -0.17, 0.06), (0.0, -0.47, 0.31), (0.0, -0.50, 0.06),               # 12-14 fin
    (-0.05, -0.33, 0.0), (-0.22, -0.50, 0.0), (-0.05, -0.50, 0.0),            # 15-17 left stabiliser
    (0.05, -0.33, 0.0), (0.22, -0.50, 0.0), (0.05, -0.50, 0.0),               # 18-20 right stabiliser
])
_F = np.array([(0, 5, 4), (0, 3, 5), (5, 1, 4), (5, 3, 1), (0, 4, 2), (0, 2, 3), (1, 4, 2), (1, 2, 3),
               (6, 7, 8), (9, 11, 10), (12, 13, 14), (15, 16, 17), (18, 20, 19)])
_CLOSED = 8                      # first 8 faces form the closed fuselage (back-face culled); the rest are two-sided
for _i in range(_CLOSED):        # outward winding
    _a, _b, _c = _V[_F[_i]]
    if np.dot(np.cross(_b - _a, _c - _a), (_a + _b + _c) / 3 - np.array([0.0, 0.0, 0.01])) < 0:
        _F[_i] = _F[_i][[0, 2, 1]]
_TWO_SIDED = np.arange(len(_F)) >= _CLOSED



# ----------------------------------------------------------------------------------- memoised text measuring
# Font.size() costs ~0.1 ms per call for Hangul; the page re-renders every frame while playing, so every width and
# every wrap is memoised here (text.render already caches the glyph surfaces).
_TW: dict = {}
_WR: dict = {}


def twidth(s, size, weight="regular"):
    k = (s, size, weight)
    v = _TW.get(k)
    if v is None:
        if len(_TW) > 6000:
            _TW.clear()
        v = _TW[k] = text.width(s, size, weight)
    return v


def wrap(s, size, max_w, weight="regular"):
    k = (s, size, max_w, weight)
    v = _WR.get(k)
    if v is None:
        if len(_WR) > 2000:
            _WR.clear()
        v = _WR[k] = text.wrap(s, size, max_w, weight)
    return v


def draw_wrapped(surf, s, pos, size, color, max_w, weight="regular", line_h=None, max_lines=None):
    lines = list(wrap(s, size, max_w, weight))
    if max_lines and len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip() + "…"
    lh = line_h or int(size * 1.45)
    for i, ln in enumerate(lines):
        text.draw(surf, ln, (pos[0], pos[1] + i * lh), size, color, weight)
    return len(lines) * lh


def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def mmss(t, tenth=True):
    t = max(0.0, float(t))
    m = int(t // 60)
    s = t - 60 * m
    return f"{m:02d}:{s:04.1f}" if tenth else f"{m:02d}:{int(s):02d}"


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# --------------------------------------------------------------------------------------------------- camera view
class View:
    """Perspective camera from the orbit state (az, el, log distance, target xyz) for a viewport of w x h px."""

    def __init__(self, cam, w, h):
        az, el, ld, tx, ty, tz = (float(v) for v in cam)
        self.az, self.el, self.d = az, el, math.exp(ld)
        ce, se, ca, sa = math.cos(el), math.sin(el), math.cos(az), math.sin(az)
        off = np.array([ce * ca, ce * sa, se])
        self.target = np.array([tx, ty, tz])
        self.eye = self.target + self.d * off
        f = -off
        r = np.array([f[1], -f[0], 0.0])
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        self.r, self.u, self.f = r, u, f
        self.R = np.stack([r, u, f])
        self.w, self.h = w, h
        self.cx, self.cy = w / 2.0, h / 2.0
        self.focal = (h / 2.0) / math.tan(FOV / 2)

    def cam(self, P):
        return (np.asarray(P, float) - self.eye) @ self.R.T

    def scr(self, C):
        z = np.maximum(C[..., 2], 1e-6)
        return np.stack([self.cx + self.focal * C[..., 0] / z, self.cy - self.focal * C[..., 1] / z], -1)

    def point(self, P):
        """Screen position of one world point, or None behind the near plane."""
        C = self.cam(P)
        if C[2] <= NEAR:
            return None
        return (self.cx + self.focal * C[0] / C[2], self.cy - self.focal * C[1] / C[2])


def clip_segments(C0, C1):
    """Clip camera-space segments against the near plane. Returns (C0, C1, kept mask)."""
    z0, z1 = C0[:, 2], C1[:, 2]
    keep = (z0 > NEAR) | (z1 > NEAR)
    C0, C1 = C0[keep].copy(), C1[keep].copy()
    z0, z1 = C0[:, 2], C1[:, 2]
    b0, b1 = z0 <= NEAR, z1 <= NEAR
    if b0.any():
        t = ((NEAR + 1e-6 - z0[b0]) / (z1[b0] - z0[b0]))[:, None]
        C0[b0] = C0[b0] + (C1[b0] - C0[b0]) * t
    if b1.any():
        t = ((NEAR + 1e-6 - z1[b1]) / (z0[b1] - z1[b1]))[:, None]
        C1[b1] = C1[b1] + (C0[b1] - C1[b1]) * t
    return C0, C1, keep


def clip_poly_near(C):
    out = []
    n = len(C)
    for i in range(n):
        a, b = C[i], C[(i + 1) % n]
        ina, inb = a[2] > NEAR, b[2] > NEAR
        if ina:
            out.append(a)
        if ina != inb:
            t = (NEAR + 1e-6 - a[2]) / (b[2] - a[2])
            out.append(a + (b - a) * t)
    return np.array(out) if out else np.zeros((0, 3))


def clip_poly_rect(pts, x0, y0, x1, y1):
    """Sutherland-Hodgman against a screen rectangle (keeps fills of huge near-camera polygons cheap)."""
    def clip(poly, inside, cross):
        out = []
        for i in range(len(poly)):
            a, b = poly[i], poly[(i + 1) % len(poly)]
            ia, ib = inside(a), inside(b)
            if ia:
                out.append(a)
            if ia != ib:
                out.append(cross(a, b))
        return out

    def ix(a, b, x):
        t = (x - a[0]) / (b[0] - a[0])
        return (x, a[1] + (b[1] - a[1]) * t)

    def iy(a, b, y):
        t = (y - a[1]) / (b[1] - a[1])
        return (a[0] + (b[0] - a[0]) * t, y)

    poly = [tuple(p) for p in pts]
    for inside, cross in ((lambda p: p[0] >= x0, lambda a, b: ix(a, b, x0)),
                          (lambda p: p[0] <= x1, lambda a, b: ix(a, b, x1)),
                          (lambda p: p[1] >= y0, lambda a, b: iy(a, b, y0)),
                          (lambda p: p[1] <= y1, lambda a, b: iy(a, b, y1))):
        if not poly:
            break
        poly = clip(poly, inside, cross)
    return poly


def hull(pts):
    pts = sorted(set((round(p[0], 2), round(p[1], 2)) for p in pts))
    if len(pts) < 3:
        return pts

    def cr(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cr(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]


# ---------------------------------------------------------------------------------------------------------- page
class Replay(Page):
    key = "replay"
    nav = "3D 리플레이"
    nav_en = "3D battle replay"
    title = TITLE_REAL
    title_en = "3D battle replay"
    takeaway = TAKE_REAL
    subtitle = SUB_REAL
    sources = ["renewal/replays/data/*.json (export_replay.py: Table I JSBSim 평가 루프를 Windows에서 재시뮬레이션)"]

    # ------------------------------------------------------------------ setup
    def build(self):
        self.lib = RD.Library()
        self.synth = None
        self.B = None
        self.t = 0.0
        self.playing = False
        self.speed = Segmented(SPEEDS, 2, None, None, size=14)
        self.scrub = Scrubber(0.0, 1.0, self._seek)
        self.cam = np.array([-0.9, 0.5, math.log(30.0), 0.0, 0.0, 6.0])
        self.goal = self.cam.copy()
        self.drag = None
        self.follow = None
        self.last_click = (-1.0, (0.0, 0.0))
        self.view_rect = pygame.Rect(0, 0, 1, 1)
        self.strip = pygame.Rect(0, 0, 0, 0)
        self.play_rect = pygame.Rect(0, 0, 1, 1)
        self._strip_key = None
        self._proj = []
        self._rows = []
        self._ev_rows = []
        self._ticks = []
        self._bg = self._bg_key = None
        self._ovl = None
        self._vs = None
        self._corner = {}
        self._pal = None
        self._pal_key = None
        self._scan_t = time.perf_counter()
        self.sel = None
        self._post = None
        self._plane_anchor = {}
        self._map_label = None
        keys = self.lib.keys()
        first = "a_maspo_best" if "a_maspo_best" in keys else (keys[0] if keys else None)
        self._sync_selector()
        self._select(first, initial=True)
        if any(e.error for e in self.lib.entries):
            self._sync_selector()

    def _sync_selector(self):
        ents = [e for e in self.lib.entries if not e.error]
        cur = self.B.key if self.B is not None else None
        if len(ents) > 1:
            keys = [e.key for e in ents]
            val = cur if cur in keys else keys[0]
            size = 14
            labels = [(e.key, e.label) for e in ents]
            total = twidth("전투", 14, "medium") + 16 + sum(twidth(l, size, "medium") + 34 for _, l in labels)
            if total > 1480:
                size = 13
            self.sel = Segmented(labels, val, self._on_battle, "전투", size=size)
            self.controls = [self.sel]
        else:
            self.sel = None
            self.controls = []

    def _select(self, key, initial=False, keep_view=False):
        B = None
        tried = []
        order = ([key] if key else []) + [k for k in self.lib.keys() if k != key]
        for k in order:
            try:
                B = self.lib.get(k)
                break
            except Exception as exc:  # noqa: BLE001
                tried.append((k, exc))
        if tried and not initial:
            self.app.say(f"리플레이 파일을 읽지 못했습니다: {tried[0][0]}")
        if B is None:
            if self.synth is None:
                self.synth = RD.synthetic()
            B = self.synth
        old = self.B
        self.B = B
        self.title = TITLE_SYN if B.synthetic else TITLE_REAL
        self.takeaway = TAKE_SYN if B.synthetic else TAKE_MODE.get(B.meta.get("mode"), TAKE_REAL)
        self.subtitle = SUB_SYN if B.synthetic else SUB_REAL
        if keep_view and old is not None:
            self.t = min(self.t, B.t_end)
        else:
            self.t = self._start_time(B)
            self.playing = False
            self.follow = None
            self.cam = self._fit(B, t=self.t)
            self.goal = self.cam.copy()
        self.scrub.t0, self.scrub.t1 = float(B.t[0]), float(B.t_end)
        self.scrub.value = self.t
        self.scrub.ticks = [(e["t"], self._ev_color(e), "") for e in B.key_events]
        self._bg_key = None
        if self.sel is not None and self.sel.value != B.key and B.key in [k for k, _ in self.sel.options]:
            self.sel.set(B.key, notify=False)

    def _on_battle(self, key):
        self._select(key)

    def _rescan(self):
        if not self.lib.scan():
            return
        cur = self.B.key if self.B is not None else None
        if self.B is not None and not self.B.synthetic and cur in self.lib.keys():
            e = self.lib.entry(cur)
            if e.mtime != self.B.mtime:
                try:
                    self._select(cur, keep_view=True)
                except Exception:  # noqa: BLE001
                    pass
        elif self.B is None or self.B.synthetic or cur not in self.lib.keys():
            keys = self.lib.keys()
            if keys:
                self._select("a_maspo_best" if "a_maspo_best" in keys else keys[0])
        self._sync_selector()
        self.layout_controls()
        self.app.layer_key = None

    @staticmethod
    def _start_time(B):
        ev = B.key_events[0]["t"] if B.key_events else B.t_end * 0.4
        return float(max(B.t[0], min(B.t_end, ev - 14.0)))

    def _view_size(self):
        y = CHART_Y_CTRL if self.controls else CHART_Y
        return CW - SIDE_W - GAP - 2, CHART_BOTTOM - y - 2 - TRANS_H

    def _fit_points(self, P, az, el, box=(0.07, 0.93, 0.17, 0.86), tz=None):
        """Orbit camera at (az, el) whose distance just keeps the world points P inside the given viewport box."""
        P = np.asarray(P, float).reshape(-1, 3)
        lo, hi = P.min(0), P.max(0)
        tgt = (lo + hi) / 2
        if tz is not None:
            tgt[2] = tz
        w, h = self._view_size()

        def ok(d):
            V = View([az, el, math.log(d), *tgt], w, h)
            Cp = V.cam(P)
            if (Cp[:, 2] <= NEAR * 4).any():
                return False
            S = V.scr(Cp)
            return bool((S[:, 0] >= w * box[0]).all() and (S[:, 0] <= w * box[1]).all()
                        and (S[:, 1] >= h * box[2]).all() and (S[:, 1] <= h * box[3]).all())
        a, b = 0.8, 400.0
        for _ in range(28):
            mid = math.sqrt(a * b)
            if ok(mid):
                b = mid
            else:
                a = mid
        return np.array([az, el, math.log(max(D_MIN, min(D_MAX, b))), *tgt])

    def _fit(self, B, el=0.50, az=-0.9, t=None):
        """Overview: the 3-97th percentile box of every position flown (robust to a late run to the map edge),
        widened to keep the aircraft of time t in view."""
        A = B.pos[B.alive] if B.alive.any() else B.pos.reshape(-1, 3)
        lo, hi = np.percentile(A, 3, axis=0), np.percentile(A, 97, axis=0)
        if t is not None:
            st = B.state(t)
            cur = st["pos"][st["alive"]]
            if len(cur):
                lo, hi = np.minimum(lo, cur.min(0)), np.maximum(hi, cur.max(0))
        x0, y0, z0 = lo
        x1, y1, z1 = hi
        P = np.array([(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
        return self._fit_points(P, az, el, tz=(z0 + z1) / 2)

    def _ev_color(self, e):
        if e["type"] == "kill":
            sh = e.get("shooter")
            return T.s("blue") if (sh is not None and self.B is not None and self.B.team[sh] == 0) else T.s("red")
        return T.warn

    # ------------------------------------------------------------------ state
    def static_key(self):
        return (self.B.key if self.B else None, id(self.B), round(self.t, 4), tuple(np.round(self.cam, 5)),
                self.follow, self.sel.value if self.sel else None, len(self.controls))

    def _cam_moving(self):
        d = self.goal - self.cam
        d[0] = wrap_angle(d[0])
        return float(np.max(np.abs(d))) > 2e-4

    def live(self):
        return bool(self.playing or self.drag is not None or self.scrub.drag or self._cam_moving())

    def update(self, dt):
        now = time.perf_counter()
        if now - self._scan_t > 4.0:
            self._scan_t = now
            try:
                self._rescan()
            except Exception:  # noqa: BLE001 — never let a half-written file break the page
                pass
        dt = max(0.0, min(dt, 0.1))
        B = self.B
        if self.playing:
            self.t += dt * float(self.speed.value)
            if self.t >= B.t_end:
                self.t = B.t_end
                self.playing = False
        if self.follow is not None:
            st = B.state(self.t)
            self.goal[3:6] = st["pos"][self.follow]
        if self.drag is None:
            d = self.goal - self.cam
            d[0] = wrap_angle(d[0])
            if float(np.max(np.abs(d))) < 2e-4:
                self.cam = self.goal.copy()
            else:
                self.cam = self.cam + d * (1 - math.exp(-dt * 9.0))
                self.cam[0] = self.goal[0] - wrap_angle(self.goal[0] - self.cam[0])

    def toggle_play(self):
        if not self.playing and self.t >= self.B.t_end - 1e-6:
            self.t = float(self.B.t[0])
        self.playing = not self.playing

    def reset_camera(self):
        self.follow = None
        g = self._fit(self.B, t=self.t)
        g[0] = self.cam[0] + wrap_angle(g[0] - self.cam[0])
        self.goal = g

    def _seek(self, t):
        self.t = float(max(self.B.t[0], min(self.B.t_end, t)))

    # ------------------------------------------------------------------ events
    def on_event(self, e, mouse):
        if e.type == pygame.KEYDOWN:
            if e.key == pygame.K_SPACE:
                self.toggle_play()
                return True
            if e.key == pygame.K_r:
                self.reset_camera()
                return True
            return False
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and mouse is not None:
            if self.play_rect.collidepoint(mouse):
                self.toggle_play()
                return True
        if self.speed.event(e, mouse):
            return True
        if self.scrub.event(e, mouse):
            return True
        if e.type == pygame.MOUSEBUTTONDOWN and mouse is not None:
            if e.button == 1:
                for rect, n in self._rows:
                    if rect.collidepoint(mouse):
                        self._toggle_follow(n)
                        return True
                for rect, te in self._ev_rows:
                    if rect.collidepoint(mouse):
                        self.t = float(max(self.B.t[0], te - 4.0))
                        return True
            if self.view_rect.collidepoint(mouse):
                if e.button == 1:
                    now = time.perf_counter()
                    lt, lp = self.last_click
                    if now - lt < 0.35 and math.hypot(mouse[0] - lp[0], mouse[1] - lp[1]) < 8:
                        self.reset_camera()
                        self.last_click = (-1.0, (0.0, 0.0))
                        return True
                    self.last_click = (now, mouse)
                    self.drag = {"mode": "rot", "last": mouse, "start": mouse, "moved": 0.0}
                    return True
                if e.button in (2, 3):
                    self.drag = {"mode": "pan", "last": mouse, "start": mouse, "moved": 0.0}
                    return True
        if e.type == pygame.MOUSEMOTION and self.drag is not None and mouse is not None:
            dx, dy = mouse[0] - self.drag["last"][0], mouse[1] - self.drag["last"][1]
            self.drag["last"] = mouse
            self.drag["moved"] += abs(dx) + abs(dy)
            c = self.cam.copy()
            if self.drag["mode"] == "rot":
                c[0] -= dx * 0.0065
                c[1] = min(EL_MAX, max(EL_MIN, c[1] + dy * 0.0055))
            else:
                V = View(c, self.view_rect.w, self.view_rect.h)
                kmpx = V.d / V.focal
                fh = np.array([V.f[0], V.f[1], 0.0])
                fh /= max(1e-9, np.linalg.norm(fh))
                rh = np.array([V.r[0], V.r[1], 0.0])
                c[3:6] -= rh * dx * kmpx
                c[3:6] += fh * dy * kmpx / max(0.35, math.sin(c[1]))
                self.follow = None
            self.cam = c
            self.goal = c.copy()
            return True
        if e.type == pygame.MOUSEBUTTONUP and self.drag is not None:
            if self.drag["mode"] == "rot" and self.drag["moved"] < 5 and mouse is not None:
                hit = self._pick(mouse)
                if hit is not None:
                    self._toggle_follow(hit)
            self.drag = None
            return True
        if e.type == pygame.MOUSEWHEEL and mouse is not None and self.view_rect.collidepoint(mouse):
            wy = getattr(e, "precise_y", e.y) or e.y
            g = self.goal.copy()
            g[2] = min(math.log(D_MAX), max(math.log(D_MIN), g[2] - 0.13 * wy))
            self.goal = g
            if self.drag is None:
                self.cam[2] = g[2] + (self.cam[2] - g[2]) * 0.35
            return True
        return False

    def _pick(self, mouse):
        best, bd = None, 1e9
        for n, sx, sy, r in self._proj:
            d = math.hypot(mouse[0] - sx, mouse[1] - sy)
            if d < max(14, r + 8) and d < bd:
                best, bd = n, d
        return best

    def _toggle_follow(self, n):
        if self.follow == n:
            self.follow = None
            return
        self.follow = n
        g = self.goal.copy()
        g[2] = min(g[2], math.log(14.0))
        self.goal = g

    # ------------------------------------------------------------------ palette / cached layers
    def _palette(self):
        if self._pal_key == T.name and self._pal is not None:
            return self._pal
        C = VIEWC[T.name]
        teams = [T.s("blue"), T.s("red")]
        trail = []
        for tc in teams:
            row = []
            for b in range(NB):
                fade = (b + 0.5) / NB
                row.append(mix(tc, C["haze"], 0.08 + 0.84 * fade ** 1.15))
            trail.append(row)
        shade = []
        for tc in teams:
            dark = mix(tc, (8, 12, 22), 0.50 if not T.dark else 0.42)
            lite = mix(tc, (255, 255, 255), 0.42 if not T.dark else 0.30)
            shade.append([mix(dark, lite, s) for s in np.linspace(0, 1, 16)])
        widths = [(4 if f < 0.12 else 3 if f < 0.35 else 2 if f < 0.7 else 1) for f in ((b + 0.5) / NB for b in range(NB))]
        self._pal = {"trail": trail, "shade": shade, "tw": widths, "team": teams,
                     "drop": [mix(tc, C["haze"], 0.55) for tc in teams],
                     "drop_lo": [mix(tc, C["gnd_near"], 0.82) for tc in teams],
                     "foot": [mix(tc, mix(C["haze"], T.warn, 0.15), 0.35) for tc in teams]}
        self._pal_key = T.name
        return self._pal

    def _box(self, B):
        x0, x1, y0, y1 = B.bbox
        m = 3.0
        return (math.floor(x0 - m), math.ceil(x1 + m), math.floor(y0 - m), math.ceil(y1 + m))

    def _background(self, V, B):
        key = (T.name, V.w, V.h, tuple(np.round(self.cam, 6)), B.key, id(B))
        if key == self._bg_key and self._bg is not None:
            return self._bg, self._ovl
        C = VIEWC[T.name]
        w, h = V.w, V.h
        bg = pygame.Surface((w, h))
        bg.blit(self._gradient(V), (0, 0))
        lim = B.limits
        R = lim.get("map_radius_km") or 40.0
        # ground grid (z = 0) inside the map circle, fading with distance (8 pre-mixed shades)
        step = 5.0 if V.d < 70 else 10.0
        P0, P1 = self._grid_segments(R, step)
        C0, C1, keep = clip_segments(V.cam(P0), V.cam(P1))
        if len(C0):
            S0, S1 = V.scr(C0).tolist(), V.scr(C1).tolist()
            dist = (np.linalg.norm(C0, axis=1) + np.linalg.norm(C1, axis=1)) / 2
            lvl = (np.clip((dist - V.d * 0.6) / (V.d * 2.2), 0, 1) * 8).astype(int).tolist()
            shades = [mix(C["grid"], C["gnd_far"], (k + 0.5) / 8) for k in range(8)]
            aaline = pygame.draw.aaline
            for s0, s1, k in zip(S0, S1, lvl):
                if k < 8:
                    aaline(bg, shades[k], s0, s1)
        # map circle (horizontal limit, dashed on the ground)
        th = np.linspace(0, 2 * math.pi, 145)
        ring = np.stack([R * np.cos(th), R * np.sin(th), np.zeros_like(th)], -1)
        C0, C1, keep = clip_segments(V.cam(ring[:-1]), V.cam(ring[1:]))
        circ_col = mix(T.warn, C["gnd_far"], 0.45)
        if len(C0):
            S0, S1 = V.scr(C0).tolist(), V.scr(C1).tolist()
            idx = np.nonzero(keep)[0]
            for s0, s1, i in zip(S0, S1, idx.tolist()):
                if i % 2 == 0:
                    pygame.draw.aaline(bg, circ_col, s0, s1, 2)
        self._map_label = None
        best = None
        for i in range(0, 144, 4):
            p = V.point(ring[i])
            if p and 40 < p[0] < w - 200 and 60 < p[1] < h - 70:
                if best is None or p[1] > best[1]:
                    best = p
        if best:
            self._map_label = best
        # altitude planes: floor below the camera goes into the background; the ceiling is an overlay when the camera
        # is above it (it is then in front of every aircraft), else background too
        box = self._box(B)
        ovl = None
        self._post = None
        self._draw_plane(bg, V, box, lim["floor_km"], C["floor"], "floor")
        if V.eye[2] < lim["ceiling_km"]:
            self._draw_plane(bg, V, box, lim["ceiling_km"], C["ceil"], "ceiling")
        else:
            ovl = pygame.Surface((w, h), pygame.SRCALPHA)
            self._draw_plane(ovl, V, box, lim["ceiling_km"], C["ceil"], "ceiling", overlay=True)
        self._draw_post(bg, V, box, lim)
        self._plane_anchor = {k: self._edge_anchor(V, box, lim[k + "_km"], k) for k in ("floor", "ceiling")}
        self._bg, self._ovl, self._bg_key = bg, ovl, key
        return bg, ovl

    def _gradient(self, V):
        """Sky / ground gradient by the elevation angle of each pixel row (cached: depends on the pitch only)."""
        key = (T.name, V.w, V.h, round(V.el, 4))
        g = getattr(self, "_grad", None)
        if g is not None and g[0] == key:
            return g[1]
        C = VIEWC[T.name]
        rows = np.arange(V.h) + 0.5
        ang = np.arctan((V.cy - rows) / V.focal) - V.el
        sky = smooth(ang / 0.55)[:, None]
        gnd = smooth(-ang / 0.45)[:, None]
        col_sky = np.array(C["sky_hor"]) * (1 - sky) + np.array(C["sky_top"]) * sky
        col_gnd = np.array(C["gnd_far"]) * (1 - gnd) + np.array(C["gnd_near"]) * gnd
        col = np.where((ang > 0)[:, None], col_sky, col_gnd)
        hb = np.exp(-(ang / 0.012) ** 2)[:, None]
        col = col * (1 - 0.6 * hb) + np.array(C["sky_hor"]) * 0.6 * hb
        strip = pygame.surfarray.make_surface(col[None, :, :].astype(np.uint8))
        surf = pygame.transform.scale(strip, (V.w, V.h))
        self._grad = (key, surf)
        return surf

    def _grid_segments(self, R, step, nsub=6):
        key = (R, step, nsub)
        g = getattr(self, "_grid", None)
        if g is not None and g[0] == key:
            return g[1], g[2]
        segs0, segs1 = [], []
        for k in np.arange(-math.floor(R / step), math.floor(R / step) + 1) * step:
            half = math.sqrt(max(0.0, R * R - k * k))
            if half <= 0:
                continue
            tt = np.linspace(-half, half, nsub + 1)
            a = np.stack([np.full(nsub + 1, k), tt, np.zeros(nsub + 1)], -1)
            b = np.stack([tt, np.full(nsub + 1, k), np.zeros(nsub + 1)], -1)
            for L in (a, b):
                segs0.append(L[:-1])
                segs1.append(L[1:])
        P0, P1 = np.concatenate(segs0), np.concatenate(segs1)
        self._grid = (key, P0, P1)
        return P0, P1

    def _draw_plane(self, surf, V, box, z, rgba, kind, overlay=False):
        """Translucent neutral sheet with an amber edge (solid floor, dashed ceiling)."""
        x0, x1, y0, y1 = box
        Pw = np.array([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], float)
        Cp = clip_poly_near(V.cam(Pw))
        if len(Cp) < 3:
            return
        S = V.scr(Cp)
        poly = clip_poly_rect(S.tolist(), -400, -400, V.w + 400, V.h + 400)
        if len(poly) < 3:
            return
        if overlay:
            pygame.draw.polygon(surf, rgba, poly)
        else:
            gfx.poly_alpha(surf, rgba, poly)
        edge_col = mix(T.warn, VIEWC[T.name]["haze"], 0.30 if kind == "floor" else 0.38)
        n = len(Pw)
        sub = 1 if kind == "floor" else 24
        A = np.concatenate([np.linspace(Pw[i], Pw[(i + 1) % n], sub + 1)[:-1] for i in range(n)])
        Bq = np.concatenate([np.linspace(Pw[i], Pw[(i + 1) % n], sub + 1)[1:] for i in range(n)])
        C0, C1, keep = clip_segments(V.cam(A), V.cam(Bq))
        if len(C0):
            S0, S1 = V.scr(C0).tolist(), V.scr(C1).tolist()
            idx = np.nonzero(keep)[0].tolist()
            col = (*edge_col, 230) if overlay else edge_col
            wd = 2 if kind == "floor" else 1
            for s0, s1, j in zip(S0, S1, idx):
                if sub > 1 and j % 2:
                    continue
                pygame.draw.aaline(surf, col, s0, s1, wd)

    def _draw_post(self, surf, V, box, lim):
        """Vertical altitude gauge (ground -> ceiling) at the left-most visible corner of the limit box."""
        x0, x1, y0, y1 = box
        cands = []
        for cx, cy in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
            pf = V.point((cx, cy, lim["floor_km"]))
            pc = V.point((cx, cy, lim["ceiling_km"]))
            if not (pf and pc) or math.hypot(pf[0] - pc[0], pf[1] - pc[1]) < 70:
                continue
            if all(200 < p[0] < V.w - 240 and 110 < p[1] < V.h - 130 for p in (pf, pc)):
                cands.append((pf[0] - 0.25 * pf[1], cx, cy, pf, pc))
        if not cands:
            return
        _, cx, cy, pf, pc = min(cands)
        p0 = V.point((cx, cy, 0.0))
        col = mix(T.warn, VIEWC[T.name]["haze"], 0.2)
        faint = mix(T.muted, VIEWC[T.name]["haze"], 0.45)
        if p0:
            pygame.draw.aaline(surf, faint, p0, pf, 1)
        pygame.draw.aaline(surf, col, pf, pc, 2)
        for zk in (5.0, 7.5):
            p = V.point((cx, cy, zk))
            if p:
                pygame.draw.aaline(surf, col, (p[0] - 4, p[1]), (p[0] + 4, p[1]), 1)
        self._post = {"floor": pf, "ceiling": pc, "ground": p0}

    def _edge_anchor(self, V, box, z, kind):
        """A visible point on the plane's edge for its label (floor: low on screen, ceiling: high), or None."""
        if self._post:
            return self._post[kind]
        x0, x1, y0, y1 = box
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        best, bs = None, -1e18
        for i in range(4):
            (ax, ay), (bx, by) = corners[i], corners[(i + 1) % 4]
            for u in np.linspace(0.06, 0.94, 23):
                p = V.point((ax + (bx - ax) * u, ay + (by - ay) * u, z))
                if not p or not (200 < p[0] < V.w - 200 and 110 < p[1] < V.h - 130):
                    continue
                s = -p[0] * 0.6 + (p[1] if kind == "floor" else -p[1])
                if s > bs:
                    best, bs = p, s
        return best

    def _corner_mask(self, r):
        """Anti-aliased quarter-disc alpha mask (white, coverage in alpha) for the top-left corner of the view."""
        key = r
        m = self._corner.get(key)
        if m is not None:
            return m
        s = 4
        big = pygame.Surface((r * s, r * s), pygame.SRCALPHA)
        big.fill((255, 255, 255, 0))
        pygame.draw.circle(big, (255, 255, 255, 255), (r * s, r * s), r * s)   # same arc as gfx.rrect's inner fill
        m = pygame.transform.smoothscale(big, (r, r))
        self._corner[key] = m
        return m

    def _blit_rounded(self, surf, vs, view, r):
        """Blit the rendered view so that its two top corners follow the card's rounded inner edge."""
        w, h = view.size
        surf.blit(vs, (view.x + r, view.y), pygame.Rect(r, 0, w - 2 * r, r))
        surf.blit(vs, (view.x, view.y + r), pygame.Rect(0, r, w, h - r))
        mask = self._corner_mask(r)
        for flip, sx in ((False, 0), (True, w - r)):
            sub = pygame.Surface((r, r), pygame.SRCALPHA)
            sub.blit(vs, (0, 0), pygame.Rect(sx, 0, r, r))
            sub.blit(pygame.transform.flip(mask, True, False) if flip else mask, (0, 0),
                     special_flags=pygame.BLEND_RGBA_MULT)
            surf.blit(sub, (view.x + sx, view.y))

    # ------------------------------------------------------------------ drawing
    def draw_static(self, surf, area):
        B = self.B
        vp = pygame.Rect(area.x, area.y, area.w - SIDE_W - GAP, area.h)
        side = pygame.Rect(vp.right + GAP, area.y, SIDE_W, area.h)
        gfx.card(surf, vp, RADIUS)
        view = pygame.Rect(vp.x + 1, vp.y + 1, vp.w - 2, vp.h - 2 - TRANS_H)
        self.view_rect = view
        self._layout_strip(vp, view)
        if self._vs is None or self._vs.get_size() != view.size:
            self._vs = pygame.Surface(view.size)
        V = View(self.cam, view.w, view.h)
        self._render(self._vs, V, B, view)
        self._blit_rounded(surf, self._vs, view, RADIUS - 1)
        pygame.draw.line(surf, T.border, (vp.x + 1, view.bottom), (vp.right - 2, view.bottom), 1)
        self._draw_side(surf, side)
        # event ticks on the timeline: hover for what happened
        for (tx, ty, e) in self._ticks:
            self.hits.rect(pygame.Rect(int(tx) - 7, int(ty) - 22, 14, 26), self._event_tip(e))

    def _layout_strip(self, vp, view):
        strip = pygame.Rect(vp.x, view.bottom + 1, vp.w, vp.bottom - view.bottom - 1)
        key = (strip.topleft, strip.size, len(self.speed.options))
        self.strip = strip
        cy = strip.centery
        self.play_rect = pygame.Rect(0, 0, 46, 46)
        self.play_rect.center = (strip.x + 46, cy)
        if key != self._strip_key:
            sw = sum(twidth(lab, self.speed.size, "medium") + 34 for _, lab in self.speed.options) + 8
            self.speed._placed = False
            self.speed.layout(strip.right - 26 - sw, cy - Segmented.H // 2)
            self._strip_key = key
        B = self.B
        tail = f"/ {mmss(B.t_end)}" + (f" · 결정 {len(B.decision_t)}/{len(B.decision_t)}" if len(B.decision_t) else "")
        x0 = max(strip.x + 214, self.play_rect.right + 18 + text.width(tail, 12, "medium", tabular=True) + 30)
        x1 = self.speed.box.x - 30
        self.scrub.layout(pygame.Rect(x0, cy - 10, max(40, x1 - x0), 20))
        B = self.B
        self._ticks = [(self.scrub.tx(e["t"]), cy, e) for e in B.key_events]

    def _render(self, vs, V, B, view):
        pal = self._palette()
        bg, ovl = self._background(V, B)
        vs.blit(bg, (0, 0))
        st = B.state(self.t)
        t = self.t
        N = B.N
        pos, M, alive = st["pos"], st["M"], st["alive"]
        floor = B.limits["floor_km"]
        unit = GLYPH_PX * V.d / (1.1 * V.focal)
        size = np.array([unit * (0.85 if B.type[n] == "A-4" else 1.0) for n in range(N)])
        Cac = V.cam(pos)
        on = alive & (Cac[:, 2] > NEAR + size)
        depths, kinds, refs = [], [], []
        # ---------------------------------------------------------------- under the floor: ground shadow + drop
        for n in np.nonzero(on)[0]:
            pf = V.point((pos[n, 0], pos[n, 1], floor))
            pg = V.point((pos[n, 0], pos[n, 1], 0.0))
            if pf and pg:
                pygame.draw.aaline(vs, pal["drop_lo"][B.team[n]], pf, pg)
                pygame.draw.aacircle(vs, pal["drop_lo"][B.team[n]], pg, 2.5)
        # ---------------------------------------------------------------- trails (fading, aligned vertices)
        stp = max(1, int(round(TRAIL_STEP_S / B.dt)))
        i_now = st["i"]
        seg0, seg1, sage, steam = [], [], [], []
        for n in range(N):
            di = int(B.death_i[n])
            i_hi = min(i_now, di)
            i_lo = max(0, int(math.ceil((t - TRAIL_S - B.t[0]) / B.dt)))
            if i_hi < i_lo:
                continue
            a0 = ((i_lo + stp - 1) // stp) * stp
            idx = np.arange(a0, i_hi + 1, stp)
            if idx.size == 0 or idx[-1] != i_hi:
                idx = np.append(idx, i_hi)
            pts = B.pos[n, idx]
            ages = t - B.t[idx]
            if alive[n]:
                head = pos[n] - M[n][:, 1] * size[n] * 0.45
                pts = np.vstack([pts, head[None]])
                ages = np.append(ages, 0.0)
            if len(pts) < 2:
                continue
            seg0.append(pts[:-1])
            seg1.append(pts[1:])
            sage.append((ages[:-1] + ages[1:]) / 2)
            steam.append(np.full(len(pts) - 1, B.team[n]))
        tr_s0 = tr_s1 = tr_c = tr_w = None
        if seg0:
            P0, P1 = np.concatenate(seg0), np.concatenate(seg1)
            age = np.concatenate(sage)
            tm = np.concatenate(steam)
            vis = age < TRAIL_S
            P0, P1, age, tm = P0[vis], P1[vis], age[vis], tm[vis]
            C0, C1, keep = clip_segments(V.cam(P0), V.cam(P1))
            age, tm = age[keep], tm[keep]
            if len(C0):
                b = np.clip((age / TRAIL_S * NB).astype(int), 0, NB - 1)
                tr_s0, tr_s1 = V.scr(C0).tolist(), V.scr(C1).tolist()
                tr_c = [pal["trail"][k][j] for k, j in zip(tm.tolist(), b.tolist())]
                tr_w = [pal["tw"][j] for j in b.tolist()]
                depths.append((C0[:, 2] + C1[:, 2]) / 2)
                kinds.append(np.zeros(len(C0), np.int8))
                refs.append(np.arange(len(C0)))
        # ---------------------------------------------------------------- drop lines (aircraft -> floor)
        drops = []
        for n in np.nonzero(on)[0]:
            pa = V.point(pos[n])
            pf = V.point((pos[n, 0], pos[n, 1], floor))
            if pa and pf:
                drops.append((pa, pf, B.team[n]))
                depths.append(np.array([Cac[n, 2] + size[n] * 0.6]))
                kinds.append(np.array([2], np.int8))
                refs.append(np.array([len(drops) - 1]))
        # ---------------------------------------------------------------- aircraft triangles
        tri_pts, tri_col = [], []
        A = np.nonzero(on)[0]
        self._proj = []
        ac_screen = {}
        if len(A):
            W = pos[A][:, None, :] + size[A][:, None, None] * np.einsum("nij,vj->nvi", M[A], _V)
            Cw = V.cam(W)
            Sw = V.scr(Cw)
            fa = W[:, _F]
            nrm = np.cross(fa[:, :, 1] - fa[:, :, 0], fa[:, :, 2] - fa[:, :, 0])
            nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-12)
            cen = fa.mean(axis=2)
            facing = np.einsum("nfi,nfi->nf", nrm, V.eye - cen) > 0
            nrm = np.where(facing[..., None], nrm, -nrm)
            vis = facing | _TWO_SIDED[None, :]
            zf = Cw[:, _F, 2]
            vis &= zf.min(-1) > NEAR
            lam = 0.5 + 0.5 * (nrm @ LIGHT)
            si = np.clip((lam * 15.99).astype(int), 0, 15)
            fd = zf.mean(-1)
            spts = Sw[:, _F]
            for ai, n in enumerate(A.tolist()):
                tm = B.team[n]
                for f in np.nonzero(vis[ai])[0].tolist():
                    tri_pts.append(spts[ai, f].tolist())
                    tri_col.append(pal["shade"][tm][si[ai, f]])
                cnt = int(vis[ai].sum())
                if cnt:
                    depths.append(fd[ai][vis[ai]])
                    kinds.append(np.ones(cnt, np.int8))
                    refs.append(np.arange(len(tri_pts) - cnt, len(tri_pts)))
                sc = Sw[ai]
                cx, cy = float(np.mean(sc[:, 0])), float(np.mean(sc[:, 1]))
                rad = float(max(8.0, 0.5 * max(np.ptp(sc[:, 0]), np.ptp(sc[:, 1]))))
                ac_screen[n] = (cx, cy, rad)
                if -20 < cx < V.w + 20 and -20 < cy < V.h + 20:
                    self._proj.append((n, view.x + cx, view.y + cy, rad))
        # ---------------------------------------------------------------- cannon cones (translucent, real size)
        cones = []
        for n in np.nonzero(on & st["firing"])[0]:
            nose = M[n][:, 1]
            rgt, upv = M[n][:, 0], M[n][:, 2]
            apex = pos[n] + nose * size[n] * 0.6
            base_c = pos[n] + nose * CONE_KM
            rad = CONE_KM * math.tan(CONE_HALF)
            th = np.linspace(0, 2 * math.pi, 18, endpoint=False)
            ring = base_c + rad * (np.cos(th)[:, None] * rgt + np.sin(th)[:, None] * upv)
            Pc = np.vstack([apex[None], ring])
            Cc = V.cam(Pc)
            if (Cc[:, 2] <= NEAR).any():
                continue
            Sc = V.scr(Cc)
            hp = hull(Sc.tolist())
            if len(hp) < 3:
                continue
            cones.append((hp, B.team[n], Sc[0].tolist(), V.scr(V.cam(base_c[None]))[0].tolist()))
            depths.append(np.array([float(V.cam((apex + base_c) / 2)[2])]))
            kinds.append(np.array([3], np.int8))
            refs.append(np.array([len(cones) - 1]))
        # ---------------------------------------------------------------- events: burst (3 s), then a marker
        sprites = []
        for e in B.key_events:
            if e["t"] > t:
                break
            k = e["ac"]
            P = B.pos[k, min(int(B.death_i[k]), B.T - 1)] if B.death_i[k] < B.T else B.pos[k, e["i"]]
            Cp = V.cam(P)
            if Cp[2] <= NEAR:
                continue
            sp = V.scr(Cp).tolist()
            sprites.append((sp, e, t - e["t"]))
            depths.append(np.array([float(Cp[2])]))
            kinds.append(np.array([4], np.int8))
            refs.append(np.array([len(sprites) - 1]))
        # ---------------------------------------------------------------- painter's algorithm
        if depths:
            dep = np.concatenate(depths)
            kin = np.concatenate(kinds)
            ref = np.concatenate(refs)
            order = np.argsort(-dep, kind="stable").tolist()
            kin, ref = kin.tolist(), ref.tolist()
            aaline, polygon, aalines = pygame.draw.aaline, pygame.draw.polygon, pygame.draw.aalines
            for o in order:
                kd = kin[o]
                r = ref[o]
                if kd == 0:
                    aaline(vs, tr_c[r], tr_s0[r], tr_s1[r], tr_w[r])
                elif kd == 1:
                    pts = tri_pts[r]
                    col = tri_col[r]
                    polygon(vs, col, pts)
                    aalines(vs, col, True, pts)
                elif kd == 2:
                    pa, pf, tm = drops[r]
                    aaline(vs, pal["drop"][tm], pa, pf)
                    pygame.draw.aacircle(vs, pal["foot"][tm], pf, 3)
                elif kd == 3:
                    self._draw_cone(vs, cones[r], pal)
                else:
                    self._draw_sprite(vs, sprites[r], B)
        if ovl is not None:
            vs.blit(ovl, (0, 0))
        # ---------------------------------------------------------------- labels, hits, HUD
        self._labels(vs, V, B, st, ac_screen, sprites, view)
        self._hud(vs, V, B, st)

    def _draw_cone(self, vs, cone, pal):
        hp, tm, apex, base = cone
        col = pal["team"][tm]
        gfx.poly_alpha(vs, (*col, 52 if not T.dark else 62), hp)
        edge = mix(col, VIEWC[T.name]["haze"], 0.35)
        pygame.draw.aalines(vs, edge, True, hp)
        pygame.draw.aaline(vs, mix(col, (255, 255, 255), 0.25), apex, base, 1)

    def _draw_sprite(self, vs, sp, B):
        (x, y), e, age = sp
        kill = e["type"] == "kill"
        col = (T.s("red") if B.team[e["ac"]] == 1 else T.s("blue")) if kill else T.warn
        if age < 3.0:
            u = age / 3.0
            ease = 1 - (1 - u) ** 3
            rr = 10 + 62 * ease
            gfx.circle_alpha(vs, (*col, int(120 * (1 - u) ** 1.5)), (x, y), rr * 0.55)
            pygame.draw.aacircle(vs, mix(col, VIEWC[T.name]["haze"], u * 0.8), (x, y), rr, max(1, int(4 * (1 - u)) + 1))
            if u < 0.35:
                gfx.circle_alpha(vs, (255, 255, 255, int(200 * (1 - u / 0.35))), (x, y), 7)
        mk = mix(col, T.muted, 0.35) if kill else col
        s = 6
        pygame.draw.aaline(vs, mk, (x - s, y - s), (x + s, y + s), 3)
        pygame.draw.aaline(vs, mk, (x - s, y + s), (x + s, y - s), 3)

    # ------------------------------------------------------------------ labels with collision avoidance
    def _labels(self, vs, V, B, st, ac_screen, sprites, view):
        items = []
        many = B.N > 8
        for n, (cx, cy, rad) in ac_screen.items():
            if not (0 <= cx <= V.w and 0 <= cy <= V.h):
                continue
            opt = int(st["option"][n])
            sh = st["shield"][n] if st["shield"] is not None else 0
            lab = B.ids[n]
            fill = T.s("blue") if B.team[n] == 0 else T.s("red")
            if sh and sh > 0:
                lab += " · 실드"
                fill = T.s("shield")
            elif opt >= 0 and (not many or self.follow == n):
                lab += " · " + RD.OPT_KO[opt]
            items.append({"anchor": (cx, cy), "r": rad, "text": lab, "fill": fill, "ink": T.on(fill), "size": 13 if not many else 12,
                          "prio": 0 if self.follow == n else 1, "n": n})
        for (x, y), e, age in sprites:
            k = e["ac"]
            if e["type"] == "kill":
                lab = f"{B.ids[k]} 격추"
            else:
                lab = f"{B.ids[k]} 추락 · {RD.CAUSE_KO.get(e.get('cause'), e.get('cause') or '')}"
            items.append({"anchor": (x, y), "r": 8, "text": lab, "fill": T.card, "ink": T.ink2, "size": 12,
                          "prio": 2, "border": True, "ev": e})
        placed = [r.copy() for r in self._hud_rects(V)]
        self._label_rects = []
        obstacles = [pygame.Rect(int(cx - rad * 0.8), int(cy - rad * 0.8), int(rad * 1.6), int(rad * 1.6))
                     for (cx, cy, rad) in ac_screen.values()]
        bounds = pygame.Rect(8, 8, V.w - 16, V.h - 16)
        for it in sorted(items, key=lambda i: i["prio"]):
            tw = twidth(it["text"], it["size"], "semibold")
            w, h = tw + 18, 22 if it["size"] <= 12 else 24
            ax, ay = it["anchor"]
            r = it["r"]
            cands = [(ax + r + 6, ay - r - h + 4), (ax - r - 6 - w, ay - r - h + 4), (ax + r + 6, ay + r - 4),
                     (ax - r - 6 - w, ay + r - 4), (ax - w / 2, ay - r - h - 8), (ax - w / 2, ay + r + 8),
                     (ax + r + 26, ay - h / 2), (ax - r - 26 - w, ay - h / 2), (ax + r + 18, ay - r - h - 22),
                     (ax - r - 18 - w, ay + r + 22)]
            best, bc = None, 1e18
            for ci, (x, y) in enumerate(cands):
                rc = pygame.Rect(int(x), int(y), int(w), int(h))
                cost = ci * 1.0
                for q in placed:
                    if rc.colliderect(q):
                        ov = rc.clip(q)
                        cost += 400 + ov.w * ov.h
                for q in obstacles:
                    if rc.colliderect(q):
                        cost += 60
                if not bounds.contains(rc):
                    cost += 300
                if cost < bc:
                    best, bc = rc, cost
            rc = best
            placed.append(rc.inflate(4, 4))
            self._label_rects.append(rc.inflate(6, 6))
            near = (max(rc.left, min(ax, rc.right)), max(rc.top, min(ay, rc.bottom)))
            if math.hypot(near[0] - ax, near[1] - ay) > r + 10:
                pygame.draw.aaline(vs, mix(it["fill"] if not it.get("border") else T.muted, VIEWC[T.name]["haze"], 0.3),
                                   (ax, ay), near)
            if it.get("border"):
                gfx.rrect(vs, T.border, rc, h // 2)
                gfx.rrect(vs, it["fill"], rc.inflate(-2, -2), h // 2 - 1)
            else:
                gfx.rrect(vs, it["fill"], rc, h // 2)
            text.draw(vs, it["text"], rc.center, it["size"], it["ink"], "semibold", anchor="center")
            if "n" in it:
                n = it["n"]
                cx, cy, rad = ac_screen[n]
                if self.drag is None:
                    self.hits.circle((view.x + cx, view.y + cy), rad, self._ac_tip(n, st))
            elif "ev" in it:
                e = it["ev"]
                self.hits.rect(rc.move(view.x, view.y), self._event_tip(e))

    def _ac_tip(self, n, st):
        B = self.B
        team = "청군" if B.team[n] == 0 else "적군"
        ctrl = "지휘관" if (B.team[n] == 0 and B.meta.get("mode") == "hier") else (
            "스크립트" if B.meta.get("mode") == "hier" else ("평면 정책" if B.meta.get("mode") == "flat" else "기술"))
        if B.synthetic:
            ctrl = "합성"
        col = T.s("blue") if B.team[n] == 0 else T.s("red")
        rows = [(f"{fmt(float(st['pos'][n, 2]), 2)} km", "고도", col, "dot")]
        if st["tas"] is not None and np.isfinite(st["tas"][n]):
            v = float(st["tas"][n])
            extra = f" (마하 {fmt(float(st['mach'][n]), 2)})" if st["mach"] is not None and np.isfinite(st["mach"][n]) else ""
            rows.append((f"{fmt(v * 3.6, 0)} km/h", "진대기속도" + extra, None))
        opt = int(st["option"][n])
        if opt >= 0:
            rows.append((RD.OPT_KO[opt], f"현재 기술 ({ctrl})", None))
        if st["g"] is not None and np.isfinite(st["g"][n]):
            rows.append((f"{fmt(float(st['g'][n]), 1)} g", "수직 하중", None))
        if st["ammo"] is not None and st["ammo"][n] >= 0:
            rows.append((f"{int(st['ammo'][n])} / 10", "남은 사격 횟수", None))
        note = "기관포 사격 중 (원뿔: 8°, 3.5 km)" if bool(st["firing"][n]) else None
        if B.synthetic:
            note = "합성 궤적 · 실제 전투 아님"
        return tip(f"{B.ids[n]} · {B.type[n]} · {team}", rows, note)

    def _event_tip(self, e):
        B = self.B
        k = e["ac"]
        if e["type"] == "kill":
            sh = e.get("shooter")
            title = f"{mmss(e['t'])} · {B.ids[k]} 격추"
            rows = [(B.ids[sh] if sh is not None else "–", "사격한 기체", T.s("blue") if sh is not None and B.team[sh] == 0 else T.s("red"), "dot"),
                    (f"{fmt(float(B.pos[k, min(e['i'], B.T - 1), 2]), 2)} km", "격추 고도", None)]
            note = "기관포 명중 (HHMARL CannonSim)"
        else:
            cause = e.get("cause")
            title = f"{mmss(e['t'])} · {B.ids[k]} 추락"
            rows = [(RD.CAUSE_KO.get(cause, cause or "–"), "원인", T.warn, "dot"),
                    (f"{fmt(float(e.get('alt_km', B.pos[k, min(e['i'], B.T - 1), 2])), 2)} km", "당시 고도", None)]
            note = "HHMARL 종료 규칙 (지면 충돌이 아님: 고도 2.5–10 km, 중심에서 40 km 밖이면 제거)"
        if B.synthetic:
            note = "합성 궤적 · 실제 전투 아님"
        return tip(title, rows, note)

    # ------------------------------------------------------------------ HUD inside the viewport
    def _hud_rects(self, V):
        """Screen areas the HUD owns (badge + counts, compass + scale, hint, follow chip): labels keep out."""
        rects = [pygame.Rect(0, 0, 470 if (self.B is not None and self.B.synthetic) else 400, 86),
                 pygame.Rect(0, V.h - 118, 330, 118), pygame.Rect(V.w - 600, V.h - 34, 600, 34)]
        if self.follow is not None:
            rects.append(pygame.Rect(V.w - 340, 0, 340, 56))
        return rects

    def _hud(self, vs, V, B, st):
        C = VIEWC[T.name]
        # data badge
        x, y = 18, 16
        if B.synthetic:
            fill = T.warn
            lab = SYNTH_BADGE
            w = twidth(lab, 15, "bold") + 36
            r = pygame.Rect(x, y, w, 34)
            gfx.rrect(vs, fill, r, 17)
            text.draw(vs, lab, r.center, 15, T.on(fill), "bold", anchor="center")
        else:
            lab = "실제 JSBSim 전투 · Windows 재시뮬레이션"
            w = twidth(lab, 14, "semibold") + 40
            r = pygame.Rect(x, y, w, 32)
            gfx.rrect(vs, T.border, r, 16)
            gfx.rrect(vs, T.card, r.inflate(-2, -2), 15)
            gfx.dot(vs, T.good, (r.x + 17, r.centery), 4.5)
            text.draw(vs, lab, (r.x + 28, r.centery), 14, T.ink2, "semibold", anchor="midleft")
        # alive counts
        al = st["alive"]
        nb, nr = int(np.sum(al & (B.team == 0))), int(np.sum(al & (B.team == 1)))
        tb, trr = int(np.sum(B.team == 0)), int(np.sum(B.team == 1))
        yy = r.bottom + 12
        gfx.dot(vs, T.s("blue"), (x + 7, yy + 9), 5)
        rr = text.draw(vs, f"청군 {nb}/{tb}", (x + 18, yy), 15, T.ink, "semibold", tabular=True)
        gfx.dot(vs, T.s("red"), (rr.right + 20, yy + 9), 5)
        text.draw(vs, f"적군 {nr}/{trr}", (rr.right + 31, yy), 15, T.ink, "semibold", tabular=True)
        # follow chip
        if self.follow is not None:
            n = self.follow
            lab = f"추적 중 · {B.ids[n]}   R 또는 다시 클릭하면 해제"
            w = twidth(lab, 13, "semibold") + 28
            rc = pygame.Rect(V.w - w - 18, 16, w, 30)
            fill = T.s("blue") if B.team[n] == 0 else T.s("red")
            gfx.rrect(vs, fill, rc, 15)
            text.draw(vs, lab, rc.center, 13, T.on(fill), "semibold", anchor="center")
        # limit labels: on the plane edges when visible, else a small legend above the compass
        labs = (("ceiling", f"고도 상한 {fmt(B.limits['ceiling_km'], 0)} km"),
                ("floor", f"고도 하한 {fmt(B.limits['floor_km'], 1)} km"))
        missing = []
        pill_fill = mix(T.warn, C["haze"], 0.86 if not T.dark else 0.80)
        pill_ink = mix(T.warn, T.ink, 0.30 if not T.dark else 0.0)
        used = list(getattr(self, "_label_rects", []))
        for kind, txt in labs:
            p = self._plane_anchor.get(kind)
            if not p:
                missing.append((kind, txt))
                continue
            tw = twidth(txt, 13, "semibold") + 18
            best = None
            for dx, dy in ((-tw - 10, -12), (10, -12), (-tw - 10, -40), (10, 16), (-tw // 2, 14), (-tw // 2, -38)):
                rc = pygame.Rect(int(p[0]) + dx, int(p[1]) + dy, tw, 24)
                if rc.left < 8 or rc.right > V.w - 8 or any(rc.colliderect(q) for q in used + self._hud_rects(V)):
                    continue
                best = rc
                break
            if best is None:
                missing.append((kind, txt))
                continue
            used.append(best.inflate(6, 6))
            gfx.rrect(vs, pill_fill, best, 12)
            text.draw(vs, txt, best.center, 13, pill_ink, "semibold", anchor="center")
        if missing:
            ly = V.h - 104
            for kind, txt in missing:
                col = mix(T.warn, C["haze"], 0.25)
                if kind == "floor":
                    pygame.draw.line(vs, col, (20, ly), (40, ly), 2)
                else:
                    for xx in (20, 28, 36):
                        pygame.draw.line(vs, col, (xx, ly), (xx + 4, ly), 1)
                text.draw(vs, txt, (48, ly), 12, pill_ink, "semibold", anchor="midleft")
                ly -= 20
        ml = getattr(self, "_map_label", None)
        if ml:
            txt = f"맵 경계 {fmt(B.limits.get('map_radius_km') or 40, 0)} km"
            tw = twidth(txt, 12, "semibold")
            for dx, dy in ((8, -20), (-tw - 8, -20), (8, 6), (-tw - 8, 6)):
                rc = pygame.Rect(int(ml[0]) + dx, int(ml[1]) + dy, tw, 16)
                if rc.left > 8 and rc.right < V.w - 8 and not any(rc.colliderect(q) for q in used + self._hud_rects(V)):
                    text.draw(vs, txt, rc.topleft, 12, mix(T.warn, C["haze"], 0.25), "semibold")
                    break
        # compass + scale (bottom-left)
        cx, cy = 42, V.h - 44
        gfx.dot(vs, mix(T.card, C["haze"], 0.3), (cx, cy), 23)
        pygame.draw.aacircle(vs, T.border, (cx, cy), 23, 1)
        p0 = V.point(V.target)
        p1 = V.point(V.target + np.array([0.0, 2.0, 0.0]))
        if p0 and p1:
            ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        else:
            ang = -math.pi / 2
        tipp = (cx + math.cos(ang) * 15, cy + math.sin(ang) * 15)
        tail = (cx - math.cos(ang) * 11, cy - math.sin(ang) * 11)
        gfx.line(vs, T.muted, tail, (cx, cy), 2)
        gfx.arrow(vs, T.s("red") if not T.dark else (240, 100, 100), (cx, cy), tipp, 3, 9)
        text.draw(vs, "N", (cx + math.cos(ang) * 33, cy + math.sin(ang) * 33), 13, T.ink, "bold", anchor="center")
        kmpx = V.d / V.focal
        best = None
        for km in (0.5, 1, 2, 5, 10, 20, 50):
            px = km / kmpx
            if 50 <= px <= 150:
                best = (km, px)
                break
        if best is None:
            km = 5.0
            best = (km, km / kmpx)
        km, px = best
        sx, sy = 84, V.h - 34
        px = min(px, 200)
        pygame.draw.line(vs, T.ink2, (sx, sy), (sx + px, sy), 2)
        pygame.draw.line(vs, T.ink2, (sx, sy - 5), (sx, sy + 5), 2)
        pygame.draw.line(vs, T.ink2, (sx + px, sy - 5), (sx + px, sy + 5), 2)
        text.draw(vs, f"{fmt(km, 0 if km >= 1 else 1)} km (중심 거리 기준)", (sx, sy - 22), 12, T.muted, "medium")
        # interaction hint (bottom-right)
        hint = "Space 재생 · 끌기 회전 · 오른쪽 끌기 이동 · 휠 확대 · 더블클릭/R 초기화 · 기체 클릭 추적"
        text.draw(vs, hint, (V.w - 18, V.h - 16), 12, T.muted if not T.dark else T.faint, "medium", anchor="bottomright")

    # ------------------------------------------------------------------ side panel
    def _draw_side(self, surf, r):
        B = self.B
        m = B.meta
        gfx.card(surf, r, RADIUS)
        x = r.x + 26
        w = r.w - 52
        y = r.y + 22
        fam = m.get("family") or ("합성" if B.synthetic else "전투")
        famc = {"MA-SPO": T.s("spo"), "MA-PPO": T.s("ppo"), "FC-SPO": T.s("fc"), "D1b": T.s("d1b"),
                "MA-SPO+shield": T.s("shield"), "skill duel": T.s("base")}.get(fam, T.warn if B.synthetic else T.muted)
        fw = twidth(fam, 13, "bold") + 20
        pr = pygame.Rect(x, y, fw, 24)
        gfx.rrect(surf, famc, pr, 12)
        text.draw(surf, fam, pr.center, 13, T.on(famc), "bold", anchor="center")
        npt = m.get("n_per_team")
        size_lab = f"{npt}대{npt}" if npt else ""
        text.draw(surf, size_lab, (pr.right + 10, pr.centery), 14, T.muted, "semibold", anchor="midleft")
        y = pr.bottom + 10
        text.draw(surf, B.label, (x, y), 22, T.ink, "bold")
        y += 34
        desc = B.title if not B.synthetic else "유도 점질량 모델로 만든 3대3 합성 궤적. 화면 구성 확인용이며 어떤 결과도 아니다."
        y += draw_wrapped(surf, desc, (x, y), 13, T.muted, w, line_h=19, max_lines=2) + 8
        # who flies the blue side, and where the numbers come from
        mode = m.get("mode")
        pol = m.get("policy")
        if B.synthetic:
            meta = [("조종", "원형 궤적 애니메이션"), ("파일", "없음 · replay_data.synthetic()")]
        else:
            who = {"hier": "지휘관", "flat": "평면 정책", "duel": "기술"}.get(mode, "정책")
            if mode == "duel" and m.get("opponent_policy"):
                pol = f"{pol} 대 {m['opponent_policy']}"
            seed = m.get("seed")
            meta = [(who, pol or "–"),
                    ("파일", f"{B.key}.json" + (f" · 평가 시드 {seed}" if seed is not None else ""))]
        for k, v in meta:
            text.draw(surf, k, (x, y), 13, T.muted, "semibold")
            vv = v
            while twidth(vv, 13, "medium") > w - 52 and len(vv) > 4:
                vv = vv[:-2]
            if vv != v:
                vv = vv.rstrip() + "…"
            text.draw(surf, vv, (x + 52, y), 13, T.ink2, "medium")
            y += 21
        y += 8
        # result
        if not B.synthetic and m.get("outcome"):
            oc = m["outcome"]
            ocol = T.good if oc == "win" else (T.bad if oc == "loss" else T.ink2)
            rr = text.draw(surf, RD.OUTCOME_KO.get(oc, oc), (x, y), 17, ocol, "bold")
            steps = m.get("steps")
            unit = "결정" if m.get("mode") == "hier" else "스텝"
            sub = f"{fmt(float(m.get('t_end_s') or B.t_end), 1)} s" + (f" · {unit} {steps}회" if steps else "")
            text.draw(surf, sub, (rr.right + 10, rr.centery + 1), 13, T.muted, anchor="midleft", tabular=True)
            y = rr.bottom + 6
            if m.get("opp_dead") is not None:
                loss = (f"적 손실 {m['opp_dead']} (격추 {m['opp_shot']} · 추락 {m['opp_crash']})   "
                        f"아군 손실 {m['own_dead']} (격추 {m['own_shot']} · 추락 {m['own_crash']})")
                y += draw_wrapped(surf, loss, (x, y), 13, T.ink2, w, line_h=19) + 6
            v = m.get("validation")
            if v and v.get("server_record") is not None:
                ok = bool(v.get("match"))
                d = v.get("diff") or {}
                st = d.get("steps")
                if ok:
                    msg = "같은 시드의 서버 Table I 기록과 결과·손실 수 일치"
                    if st:
                        unit = "결정" if m.get("mode") == "hier" else "스텝"
                        msg += f" (길이는 {st[0]} 대 {st[1]} {unit}으로 다름)"
                else:
                    msg = "같은 시드의 서버 기록과 세부가 다름 (Windows 재시뮬레이션은 같은 종류의 다른 전투일 수 있음)"
                col = T.good if ok else T.warn
                gfx.dot(surf, col, (x + 6, y + 10), 6)
                if ok:
                    gfx.icon_check(surf, (255, 255, 255), (x + 6, y + 10), 6, 2)
                else:
                    text.draw(surf, "!", (x + 6, y + 10), 11, (255, 255, 255), "bold", anchor="center")
                y += draw_wrapped(surf, msg, (x + 20, y + 1), 13, T.muted, w - 20, line_h=19) + 6
            elif v is None or (v and v.get("server_record") is None):
                text.draw(surf, "서버 쪽 회차별 기록 없음 (비교 불가)", (x, y), 13, T.faint if not T.dark else T.muted)
                y += 24
        else:
            gfx.dot(surf, T.warn, (x + 6, y + 10), 6)
            text.draw(surf, "!", (x + 6, y + 10), 11, (255, 255, 255), "bold", anchor="center")
            y += draw_wrapped(surf, "결과 없음: 시드 고정 합성 데이터 (replays/data에 파일이 생기면 자동 교체)",
                                   (x + 20, y + 1), 13, T.muted, w - 20, line_h=19) + 6
        y += 6
        pygame.draw.line(surf, T.grid, (x, y), (r.right - 26, y), 1)
        y += 14
        # aircraft list
        st = B.state(self.t)
        text.draw(surf, "기체", (x, y), 15, T.ink, "semibold")
        text.draw(surf, "클릭하면 카메라가 따라감", (r.right - 26, y + 2), 12, T.faint if not T.dark else T.muted,
                  anchor="topright")
        y += 28
        self._rows = []
        if B.N <= 8:
            y = self._rows_full(surf, B, st, x, y, w)
        else:
            y = self._rows_compact(surf, B, st, x, y, w)
        y += 8
        pygame.draw.line(surf, T.grid, (x, y), (r.right - 26, y), 1)
        y += 14
        # events
        text.draw(surf, "사건", (x, y), 15, T.ink, "semibold")
        text.draw(surf, "클릭하면 4초 전으로", (r.right - 26, y + 2), 12, T.faint if not T.dark else T.muted,
                  anchor="topright")
        y += 28
        self._ev_rows = []
        evs = B.key_events
        room = max(0, int((r.bottom - 22 - y) // 25))
        if not evs:
            text.draw(surf, "격추·추락 없음", (x, y), 13, T.muted)
            return
        if len(evs) > room:
            past = [i for i, e in enumerate(evs) if e["t"] <= self.t]
            cur = past[-1] if past else 0
            lo = max(0, min(len(evs) - room, cur - room // 2))
            show = evs[lo:lo + max(1, room - 1)]
            more = len(evs) - len(show)
        else:
            show, more = evs, 0
        for e in show:
            done = e["t"] <= self.t
            k = e["ac"]
            ink = T.ink2 if done else (T.faint if not T.dark else T.muted)
            text.draw(surf, mmss(e["t"], False), (x, y + 2), 13, ink, "medium", tabular=True)
            ix = x + 54
            if e["type"] == "kill":
                sh = e.get("shooter")
                col = T.s("blue") if (sh is not None and B.team[sh] == 0) else T.s("red")
                gfx.dot(surf, col if done else mix(col, T.card, 0.5), (ix + 5, y + 11), 5)
                s = f"{B.ids[sh] if sh is not None else '?'} → {B.ids[k]} 격추"
            else:
                col = T.warn
                gfx.triangle(surf, col if done else mix(col, T.card, 0.5), (ix + 5, y + 11), 5)
                s = f"{B.ids[k]} 추락 · {RD.CAUSE_KO.get(e.get('cause'), e.get('cause'))}"
            text.draw(surf, s, (ix + 16, y + 2), 13, ink, "semibold" if done else "medium")
            rect = pygame.Rect(x - 6, y - 2, w + 12, 24)
            self._ev_rows.append((rect, e["t"]))
            self.hits.rect(rect, self._event_tip(e))
            y += 25
        if more:
            text.draw(surf, f"… 외 {more}건 (V: 표 보기)", (x, y + 2), 12, T.muted)

    def _status(self, B, n, st):
        if st["alive"][n]:
            return None
        e = B.fate[n]
        if e is None:
            return ("손실", T.muted)
        if e["type"] == "kill":
            return (f"격추됨 {mmss(e['t'], False)}", T.muted)
        return (f"추락 · {RD.CAUSE_KO.get(e.get('cause'), e.get('cause'))}", T.warn)

    def _rows_full(self, surf, B, st, x, y, w):
        rh = 38
        for n in range(B.N):
            rect = pygame.Rect(x - 8, y - 4, w + 16, rh - 2)
            if self.follow == n:
                gfx.rrect(surf, T.active, rect, 10)
            col = T.s("blue") if B.team[n] == 0 else T.s("red")
            alive = bool(st["alive"][n])
            hd = float(st["M"][n][0, 1]), float(st["M"][n][1, 1])
            ang = math.atan2(-hd[1], hd[0])
            gfx.jet_glyph(surf, col if alive else mix(col, T.card, 0.6), (x + 11, y + 15), 10, ang)
            ink = T.ink if alive else T.muted
            ir = text.draw(surf, B.ids[n], (x + 30, y + 5), 15, ink, "bold")
            text.draw(surf, B.type[n], (ir.right + 6, y + 7), 12, T.muted)
            stt = self._status(B, n, st)
            cx = x + 128
            if stt is None:
                opt = int(st["option"][n])
                sh = st["shield"][n] if st["shield"] is not None else 0
                lab = "실드" if sh and sh > 0 else (RD.OPT_KO.get(opt) or ("평면 정책" if B.meta.get("mode") == "flat" else "–"))
                fill = T.s("shield") if sh and sh > 0 else T.control
                cw = twidth(lab, 13, "semibold") + 20
                cr = pygame.Rect(cx, y + 4, cw, 24)
                gfx.rrect(surf, fill, cr, 12)
                text.draw(surf, lab, cr.center, 13, T.on(fill) if sh and sh > 0 else T.ink, "semibold", anchor="center")
                if bool(st["firing"][n]):
                    text.draw(surf, "사격", (cr.right + 8, cr.centery), 12, col, "bold", anchor="midleft")
            else:
                text.draw(surf, stt[0], (cx, y + 8), 13, stt[1], "semibold")
            alt = float(st["pos"][n, 2])
            text.draw(surf, f"{fmt(alt, 2)} km", (x + w, y + 7), 14, ink if alive else T.faint, "medium",
                      anchor="topright", tabular=True)
            self._rows.append((rect, n))
            self.hits.rect(rect, self._ac_tip(n, st))
            y += rh
        return y

    def _rows_compact(self, surf, B, st, x, y, w):
        rh = 23
        colw = (w - 12) // 2
        ys = {0: y, 1: y}
        for n in range(B.N):
            tm = int(B.team[n])
            cx = x + (0 if tm == 0 else colw + 12)
            yy = ys[tm]
            rect = pygame.Rect(cx - 4, yy - 2, colw + 8, rh)
            if self.follow == n:
                gfx.rrect(surf, T.active, rect, 7)
            col = T.s("blue") if tm == 0 else T.s("red")
            alive = bool(st["alive"][n])
            gfx.dot(surf, col if alive else mix(col, T.card, 0.6), (cx + 5, yy + 9), 4)
            text.draw(surf, B.ids[n], (cx + 14, yy), 13, T.ink if alive else T.muted, "bold")
            stt = self._status(B, n, st)
            if stt is None:
                opt = int(st["option"][n])
                text.draw(surf, RD.OPT_KO.get(opt) or "–", (cx + 50, yy + 1), 12, T.ink2, "semibold")
            else:
                text.draw(surf, "격추" if B.fate[n] and B.fate[n]["type"] == "kill" else "추락", (cx + 50, yy + 1), 12,
                          stt[1], "semibold")
            text.draw(surf, f"{fmt(float(st['pos'][n, 2]), 1)}", (cx + colw, yy + 1), 12,
                      T.ink2 if alive else T.faint, anchor="topright", tabular=True)
            self._rows.append((rect, n))
            self.hits.rect(rect, self._ac_tip(n, st))
            ys[tm] = yy + rh
        y = max(ys.values())
        text.draw(surf, "고도 km", (x + w, y + 2), 11, T.faint if not T.dark else T.muted, anchor="topright")
        return y + 18

    # ------------------------------------------------------------------ transport (dynamic layer)
    def draw_dynamic(self, surf, mouse, hover):
        if self.strip.w <= 0:
            return
        B = self.B
        hov = mouse is not None and self.play_rect.collidepoint(mouse)
        c = self.play_rect.center
        fill = mix(T.accent, (255, 255, 255), 0.12) if hov else T.accent
        gfx.dot(surf, fill, c, 23)
        if self.playing:
            gfx.icon_pause(surf, T.accent_ink, c, 11)
        else:
            gfx.icon_play(surf, T.accent_ink, (c[0] + 2, c[1]), 11)
        tx = self.play_rect.right + 18
        cy = self.strip.centery
        text.draw(surf, mmss(self.t), (tx, cy - 3), 20, T.ink, "bold", anchor="bottomleft", tabular=True)
        sub = f"/ {mmss(B.t_end)}"
        if len(B.decision_t) and not B.synthetic:
            k = int(np.searchsorted(B.decision_t, self.t + 1e-9, side="right"))
            sub += f" · 결정 {k}/{len(B.decision_t)}"
        text.draw(surf, sub, (tx, cy + 3), 12, T.muted, "medium", anchor="topleft", tabular=True)
        self.scrub.value = self.t
        self.scrub.draw(surf, mouse)
        for (x, y, e) in self._ticks:
            col = self._ev_color(e)
            if e["type"] == "kill":
                gfx.dot(surf, col, (x, y - 19), 4)
            else:
                gfx.triangle(surf, col, (x, y - 19), 4)
        self.speed.draw(surf, mouse)

    # ------------------------------------------------------------------ header (memoised fit, same look as base)
    _FIT: dict = {}

    def _fit_line(self, surf, s, pos, size, color, weight, max_w, min_size):
        key = (s, size, weight, max_w, min_size)
        r = self._FIT.get(key)
        if r is None:
            sz = size
            while sz > min_size and twidth(s, sz, weight) > max_w:
                sz -= 1
            out = s
            if twidth(out, sz, weight) > max_w:
                while out and twidth(out + "…", sz, weight) > max_w:
                    out = out[:-1]
                out += "…"
            r = self._FIT[key] = (out, sz)
        out, sz = r
        return text.draw(surf, out, (pos[0], pos[1] + (size - sz) // 2), sz, color, weight)

    def draw_header(self, surf):
        eb = f"{self.num:02d} / {self.total:02d}   ·   {self.title_en.upper()}"
        text.draw(surf, eb, (X0, EYEBROW_Y), 14, T.muted, "semibold")
        text.draw(surf, self.title, (X0, TITLE_Y), 38, T.ink, "bold")
        self._fit_line(surf, self.takeaway, (X0, TAKE_Y), 23, T.ink2, "medium", X1 - X0, 18)
        self._fit_line(surf, self.subtitle, (X0, SUB_Y), 17, T.muted, "regular", X1 - X0, 14)

    # ------------------------------------------------------------------ export / table / footnote
    def draw_footnote(self, surf):
        """Same look as Page.draw_footnote, with the wrap memoised (the layer is redrawn every frame in playback)."""
        src = self.source_text()
        if not src:
            return
        lab_w = twidth("출처", 14, "semibold") + 12
        lines = wrap(src, 14, CW - lab_w)
        y = FOOT_Y if len(lines) == 1 else FOOT_Y - 10
        pygame.draw.line(surf, T.grid, (X0, y - 14), (X1, y - 14), 1)
        text.draw(surf, "출처", (X0, y), 14, T.muted, "semibold")
        for i, ln in enumerate(lines[:2]):
            text.draw(surf, ln, (X0 + lab_w, y + i * 20), 14, T.faint if not T.dark else T.muted)

    def source_text(self):
        B = self.B
        if B is None or B.synthetic:
            return ("합성 궤적: maspo_dash/replay_data.py synthetic() (원형 궤적 애니메이션) · 실제 전투나 결과가 아님 · "
                    "renewal/replays/data에 리플레이 파일이 생기면 자동으로 실제 전투로 바뀜")
        pv = (B.meta.get("provenance") or {}).get("packages") or {}
        pk = ", ".join(f"{k} {v}" for k, v in pv.items() if k in ("jsbsim", "torch"))
        return (f"renewal/replays/data/{B.key}.json · Windows에서 HHMARL/JSBSim 평가를 다시 실행해 "
                f"0.1 s마다 기록{(' (' + pk + ')') if pk else ''} · 혼돈계라 같은 시드도 서버 기록과 전투가 다를 수 있음 "
                f"(replays/README.md › Fidelity)")

    def variants(self):
        def pick():
            keys = self.lib.keys()
            k = "a_maspo_best" if "a_maspo_best" in keys else (keys[0] if keys else None)
            if self.B is None or self.B.key != k or k is None:
                self._select(k)
            return self.B

        def dramatic():
            B = pick()
            kills = [e for e in B.key_events if e["type"] == "kill"] or B.key_events
            self.playing = False
            self.follow = None
            self.drag = None
            if kills:
                e = kills[0]
                self.t = float(min(B.t_end, e["t"] + 1.1))
                k = e["ac"]
                P = B.pos[k, min(int(B.death_i[k]), B.T - 1)]
                st = B.state(self.t)
                near = [st["pos"][n] for n in range(B.N) if st["alive"][n] and np.linalg.norm(st["pos"][n] - P) < 25.0]
                pts = np.array([P] + near)
                cam = self._fit_points(pts, -0.62, 0.46, box=(0.10, 0.90, 0.20, 0.80))
            else:
                self.t = self._start_time(B)
                cam = self._fit(B, t=self.t)
            self.cam, self.goal = cam, cam.copy()

        def top():
            B = pick()
            dramatic()
            cam = self._fit(B, el=math.radians(88.5), az=-math.pi / 2, t=self.t)
            self.cam, self.goal = cam, cam.copy()

        return [("", dramatic), ("top", top)]

    def table(self):
        B = self.B
        rows = []
        for e in B.key_events:
            k = e["ac"]
            if e["type"] == "kill":
                sh = e.get("shooter")
                rows.append([mmss(e["t"]), "격추", B.ids[k], f"사수 {B.ids[sh] if sh is not None else '?'}",
                             fmt(float(B.pos[k, min(e['i'], B.T - 1), 2]), 2)])
            else:
                rows.append([mmss(e["t"]), "추락", B.ids[k], RD.CAUSE_KO.get(e.get("cause"), e.get("cause")),
                             fmt(float(e.get("alt_km", B.pos[k, min(e['i'], B.T - 1), 2])), 2)])
        bursts = sum(1 for e in B.events if e["type"] == "burst")
        rows.append(["", "사격 시작", "기록 생략" if B.meta.get("view_only") else f"{bursts}회", "", ""])
        return (f"사건 · {B.label}{' (합성)' if B.synthetic else ''}", ["시각", "사건", "기체", "원인 / 사수", "고도 km"], rows)
