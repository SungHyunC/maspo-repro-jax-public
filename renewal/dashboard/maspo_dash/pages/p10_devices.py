"""10 Test-time safety devices (no retraining): shield, safe attack skill, geofence — per commander, JAX and JSBSim."""
from __future__ import annotations

import statistics as st

import pygame

from .. import gfx, text
from ..chart import Plot, fmt, legend, pfmt, tip
from ..layout import CW, X0
from ..theme import T, mix
from ..widgets import Segmented
from .base import Page
from .common import note

STEPS = [("none", "장치 없음", "base"), ("shield_own", "방패", "shield"), ("safe_shield", "방패 + 안전 공격 스킬", "safe"),
         ("safe_shield_geo", "셋 다 (+ 경계 장치)", "geo")]


def tagname(tag):
    if tag == "maspo":
        return "공개 코드식 s1"
    if "rllib" in tag:
        return "RLlib식 s" + tag.split("_s")[-1].split("_")[0]
    return "공개 코드식 s" + tag.split("_s")[-1].split("_")[0]


class Devices(Page):
    key = "devices"
    nav = "시험 시점 안전 장치"
    nav_en = "Test-time devices"
    title = "다시 학습하지 않고 붙이는 안전 장치"
    title_en = "Test-time safety devices"
    takeaway = "방패·안전 공격 스킬·경계 장치를 시험 때만 붙이면 3대3 승률이 80 → 96%로 오르고, 지휘관 16개가 모두 오른다"
    subtitle = ("Beyond reproduction: shield modelled on Auto-GCAS, a safe attack skill and a flight-envelope geofence, "
                "added at test time to 16 October commanders (3v3). Not evidence about MA-SPO training itself.")

    def build(self):
        self.d = self.D.devices()
        self.sources = self.d["src"]
        self.sim = Segmented([("jsbsim", "JSBSim (300판)"), ("jax", "JAX (500판)")], "jsbsim", self._chg, "시뮬레이터")
        self.dev = Segmented([(k, lab) for k, lab, _ in STEPS[1:]], "safe_shield_geo", self._chg, "장치")
        self.controls = [self.sim, self.dev]

    def _chg(self, v):
        self.app.layer_key = None

    def draw_static(self, surf, area):
        sim, dev = self.sim.value, self.dev.value
        arr = self.d.get(sim) or {}
        order = self.d.get("order") or []
        if not arr or not order:
            self.missing(surf, area, "thesis_data.json › ch6.devices")
            return
        idx = sorted(range(len(order)), key=lambda i: arr["none"][i])
        lw = 1000
        L = pygame.Rect(area.x, area.y, lw, area.h)
        gfx.card(surf, L, 18)
        dlab = dict((k, l) for k, l, _ in STEPS)[dev]
        dcol = T.s(dict((k, c) for k, _, c in STEPS)[dev])
        self.chart_title(surf, L.x + 32, L.y + 26, f"지휘관별 3대3 승률: 장치 없음 → {dlab} ({'JSBSim' if sim == 'jsbsim' else 'JAX'})",
                         "같은 전투 세트에서 짝지은 비교 · 작은 점 = 중간 단계 · 아래로 갈수록 장치 없이도 강한 지휘관")
        legend(surf, L.right - 32, L.y + 34, [("장치 없음", T.faint, "dot"), (dlab, dcol, "dot")], 14, anchor="right")
        plot = Plot((L.x + 200, L.y + 118, lw - 270, L.h - 190), (55, 100), (-0.5, len(order) - 0.5))
        plot.grid_x(surf, [60, 70, 80, 90, 100], lambda v: fmt(v, 0))
        rh = plot.rect.h / len(order)
        steps_keys = [k for k, _, _ in STEPS]
        upto = steps_keys.index(dev)
        for r, i in enumerate(idx):
            y = plot.rect.y + (r + 0.5) * rh
            tag = order[i]
            text.draw(surf, tagname(tag), (plot.rect.x - 16, y), 14, T.ink2, anchor="midright")
            a = arr["none"][i]
            b = arr[dev][i]
            xa, xb = plot.x(a), plot.x(b)
            pygame.draw.line(surf, mix(T.card, dcol, 0.55), (xa, y), (xb, y), 3)
            for k in steps_keys[1:upto]:
                if k in arr:
                    gfx.dot(surf, T.s(dict((kk, c) for kk, _, c in STEPS)[k]), (plot.x(arr[k][i]), y), 3.5)
            gfx.dot(surf, T.faint, (xa, y), 6, T.card)
            gfx.dot(surf, dcol, (xb, y), 7, T.card)
            text.draw(surf, fmt(b - a, 1, True), (max(xa, xb) + 14, y), 13, T.ink2, "semibold", anchor="midleft", tabular=True)
            rows = [(f"{fmt(arr[k][i], 1)}%", lab, T.s(c) if k != "none" else T.faint, "dot") for k, lab, c in STEPS if k in arr]
            self.hits.rect(pygame.Rect(plot.rect.x - 180, y - rh / 2, plot.rect.w + 240, rh),
                           tip(f"{tagname(tag)} ({tag})", rows, f"thesis_data.json › ch6.devices.{sim}"),
                           hl=("line", [(xa, y), (xb, y)]))
        text.draw(surf, "승률 (%)", (plot.rect.right, plot.rect.bottom + 36), 13, T.muted, anchor="topright")
        # ---------------------------------------------------------------- right: ladder + stats
        R = pygame.Rect(area.x + lw + 24, area.y, CW - lw - 24, area.h)
        gfx.card(surf, R, 18)
        self.chart_title(surf, R.x + 28, R.y + 26, "장치를 하나씩 더하면", "지휘관 16개 평균 승률 (%)")
        means = [(k, lab, c, st.mean(arr[k])) for k, lab, c in STEPS if k in arr]
        lp = Plot((R.x + 28, R.y + 112, R.w - 130, len(means) * 58), (0, 100), (0, len(means)))
        for j, (k, lab, c, m) in enumerate(means):
            y = lp.rect.y + j * 58
            text.draw(surf, lab, (R.x + 28, y), 14, T.ink2, "medium")
            col = T.s(c) if k != "none" else T.faint
            gfx.hbar(surf, col, y + 22, y + 44, lp.rect.x, lp.x(m), 4)
            text.draw(surf, fmt(m, 1), (lp.x(m) + 10, y + 33), 16, T.ink, "bold", anchor="midleft", tabular=True)
            self.hits.rect(pygame.Rect(R.x + 20, y - 2, R.w - 40, 50), tip(lab, [(f"{fmt(m, 2)}%", "16개 평균", col, "rect")],
                                                                        f"thesis_data.json › ch6.devices.{sim}.{k}"))
        y = lp.rect.bottom + 18
        summ = self.d["jsb_all3"] if sim == "jsbsim" else self.d["jax_all3"]
        if dev == "safe_shield_geo" and summ:
            oc = summ.get("own_crash") or [None, None]
            text.draw(surf, f"오른 지휘관 {summ.get('up', '–')} · 부호 검정 {pfmt(2 / 2 ** 16)}", (R.x + 28, y), 15, T.ink, "semibold")
            text.draw(surf, f"판당 우리 추락 {fmt(oc[0], 2)} → {fmt(oc[1], 2)}대", (R.x + 28, y + 26), 15, T.ink2)
        else:
            ups = sum(1 for i in range(len(order)) if arr[dev][i] > arr["none"][i])
            text.draw(surf, f"오른 지휘관 {ups}/{len(order)}", (R.x + 28, y), 15, T.ink, "semibold")
        y += 66
        note(surf, (R.x + 28, y, R.w - 56, R.bottom - y - 24), "장치 설명",
             "방패: 고도 한계에 가까워지면 조종을 넘겨받아 회복 (Auto-GCAS를 본뜸). 안전 공격 스킬: L4 공격 스킬을 미세조정해 "
             "추락을 줄인 것. 경계 장치(geofence): 맵 경계 이탈을 막음. 모두 지휘관을 다시 학습하지 않고 시험 때만 켠다.",
             T.s("shield"))

    def variants(self):
        def s(sim, dev):
            def f():
                self.sim.set(sim, notify=False)
                self.dev.set(dev, notify=False)
            return f
        return [("", s("jsbsim", "safe_shield_geo")), ("jax_shield", s("jax", "shield_own"))]

    def table(self):
        sim = self.sim.value
        arr = self.d.get(sim) or {}
        rows = [[tagname(t)] + [fmt(arr[k][i], 1) for k, _, _ in STEPS if k in arr] for i, t in enumerate(self.d["order"])]
        return (f"시험 시점 장치 ({sim})", ["지휘관"] + [lab for k, lab, _ in STEPS if k in arr], rows)
