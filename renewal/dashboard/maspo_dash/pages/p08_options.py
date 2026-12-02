"""08 Option choices: attack/engage/defend shares by team size and by situation."""
from __future__ import annotations

import pygame

from .. import gfx, text
from ..chart import Plot, fmt, legend, tip, ticks
from ..layout import CTRL_Y, CW, X0
from ..theme import T, mix
from ..widgets import Segmented
from .base import Page
from .common import note

OPTS = ["공격", "교전", "방어"]
GROUPS = [("ours", "HH", "MA-SPO 공개 코드식", "spo"), ("ours", "RL", "MA-SPO RLlib식", "spo"),
          ("ours", "MARS", "MA-MARS", "mars"), ("ours", "PPO", "MA-PPO 공개 코드식", "ppo"),
          ("ours", "PPO_RL", "MA-PPO RLlib식", "ppo"), ("paper", "MA-SPO", "논문 MA-SPO", "paper"),
          ("paper", "MA-PPO", "논문 MA-PPO", "paper")]
VARS = [("dist_km", "적까지 거리 (km)"), ("ata_deg", "내 기수–적 방향 각 ATA (°)"), ("threat_deg", "적 기수–나 방향 각 (°)"),
        ("alt_km", "고도 (km)")]


class Options(Page):
    key = "options"
    nav = "옵션 선택"
    nav_en = "Option choices"
    title = "지휘관은 언제 공격을 고르나"
    title_en = "Option choices"
    subtitle = ("Each commander step (1.5 s) picks attack / engage / defend per aircraft. Shares from Table I battles; paper "
                "values from its Table I.")

    def build(self):
        self.o = self.D.options()
        self.sources = self.o["src"]
        self.view = Segmented([("size", "편대 크기별"), ("cond", "상황별")], "size", self._chg, "보기")
        self.var = Segmented([(k, lab.split(" (")[0].replace("내 기수–적 방향 각 ATA", "ATA").replace("적 기수–나 방향 각", "위협 각"))
                              for k, lab in VARS], "dist_km", self._chg, "상황 변수")
        self.controls = [self.view, self.var]

    @property
    def takeaway(self):
        if self.view.value == "size":
            return "우리 MA-SPO는 공격을 47–64%만 고른다 (논문 72–77%). 편대가 커질수록 공격이 조금 늘어 논문과 반대다 (N12)"
        return "유리할 때 공격하고 불리할 때 빠진다: 적이 기수를 나에게 돌리면 공격을 줄이고, 적이 등을 보이면 공격한다"

    def _chg(self, v):
        self.app.layer_key = None

    def layout_controls(self):
        x = X0 + self.view.layout(X0, CTRL_Y) + 40
        self.var.layout(x, CTRL_Y)

    def draw_controls(self, surf, mouse):
        self.view.draw(surf, mouse)
        if self.view.value == "cond":
            self.var.draw(surf, mouse)

    def controls_event(self, e, mouse):
        if self.view.event(e, mouse):
            return True
        return self.view.value == "cond" and self.var.event(e, mouse)

    def static_key(self):
        return (self.view.value, self.var.value)

    def draw_static(self, surf, area):
        (self.v_size if self.view.value == "size" else self.v_cond)(surf, area)

    def shades(self, hue):
        base = T.s(hue) if hue != "paper" else T.muted
        return [base, mix(T.card, base, 0.62), mix(T.card, base, 0.30)]

    def v_size(self, surf, area):
        bs = self.o["by_size"] or {}
        L = pygame.Rect(area.x, area.y, CW, area.h)
        gfx.card(surf, L, 18)
        self.chart_title(surf, L.x + 32, L.y + 26, "옵션 선택 비율 (%) · 3대3 / 5대5 / 10대10",
                         "막대 하나 = 100% · 가장 선명한 칸 = 공격, 중간 = 교전, 배경에 가까운 칸 = 방어 · 우리 값은 시드 평균")
        legend(surf, L.right - 32, L.y + 34, [("공격", T.ink2, "rect"), ("교전", mix(T.card, T.ink2, 0.62), "rect"),
                                               ("방어", mix(T.card, T.ink2, 0.30), "rect")], 14, anchor="right")
        sizes = ("3", "5", "10")
        lab_w = 230
        pw = (CW - 64 - lab_w - 2 * 36) // 3
        top = L.y + 140
        rh = (L.h - 220) // len(GROUPS)
        for k, n in enumerate(sizes):
            px = L.x + 32 + lab_w + k * (pw + 36)
            text.draw(surf, f"{n}대{n}", (px + pw // 2, top - 34), 18, T.ink, "bold", anchor="midtop")
            for g, (src, key, name, hue) in enumerate(GROUPS):
                y = top + g * rh + (14 if src == "paper" else 0)
                vals = ((bs.get(src) or {}).get(key) or {}).get(n)
                if k == 0:
                    text.draw(surf, name, (L.x + 32, y + rh // 2 - 4), 16, T.ink if src == "ours" else T.ink2,
                              "semibold" if src == "ours" else "medium", anchor="midleft")
                if not vals:
                    continue
                x = px
                cols = self.shades(hue)
                tot = sum(vals)
                for v, col, oname in zip(vals, cols, OPTS):
                    w = pw * v / tot
                    r = pygame.Rect(int(x), y + 6, max(1, int(w) - 2), rh - 20)
                    gfx.rrect(surf, col, r, 4)
                    if w > 44:
                        text.draw(surf, f"{fmt(v, 0)}", r.center, 14, T.on(col), "semibold", anchor="center", tabular=True)
                    self.hits.rect(r, tip(f"{name} · {n}대{n}", [(f"{fmt(v, 1)}%", oname, col, "rect")] +
                                          [(f"{fmt(vv, 1)}%", on, None) for vv, on in zip(vals, OPTS) if on != oname],
                                          "thesis_data.json › option_by_size." + src + "." + key))
                    x += w
            if k == 0:
                pass
        sep_y = top + 5 * rh + 4
        pygame.draw.line(surf, T.grid, (L.x + 32, sep_y), (L.right - 32, sep_y), 1)
        text.draw(surf, "논문 Table I", (L.x + 32, sep_y + 4), 12, T.muted, "semibold")

    def v_cond(self, surf, area):
        cond = self.o["cond"] or {}
        var = self.var.value
        vlab = dict(VARS)[var]
        lw = 1040
        L = pygame.Rect(area.x, area.y, lw, area.h)
        gfx.card(surf, L, 18)
        self.chart_title(surf, L.x + 32, L.y + 26, f"공격을 고른 비율 (%) · {vlab}",
                         "Table I 조건 3대3 500판의 모든 결정 (지휘관당 약 39만 개) · 결정 시점의 상황 구간별 비율")
        series = [("MA-SPO 공개 코드식", T.s("spo"), "dot"), ("MA-SPO RLlib식", mix(T.card, T.s("spo"), 0.55), "diamond"),
                  ("D1b", T.s("d1b"), "square")]
        legend(surf, L.right - 32, L.y + 34, [(n, c, k) for n, c, k in series], 14, anchor="right")
        first = next((v for v in cond.values() if var in v), None)
        if not first:
            self.missing(surf, L.inflate(-60, -160), "thesis_data.json › optcond")
            return
        bins = first[var]["bins"]
        plot = Plot((L.x + 90, L.y + 120, lw - 150, L.h - 230), (-0.5, len(bins) - 0.5), (0, 100))
        plot.grid_y(surf, ticks(0, 100, 5), lambda v: fmt(v, 0))
        for i, b in enumerate(bins):
            text.draw(surf, b, (plot.x(i), plot.rect.bottom + 12), 15, T.ink2, anchor="midtop", tabular=True)
        plot.xlabel(surf, vlab, dy=42)
        for name, col, kind in series:
            d = (cond.get(name) or {}).get(var)
            if not d:
                continue
            ps = [plot.xy(i, v) for i, v in enumerate(d["attack"])]
            gfx.polyline(surf, col, ps, 3)
            for (x, y), v, nn, b in zip(ps, d["attack"], d["n"], bins):
                gfx.marker(surf, kind, col, (x, y), 6, T.card)
                self.hits.circle((x, y), 6, tip(f"{name} · {vlab} {b}", [(f"{fmt(v, 1)}%", "공격 선택", col, kind),
                                                                         (f"{nn:,}", "결정 수", None)],
                                                "thesis_data.json › optcond"))
        R = pygame.Rect(area.x + lw + 24, area.y, CW - lw - 24, area.h)
        gfx.card(surf, R, 18)
        x, y = R.x + 28, R.y + 28
        text.draw(surf, "결정 시점 옵션 비율 (3대3, 전체)", (x, y), 15, T.muted, "semibold")
        fr = self.o.get("freq3") or {}
        y += 36
        names = {"HH": "MA-SPO 공개 코드식", "RL": "MA-SPO RLlib식", "D1b": "D1b (상대 무작위)", "X": "X (평가 상대로 학습)",
                 "C0": "C0 (논문 설정 +5M)"}
        for k, v in fr.items():
            text.draw(surf, names.get(k, k), (x, y), 15, T.ink2, "semibold")
            bx, bw = x, R.w - 56
            xx = bx
            hue = "d1b" if k == "D1b" else ("x" if k == "X" else "spo")
            cols = self.shades(hue)
            tot = sum(v.values())
            for (oname, val), col in zip(v.items(), cols):
                w = bw * val / tot
                r = pygame.Rect(int(xx), y + 24, max(1, int(w) - 2), 22)
                gfx.rrect(surf, col, r, 4)
                if w > 40:
                    text.draw(surf, fmt(val, 0), r.center, 13, T.on(col), "semibold", anchor="center")
                self.hits.rect(r, tip(names.get(k, k), [(f"{fmt(val, 1)}%", {"attack": "공격", "engage": "교전", "defend": "방어"}[oname],
                                                        col, "rect")], "final.json › option_freq_3v3"))
                xx += w
            y += 64
        note(surf, (x, y + 8, R.w - 56, R.bottom - y - 36), "같은 승률, 다른 전술",
             {"dist_km": "적이 기관포 사거리(3.5 km) 부근일 때 공격을 가장 많이 고르고, 멀어질수록 추적·회피가 늘었다.",
              "ata_deg": "내 기수가 적을 향할 때 공격이 가장 많고, 적이 내 뒤쪽에 있을 때 가장 적다.",
              "threat_deg": "적의 기수가 나를 향하면 공격을 피하고, 적이 등을 보이면 공격한다. 승패 보상만으로 배운 전술 원칙이다.",
              "alt_km": "공개 코드식은 높은 고도에서 공격을 늘리고, D1b는 반대로 줄인다. D1b의 천장 추락이 적은 것과 맞물린다."}[var],
             T.s("spo"))

    def variants(self):
        def s(v, var="dist_km"):
            def f():
                self.view.set(v, notify=False)
                self.var.set(var, notify=False)
            return f
        return [("size", s("size")), ("cond_threat", s("cond", "threat_deg"))]

    def table(self):
        bs = self.o["by_size"] or {}
        rows = []
        for src, key, name, hue in GROUPS:
            for n in ("3", "5", "10"):
                v = ((bs.get(src) or {}).get(key) or {}).get(n)
                if v:
                    rows.append([name, f"{n}대{n}"] + [fmt(x, 1) for x in v])
        return ("옵션 선택 비율 (%)", ["지휘관", "크기", "공격", "교전", "방어"], rows)
