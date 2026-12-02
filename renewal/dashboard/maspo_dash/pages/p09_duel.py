"""09 Duel: L4 attack skill vs its L3 version (paper V-B), remeasured under symmetric rules and longer horizons."""
from __future__ import annotations

import pygame

from .. import gfx, text
from ..chart import Plot, fmt, legend, tip
from ..layout import CW, X0
from ..theme import T, mix
from ..widgets import Segmented
from .base import Page
from .common import note

CONDS = [("base_h1000", "기본 (공개 코드 설정)"), ("sym_h1000", "양쪽 추락 규칙"), ("swap_h1000", "진영 교체"),
         ("swapsym_h1000", "진영 교체 + 양쪽 규칙"), ("base_h10000", "기본 · 전투 10배 길게"),
         ("sym_h10000", "양쪽 규칙 · 전투 10배 길게")]


class Duel(Page):
    key = "duel"
    nav = "1대1 결투"
    nav_en = "Duel (L4 vs L3)"
    title = "1대1 결투: L4 공격 스킬은 L3보다 강한가"
    title_en = "Duel"
    takeaway = "논문의 결투 수치(F-16 64% 승, A-4 56% 승)는 어떤 설정으로도 재현되지 않았다. A-4 L4는 고도를 지키지 못한다"
    subtitle = ("HHMARL's duel is asymmetric: only our aircraft (B1) obeys the crash rules. We remeasured with symmetric "
                "rules, swapped sides and 10× longer battles (JAX, 2,000 battles each; 10× horizon 1,000).")

    def build(self):
        self.d = self.D.duel()
        self.sources = self.d["src"]
        self.ac = Segmented([("f16", "F-16"), ("A4", "A-4")], "f16", self._chg, "기체")
        self.controls = [self.ac]

    def _chg(self, v):
        self.app.layer_key = None

    def draw_static(self, surf, area):
        ac = self.ac.value
        jax = self.d["jax"] or {}
        rows = [("논문 (V-B)", self.d["paper"].get(ac), None, "paper"),
                ("JSBSim · 공개 코드 평가 스크립트", (self.d["jsbsim"] or {}).get(ac), None, "jsb")]
        for k, lab in CONDS:
            e = jax.get(f"{ac}_{k}")
            if e:
                rows.append((f"JAX · {lab}", [100 * e["hhmarl_win_incl_mutual"], 100 * e["draw"], 100 * e["loss"]], e, k))
        lw = 1000
        L = pygame.Rect(area.x, area.y, lw, area.h)
        gfx.card(surf, L, 18)
        self.chart_title(surf, L.x + 32, L.y + 26, f"L4 기준 승 / 무 / 패 (%) · {'F-16' if ac == 'f16' else 'A-4'}",
                         "승에는 동시 격추 포함 (HHMARL 집계 방식) · 막대 하나 = 100%")
        cw = {"승": T.s("blue"), "무": mix(T.card, T.muted, 0.55), "패": T.s("red")}
        legend(surf, L.right - 32, L.y + 34, [("L4 승", cw["승"], "rect"), ("무", cw["무"], "rect"), ("L4 패", cw["패"], "rect")], 14,
               anchor="right")
        lab_w = 330
        bx = L.x + 32 + lab_w
        bw = lw - 64 - lab_w - 10
        top = L.y + 120
        rh = (L.h - 170) // len(rows)
        for i, (lab, wdl, e, key) in enumerate(rows):
            y = top + i * rh + (10 if i >= 2 else 0)
            if i == 2:
                pygame.draw.line(surf, T.grid, (L.x + 32, y - 8), (L.right - 32, y - 8), 1)
            text.draw(surf, lab, (L.x + 32, y + rh // 2 - 6), 16, T.ink if i < 2 else T.ink2, "semibold" if i < 2 else "medium",
                      anchor="midleft")
            if not wdl:
                text.draw(surf, "데이터 없음", (bx, y + rh // 2 - 6), 14, T.muted, anchor="midleft")
                continue
            x = bx
            for v, (nm, col) in zip(wdl, cw.items()):
                w = bw * v / 100.0
                r = pygame.Rect(int(x), y + 4, max(1, int(w) - 2), rh - 20)
                if key == "paper":
                    pygame.draw.rect(surf, col, r, 2, border_radius=4)
                    if w > 40:
                        text.draw(surf, fmt(v, 0), r.center, 14, T.ink, "semibold", anchor="center")
                else:
                    gfx.rrect(surf, col, r, 4)
                    if w > 40:
                        text.draw(surf, fmt(v, 0), r.center, 14, T.on(col), "semibold", anchor="center")
                rows_t = [(f"{fmt(wdl[0], 1)}%", "L4 승 (동시 격추 포함)", cw["승"], "rect"), (f"{fmt(wdl[1], 1)}%", "무", cw["무"], "rect"),
                          (f"{fmt(wdl[2], 1)}%", "L4 패", cw["패"], "rect")]
                if e:
                    rows_t += [(f"{fmt(100 * e['l4_crash'], 1)}%", "L4 추락", None), (f"{fmt(100 * e['l3_crash'], 1)}%", "L3 추락", None),
                               (f"{e['episodes']:,}판", "평가", None)]
                self.hits.rect(r, tip(lab, rows_t, "thesis_data.json › duel_jax" if e else (self.d["src"][1] if key == "jsb"
                                                                                           else self.d["src"][2])))
                x += w
        # ---------------------------------------------------------------- right: crashes
        R = pygame.Rect(area.x + lw + 24, area.y, CW - lw - 24, area.h)
        gfx.card(surf, R, 18)
        self.chart_title(surf, R.x + 28, R.y + 26, "누가 떨어지나", "판당 비율 (%) · JAX · 진한 = L4, 옅은 = L3")
        conds = [(k, lab) for k, lab in CONDS if jax.get(f"{ac}_{k}")]
        cp = Plot((R.x + 28, R.y + 112, R.w - 100, len(conds) * 64), (0, 100), (0, len(conds)))
        for i, (k, lab) in enumerate(conds):
            e = jax[f"{ac}_{k}"]
            y = cp.rect.y + i * 64
            text.draw(surf, lab, (R.x + 28, y), 14, T.ink2, "medium")
            for j, (key, nm, col) in enumerate((("l4_crash", "L4 추락", T.s("geo")), ("l3_crash", "L3 추락", mix(T.card, T.s("geo"), 0.45)))):
                v = 100 * e[key]
                yy = y + 22 + j * 16
                gfx.hbar(surf, col, yy, yy + 12, cp.rect.x, cp.x(max(v, 0.4)), 3)
                text.draw(surf, f"{fmt(v, 1)}", (cp.x(max(v, 0.4)) + 8, yy + 6), 12, T.ink2, anchor="midleft", tabular=True)
                self.hits.rect(pygame.Rect(cp.rect.x, yy - 2, cp.rect.w, 16),
                               tip(f"{lab} · {nm}", [(f"{fmt(v, 1)}%", nm, col, "rect"),
                                                     (f"{fmt(100 * e['l4_shot' if j == 0 else 'l3_shot'], 1)}%",
                                                      "L4 피격" if j == 0 else "L3 피격", None)], "thesis_data.json › duel_jax"))
        y = cp.rect.bottom + 18
        body = ("A-4 L4는 100초 안에 약 35%가 고도 한계로 추락한다. 결투의 패배는 비대칭 규칙보다 L4 스킬 자체가 고도를 지키지 "
                "못하는 데서 나온다. 전투를 10배 길게 하면 L4 추락이 더 늘어난다." if ac == "A4" else
                "F-16은 어느 설정에서도 L4가 L3를 조금 앞서는 정도다 (승 28–37%). 상대에게도 같은 추락 규칙을 적용하면 L3가 가끔 "
                "추락해 L4 승률이 조금 오른다.")
        note(surf, (R.x + 28, y, R.w - 56, R.bottom - y - 24), "해석", body, T.s("geo"))

    def table(self):
        ac = self.ac.value
        rows = []
        for k, lab in CONDS:
            e = (self.d["jax"] or {}).get(f"{ac}_{k}")
            if e:
                rows.append([lab, fmt(100 * e["hhmarl_win_incl_mutual"], 1), fmt(100 * e["draw"], 1), fmt(100 * e["loss"], 1),
                             fmt(100 * e["l4_crash"], 1), fmt(100 * e["l3_crash"], 1), e["episodes"]])
        return (f"결투 (JAX, {ac})", ["조건", "승", "무", "패", "L4 추락", "L3 추락", "판"], rows)

    def variants(self):
        def s(a):
            def f():
                self.ac.set(a, notify=False)
            return f
        return [("", s("f16")), ("a4", s("A4"))]
