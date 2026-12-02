"""07 Cross-play league: 20 commanders, 200,000 battles, Bradley–Terry Elo, Table I correlation."""
from __future__ import annotations

import pygame

from .. import gfx, text
from ..chart import Plot, fmt, legend, pfmt, tip
from ..layout import CW, X0
from ..theme import T, mix
from .base import Page
from .common import note

FAMNAME = {"HH": "MA-SPO 공개 코드식", "RL": "MA-SPO RLlib식", "D1b": "D1b (상대 무작위)", "X": "X (평가 상대로 학습)",
           "MARS": "MA-MARS", "PPO": "MA-PPO", "ATK": "'항상 공격' 규칙", "SCR": "스크립트 상대"}


class CrossPlay(Page):
    key = "crossplay"
    nav = "교차 대전 리그"
    nav_en = "Cross-play league"
    title = "학습된 상대끼리 붙여도 순위는 같을까: 교차 대전"
    title_en = "Cross-play league"
    takeaway = "Table I 순위는 학습된 상대에게도 유지된다 (Spearman ρ = 0.89). 방식보다 시드의 차이가 더 크다"
    subtitle = ("20 commanders (incl. two rule baselines), 400 ordered pairs × 500 battles = 200,000 JAX battles, "
                "3v3, ten bursts. Score = win + draw/2, both sides averaged.")

    def build(self):
        self.c = self.D.crossplay()
        self.sources = self.c["src"]
        self.fam_of = {}
        for f, members in (self.c["families"] or {}).items():
            for m in members:
                self.fam_of[m] = f

    def fcol(self, name):
        f = self.fam_of.get(name, "")
        return {"HH": T.s("spo"), "RL": T.s("spo"), "D1b": T.s("d1b"), "X": T.s("x"), "MARS": T.s("mars"),
                "PPO": T.s("ppo"), "ATK": T.s("base"), "SCR": T.s("base2")}.get(f, T.muted)

    def fkind(self, name):
        return "diamond" if self.fam_of.get(name) == "RL" else "dot"

    def draw_static(self, surf, area):
        c = self.c
        order = c["order"] or c["names"]
        score = c["score"]
        n = len(order)
        # ---------------------------------------------------------------- heatmap
        hw = 700
        H = pygame.Rect(area.x, area.y, hw, area.h)
        gfx.card(surf, H, 18)
        self.chart_title(surf, H.x + 28, H.y + 24, "행 지휘관이 열 지휘관에게 얻은 점수", "Elo 순 정렬 · 파랑 = 행이 우세, 빨강 = 열이 우세")
        cs = 28
        gx, gy = H.x + 84, H.y + 140
        for j, b in enumerate(order):
            x = gx + j * cs + cs // 2
            lab = text.render(b, 12, T.ink2, "medium")
            rot = pygame.transform.rotate(lab, 60)
            surf.blit(rot, rot.get_rect(bottomleft=(x - 6, gy - 4)))
        for i, a in enumerate(order):
            y = gy + i * cs
            gfx.marker(surf, self.fkind(a), self.fcol(a), (gx - 64, y + cs // 2), 4)
            text.draw(surf, a, (gx - 8, y + cs // 2), 13, T.ink2, "medium", anchor="midright")
            for j, b in enumerate(order):
                r = pygame.Rect(gx + j * cs, y, cs - 2, cs - 2)
                if a == b:
                    gfx.rrect(surf, T.hover, r, 4)
                    continue
                v = (score.get(a) or {}).get(b)
                if v is None:
                    gfx.rrect(surf, T.hover, r, 4)
                    continue
                col = T.diverging((v - 0.5) / 0.4)
                gfx.rrect(surf, col, r, 4)
                self.hits.rect(r, tip(f"{a} (행) 대 {b} (열)", [(f"{fmt(100 * v, 1)}%", "행의 점수 (승 + 무/2)", col, "rect"),
                                                              (FAMNAME.get(self.fam_of.get(a), ""), a, self.fcol(a), self.fkind(a)),
                                                              (FAMNAME.get(self.fam_of.get(b), ""), b, self.fcol(b), self.fkind(b))],
                                      f"crossplay.json › score.{a}.{b} · 진영을 바꿔 500판씩"))
        # colour scale
        sy = gy + n * cs + 22
        sx = gx
        sw = n * cs
        for k in range(sw):
            v = -1 + 2 * k / sw
            pygame.draw.line(surf, T.diverging(v), (sx + k, sy), (sx + k, sy + 10))
        for v, lab in ((-1, "10%"), (-0.5, "30%"), (0, "50%"), (0.5, "70%"), (1, "90%")):
            xx = sx + (v + 1) / 2 * sw
            text.draw(surf, lab, (xx, sy + 16), 12, T.muted, anchor="midtop", tabular=True)
        # ---------------------------------------------------------------- Elo bars
        ew = 380
        E = pygame.Rect(H.right + 24, area.y, ew, area.h)
        gfx.card(surf, E, 18)
        self.chart_title(surf, E.x + 28, E.y + 24, "Bradley–Terry 강도 (Elo 환산)", "0 = 집단 평균")
        elo = c["elo"]
        lo, hi = min(elo.values()), max(elo.values())
        ep = Plot((E.x + 92, E.y + 112, ew - 150, n * 30), (min(-300, lo - 20), max(160, hi + 20)), (0, n))
        x0 = ep.x(0)
        pygame.draw.line(surf, T.axis, (x0, ep.rect.top - 6), (x0, ep.rect.bottom + 4), 1)
        for i, a in enumerate(order):
            y = ep.rect.y + i * 30
            v = elo.get(a, 0)
            col = self.fcol(a)
            text.draw(surf, a, (ep.rect.x - 14, y + 13), 13, T.ink2, "medium", anchor="midright")
            gfx.hbar(surf, col, y + 4, y + 22, x0, ep.x(v), 4)
            tx = ep.x(v) + 8 if v >= 0 else x0 + 8
            text.draw(surf, fmt(v, 0, True) if v else "0", (tx, y + 13), 12, T.ink2, anchor="midleft", tabular=True)
            self.hits.rect(pygame.Rect(E.x + 20, y, ew - 40, 28),
                           tip(f"{a} · {FAMNAME.get(self.fam_of.get(a), '')}", [(fmt(v, 1, True), "Elo", col, "rect"),
                                                                              (f"{fmt(100 * (c['avg'].get(a) or 0), 1)}%", "평균 점수", None)],
                               f"crossplay.json › bt_elo.{a}; 참가자 {c['participants'].get(a, '')}"))
        fams = [("HH", "공개 코드식"), ("RL", "RLlib식"), ("D1b", "D1b"), ("X", "X"), ("MARS", "MARS"), ("PPO", "PPO"),
                ("ATK", "규칙")]
        ly = ep.rect.bottom + 22
        lx = E.x + 28
        for k, (f, lab) in enumerate(fams):
            col = {"HH": T.s("spo"), "RL": T.s("spo"), "D1b": T.s("d1b"), "X": T.s("x"), "MARS": T.s("mars"),
                   "PPO": T.s("ppo"), "ATK": T.s("base")}[f]
            xx = lx + (k % 4) * 82
            yy = ly + (k // 4) * 24
            gfx.marker(surf, "diamond" if f == "RL" else "dot", col, (xx + 6, yy + 8), 5)
            text.draw(surf, lab, (xx + 16, yy), 13, T.ink2)
        # ---------------------------------------------------------------- Table I correlation
        S = pygame.Rect(E.right + 24, area.y, CW - hw - ew - 48, area.h)
        gfx.card(surf, S, 18)
        self.chart_title(surf, S.x + 28, S.y + 24, "Table I 3대3 대 교차 대전 강도", f"학습된 지휘관 {c.get('n_corr', '–')}개 · JAX")
        t1 = c["table1"]
        pts = [(k, t1[k], elo[k]) for k in t1 if k in elo]
        sp = Plot((S.x + 70, S.y + 110, S.w - 104, S.w - 104), (40, 100), (-200, 200))
        sp.grid_y(surf, [-200, -100, 0, 100, 200], lambda v: fmt(v, 0, True) if v else "0")
        sp.grid_x(surf, [40, 60, 80, 100], lambda v: fmt(v, 0))
        sp.xlabel(surf, "Table I 3대3 승률 (%, 스크립트 상대)", dy=34)
        for k, x, y in pts:
            xy = sp.xy(x, y)
            gfx.marker(surf, self.fkind(k), self.fcol(k), xy, 6, T.card)
            self.hits.circle(xy, 6, tip(f"{k} · {FAMNAME.get(self.fam_of.get(k), '')}",
                                        [(f"{fmt(x, 1)}%", "Table I 3대3 (JAX)", self.fcol(k), self.fkind(k)), (fmt(y, 1, True), "Elo", None)],
                                        "final.json › fam (Table I) · crossplay.json › bt_elo"))
        yy = sp.rect.bottom + 74
        rr = text.draw(surf, f"ρ = {fmt(c.get('spearman'), 2)}", (S.x + 28, yy), 34, T.ink, "bold")
        text.draw(surf, f"Spearman · Pearson r = {fmt(c.get('pearson'), 2)}", (rr.right + 14, yy + 14), 14, T.muted)
        tests = c.get("tests") or {}
        hr = tests.get("HH_vs_RL") or [None, None]
        note(surf, (S.x + 28, yy + 64, S.w - 56, S.bottom - yy - 88), "시드 > 방식",
             f"같은 공개 코드식 안에서도 Elo가 {fmt(min(elo[k] for k in ('HH1', 'HH2', 'HH3', 'HH4', 'HH5') if k in elo), 0)}"
             f"~{fmt(max(elo[k] for k in ('HH1', 'HH2', 'HH3', 'HH4', 'HH5') if k in elo), 0, True)}로 흩어진다. 공개 코드식 대 RLlib식 "
             f"평균 차 {fmt(hr[0], 1)} ({pfmt(hr[1])}). 순환(A>B>C>A) {c.get('cycles', '–')}개.", T.s("spo"))

    def table(self):
        c = self.c
        order = c["order"] or c["names"]
        rows = [[a, FAMNAME.get(self.fam_of.get(a), ""), fmt(c["elo"].get(a), 1, True), fmt(100 * (c["avg"].get(a) or 0), 1),
                 fmt(c["table1"].get(a), 1) if a in c["table1"] else "–"] for a in order]
        return ("교차 대전", ["지휘관", "방식", "Elo", "평균 점수 %", "Table I 3대3 %"], rows)
