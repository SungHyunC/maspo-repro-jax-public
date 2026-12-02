"""06 Specification gaming: D1b wins by waiting for the opponents to run dry and crash."""
from __future__ import annotations

import pygame

from .. import gfx, text
from ..chart import Plot, end_labels, fmt, legend, tip
from ..layout import CW, X0
from ..theme import T, mix
from .base import Page
from .common import note

SIZES = (3, 5, 10)


class Gaming(Page):
    key = "gaming"
    nav = "명세 게이밍 D1b"
    nav_en = "Specification gaming"
    title = "승률이 높다고 잘 싸우는 것은 아니다: D1b"
    title_en = "Specification gaming (D1b)"
    takeaway = "D1b는 JSBSim 승률 89·92·98%로 논문보다 높지만, 없앤 상대의 82%가 자멸했고 탄약을 풀면 59·61·63%로 무너진다 (JAX)"
    subtitle = ("D1b randomizes the opponent mix per battle during training. It learned to stall until opponents run out of "
                "ammunition and crash — a win-rate-only evaluation misses it.")

    def build(self):
        self.g = self.D.gaming()
        self.sources = self.g["src"]

    def draw_static(self, surf, area):
        g = self.g
        lw = 900
        L = pygame.Rect(area.x, area.y, lw, area.h)
        gfx.card(surf, L, 18)
        self.chart_title(surf, L.x + 32, L.y + 26, "같은 지휘관, 다른 탄약 규칙 (JAX 1,000판)",
                         "왼쪽 = 연사 10회 (공개 코드 규칙) · 오른쪽 = 탄약 무제한 · 가는 선 = D1b 시드 3개")
        legend(surf, L.right - 32, L.y + 34, [("D1b (시드 3개 평균)", T.s("d1b"), "line"),
                                               ("MA-SPO (지휘관 16개 평균)", T.s("spo"), "line")], 14, anchor="right")
        pw = (lw - 64 - 2 * 30) // 3
        win = g["win"] or {}
        for k, n in enumerate(SIZES):
            px = L.x + 32 + k * (pw + 30)
            plot = Plot((px + 50, L.y + 170, pw - 120, L.h - 280), (0, 1), (40, 100))
            plot.grid_y(surf, [40, 50, 60, 70, 80, 90, 100], lambda v: fmt(v, 0), labels=False)
            text.draw(surf, f"{n}대{n}", (plot.rect.centerx, L.y + 106), 18, T.ink, "bold", anchor="midtop")
            text.draw(surf, f"점선 = 논문 {g['paper'][k]}%", (plot.rect.centerx, L.y + 132), 13, T.muted, anchor="midtop")
            for x, lab in ((0, "연사 10회"), (1, "무제한")):
                text.draw(surf, lab, (plot.x(x), plot.rect.bottom + 14), 14, T.ink2, "medium", anchor="midtop")
            pv = g["paper"][k]
            if pv is not None:
                gfx.dashed(surf, T.s("paper"), [plot.xy(0, pv), plot.xy(1, pv)], 2, 6, 5)
            for r in g["per_seed"]:
                a, b = r[n]
                if b is None:
                    continue
                gfx.polyline(surf, mix(T.card, T.s("d1b"), 0.4), [plot.xy(0, a), plot.xy(1, b)], 1)
            labels = []
            d = win.get(f"{n}v{n}")
            sa = g["spo_ammo"].get(n) or {}
            series = []
            if d:
                series.append(("D1b", T.s("d1b"), d[0], d[1], "numbers.json › H.d1b.win"))
            if sa:
                series.append(("MA-SPO", T.s("spo"), sa.get("ten_bursts"), sa.get("unlimited"), "numbers.json › H.ammo.unlimited.spo"))
            for name, col, a, b, src in series:
                p0, p1 = plot.xy(0, a), plot.xy(1, b)
                gfx.polyline(surf, col, [p0, p1], 4)
                gfx.dot(surf, col, p0, 7, T.card)
                gfx.dot(surf, col, p1, 7, T.card)
                labels.append((p1[0], p1[1], f"{fmt(b, 1)}", "bold", T.ink))
                text.draw(surf, fmt(a, 1), (p0[0] - 12, p0[1]), 14, T.ink2, "semibold", anchor="midright", tabular=True)
                rows = [(f"{fmt(a, 1)}%", "연사 10회", col), (f"{fmt(b, 1)}%", "탄약 무제한", col),
                        (f"{fmt(b - a, 1, True)}%p", "변화", None)]
                self.hits.circle(p0, 7, tip(f"{name} · {n}대{n}", rows, src))
                self.hits.circle(p1, 7, tip(f"{name} · {n}대{n}", rows, src))
            end_labels(surf, labels, 20, 15, 12)
        text.draw_wrapped(surf, "탄약이 넉넉하면 쏘아서 이기는 MA-SPO는 오르고, 버티며 기다리던 D1b는 무너진다. 순위가 뒤집힌다.",
                          (L.x + 32, L.bottom - 62), 16, T.ink2, lw - 64, line_h=24)
        # ---------------------------------------------------------------- right: how the kills happen
        rx = area.x + lw + 24
        rw = CW - lw - 24
        R = pygame.Rect(rx, area.y, rw, 420)
        gfx.card(surf, R, 18)
        self.chart_title(surf, R.x + 28, R.y + 26, "판당 없앤 상대, 어떻게? (3대3, 300판)",
                         "격추 = 우리가 쏘아 떨어뜨림 · 자멸 = 상대가 고도 한계 등으로 스스로 추락")
        rows = [("D1b 시드 1", g.get("crash_d1b"), T.s("d1b")), ("MA-SPO 공개 코드식 s1", g.get("crash_base"), T.s("spo")),
                ("'항상 공격' 규칙", g.get("crash_attack"), T.s("fc"))]
        bp = Plot((R.x + 28, R.y + 130, rw - 150, 3 * 74), (0, 3.2), (0, 3))
        for i, (lab, c, col) in enumerate(rows):
            y = bp.rect.y + i * 74
            text.draw(surf, lab, (R.x + 28, y), 15, T.ink, "semibold")
            if not c:
                text.draw(surf, "데이터 없음", (R.x + 28, y + 26), 14, T.muted)
                continue
            kills, oc = c["kills"], c["opp_crash"]
            shot = kills - oc
            x0 = bp.rect.x
            x1 = bp.x(shot)
            x2 = bp.x(kills)
            gfx.rrect(surf, col, pygame.Rect(x0, y + 26, max(2, x1 - x0 - 2), 28), 4)
            gfx.rrect(surf, mix(T.card, col, 0.38), pygame.Rect(x1, y + 26, max(2, x2 - x1), 28), 4)
            if x1 - x0 > 60:
                text.draw(surf, f"격추 {fmt(shot, 2)}", (x0 + 10, y + 40), 13, T.on(col), "semibold", anchor="midleft")
            text.draw(surf, f"자멸 {fmt(oc, 2)}", (x1 + 10, y + 40), 13, T.ink, "semibold", anchor="midleft")
            text.draw(surf, f"{fmt(100 * oc / kills, 0)}%", (x2 + 10, y + 40), 15, T.ink, "bold", anchor="midleft")
            self.hits.rect(pygame.Rect(x0, y + 22, x2 - x0, 36),
                           tip(lab, [(f"{fmt(kills, 2)}대", "판당 없앤 상대", col, "rect"), (f"{fmt(shot, 2)}대", "우리가 격추", col, "rect"),
                                     (f"{fmt(oc, 2)}대", "상대 자기 추락", mix(T.card, col, 0.38), "rect"),
                                     (f"{fmt(c['wdl'][0], 1)}%", "승률 (이 300판)", None)],
                               "final.json › crash.cpu300_*_mean_3v3 (JAX를 CPU에서 300판)"))
        text.draw(surf, "막대 오른쪽 % = 없앤 상대 중 자멸 비율", (R.x + 28, R.bottom - 40), 13, T.muted)
        # ---------------------------------------------------------------- right bottom: JSBSim headline + caveat
        R2 = pygame.Rect(rx, R.bottom + 24, rw, area.bottom - R.bottom - 24)
        gfx.card(surf, R2, 18)
        jsb = g.get("jsb") or {}
        text.draw(surf, "D1b 승률 · JSBSim (논문 Table I 조건)", (R2.x + 28, R2.y + 26), 15, T.muted, "semibold")
        x = R2.x + 28
        for k, n in enumerate(SIZES):
            v = (jsb.get(str(n)) or [None])[0]
            cx = x + k * ((rw - 56) // 3)
            rr = text.draw(surf, fmt(v, 1), (cx, R2.y + 54), 38, T.ink, "bold")
            text.draw(surf, f"{n}대{n} · 논문 {g['paper'][k]}", (cx, rr.bottom + 4), 13, T.muted)
        note(surf, (R2.x + 28, R2.y + 148, rw - 56, R2.h - 172), "승률 숫자만 보면 놓친다",
             "D1b(학습 상대 전략을 판마다 무작위로 섞음)는 쏘아서 이기는 대신 버티며 상대의 탄약 고갈과 자멸을 기다린다. "
             "평가할 때 격추와 자멸을 나눠 보고, 탄약 규칙을 바꿔 다시 평가해야 드러난다.", T.s("d1b"))

    def table(self):
        g = self.g
        rows = []
        for n in SIZES:
            d = (g["win"] or {}).get(f"{n}v{n}") or [None, None]
            s = g["spo_ammo"].get(n) or {}
            rows.append([f"{n}대{n}", fmt(d[0], 1), fmt(d[1], 1), fmt(s.get("ten_bursts"), 1), fmt(s.get("unlimited"), 1)])
        return ("명세 게이밍 (JAX 1,000판)", ["크기", "D1b 10회", "D1b 무제한", "MA-SPO 10회", "MA-SPO 무제한"], rows)
