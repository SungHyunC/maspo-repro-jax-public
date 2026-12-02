"""12 Training-side changes: B1 opponent pool, B2 extra observations, B4 target selection, long (evaluation-length) battles."""
from __future__ import annotations

import pygame

from .. import gfx, text
from ..chart import Plot, end_labels, fmt, legend, pfmt, tip
from ..layout import CW, X0
from ..theme import T, mix
from ..widgets import Segmented
from .base import Page
from .common import note

EVALS = [("T1_3", "Table I 3대3 (JAX)", "jax", "dot"), ("JSB_3", "Table I 3대3 (JSBSim)", "jsbsim", "diamond"),
         ("XP_heldout", "처음 보는 지휘관과 교차 대전", "mars", "square"), ("condopp", "규칙 상대 (조건부 공격)", "fc", "triangle")]


class Training(Page):
    key = "training"
    nav = "학습 쪽 변경"
    nav_en = "Training changes"
    title = "학습을 바꿔 승률을 올릴 수 있었나"
    title_en = "Training changes"
    takeaway = "다양한 상대(B1)·관측 보강(B2)·목표 선택(B4)은 이득이 없었고, 긴 전투 학습의 이득은 출발점과 비교하면 작다"
    subtitle = ("Beyond reproduction. Paired comparisons with exact sign-flip p (few seeds: with 5 seeds p cannot go below "
                "0.0625). After Holm correction over 35 paired items nothing stays below 0.05.")

    def build(self):
        self.t = self.D.training()
        self.sources = self.t["src"]
        self.sim = Segmented([("T1_3", "JAX"), ("JSB_3", "JSBSim")], "T1_3", self._chg, "긴 전투 시드별")
        self.controls = [self.sim]

    def _chg(self, v):
        self.app.layer_key = None

    def draw_static(self, surf, area):
        lw = 960
        L = pygame.Rect(area.x, area.y, lw, area.h)
        gfx.card(surf, L, 18)
        self.chart_title(surf, L.x + 32, L.y + 26, "비교 대상 대비 승률 차 (%p)",
                         "점 = 시드 평균 차 · 괄호 = 오른 시드 / 전체 · p = 정확 sign-flip (양측)")
        legend(surf, L.x + 32, L.y + 96, [(lab, T.s(c), k) for _, lab, c, k in EVALS], 13, 18)
        arms = self.t["arms"]
        plot = Plot((L.x + 310, L.y + 140, lw - 380, L.h - 200), (-16, 16), (0, len(arms)))
        plot.grid_x(surf, [-15, -10, -5, 0, 5, 10, 15], lambda v: fmt(v, 0, True) if v else "0")
        plot.vline(surf, 0)
        rh = plot.rect.h / max(1, len(arms))
        for i, a in enumerate(arms):
            y0 = plot.rect.y + i * rh
            if i:
                pygame.draw.line(surf, T.grid, (L.x + 32, y0), (L.right - 32, y0), 1)
            text.draw(surf, a["label"], (L.x + 32, y0 + 18), 15, T.ink, "semibold")
            text.draw(surf, a["kind"], (L.x + 32, y0 + 42), 12, T.muted)
            evs = [(k, lab, c, kind) for k, lab, c, kind in EVALS if k in a["evals"]]
            for j, (k, lab, c, kind) in enumerate(evs):
                e = a["evals"][k]
                y = y0 + 18 + j * ((rh - 30) / max(1, len(evs) - 1) if len(evs) > 1 else 0)
                x = plot.x(max(-16, min(16, e["d"])))
                col = T.s(c)
                gfx.marker(surf, kind, col, (x, y), 6, T.card)
                lbl = f"{fmt(e['d'], 1, True)} ({e['up']}/{e['k']}, {pfmt(e['p']).replace('p = ', 'p ')})"
                text.draw(surf, lbl, (x + 12, y), 12, T.ink2, anchor="midleft", tabular=True)
                self.hits.circle((x, y), 6, tip(f"{a['label']} · {lab}", [(f"{fmt(e['d'], 1, True)}%p", "평균 차", col, kind),
                                                                         (f"{e['up']}/{e['k']}", "오른 시드", None),
                                                                         (pfmt(e["p"]), "sign-flip", None),
                                                                         (f"{fmt(e['mean'], 1)} 대 {fmt(e['mean_ref'], 1)}", "평균 (변경 대 기준)", None)],
                                                f"numbers.json › {a['key']}.{k}"))
        # ---------------------------------------------------------------- long battle per seed
        rx = L.right + 24
        rw = CW - lw - 24
        R = pygame.Rect(rx, area.y, rw, 436)
        gfx.card(surf, R, 18)
        key = self.sim.value
        lg = (self.t.get("long") or {}).get(key) or {}
        self.chart_title(surf, R.x + 28, R.y + 26, f"긴 전투 학습, 시드별 ({'JAX' if key == 'T1_3' else 'JSBSim'} 3대3)",
                         "출발점(30M) → 150초 대조군(+10M) → 긴 전투(+10M)")
        if lg:
            sp = Plot((R.x + 70, R.y + 104, rw - 150, 262), (-0.3, 2.3), (60, 100))
            sp.grid_y(surf, [60, 70, 80, 90, 100], lambda v: fmt(v, 0))
            for x, lab in ((0, "출발점"), (1, "대조군"), (2, "긴 전투")):
                text.draw(surf, lab, (sp.x(x), sp.rect.bottom + 12), 14, T.ink2, anchor="midtop")
            col = T.s("spo")
            labs = []
            for s_, a, b, c in zip(lg["seeds"], lg["start"], lg["control"], lg["long"]):
                ps = [sp.xy(0, a), sp.xy(1, b), sp.xy(2, c)]
                worse = c < a
                lc = T.faint if worse else mix(T.card, col, 0.7)
                gfx.polyline(surf, lc, ps, 2)
                for p in ps:
                    gfx.dot(surf, lc, p, 4)
                self.hits.circle(ps[2], 5, tip(f"시드 {s_}", [(f"{fmt(a, 1)}%", "출발점", None), (f"{fmt(b, 1)}%", "대조군", None),
                                                            (f"{fmt(c, 1)}%", "긴 전투", col)], "thesis_data.json › ch6.long." + key),
                                 hl=("line", ps))
                labs.append((ps[2][0], ps[2][1], f"s{s_} {fmt(c, 1)}", "regular", T.muted))
            end_labels(surf, labs, 16, 12, 10)
            text.draw(surf, "회색 = 긴 전투가 출발점보다 낮은 시드", (R.x + 28, R.bottom - 34), 13, T.muted)
        else:
            self.missing(surf, R.inflate(-60, -120), "thesis_data.json › ch6.long")
        R2 = pygame.Rect(rx, R.bottom + 24, rw, area.bottom - R.bottom - 24)
        gfx.card(surf, R2, 18)
        how = self.t.get("how") or {}
        oc, sh, op = how.get("own_crash") or {}, how.get("shot") or {}, how.get("opp_crash") or {}
        text.draw(surf, "긴 전투 지휘관은 어떻게 이기나 (판당, 짝 비교)", (R2.x + 28, R2.y + 26), 15, T.muted, "semibold")
        y = R2.y + 60
        for lab, e in (("우리 추락", oc), ("우리가 격추", sh), ("상대 자기 추락", op)):
            text.draw(surf, lab, (R2.x + 28, y), 16, T.ink2, "semibold")
            text.draw(surf, f"{fmt(e.get('mean_ref'), 2)} → {fmt(e.get('mean'), 2)}", (R2.x + 200, y), 16, T.ink, "bold", tabular=True)
            y += 30
        wd = how.get("with_devices") or {}
        note(surf, (R2.x + 28, y + 10, rw - 56, R2.bottom - y - 30), "덜 추락해서 이긴다",
             f"적을 더 많이 격추하지는 않는다. 안전 장치와 함께 쓰면 이득이 없다 ({fmt(wd.get('d'), 1, True)}%p, "
             f"{wd.get('k', '–')}개 중 {wd.get('up', '–')}개만 상승).", T.s("spo"))

    def variants(self):
        def s(v):
            def f():
                self.sim.set(v, notify=False)
            return f
        return [("", s("T1_3"))]

    def table(self):
        rows = []
        for a in self.t["arms"]:
            for k, e in a["evals"].items():
                rows.append([a["label"], k, fmt(e["d"], 1, True), f"{e['up']}/{e['k']}", fmt(e["p"], 4), fmt(e["mean"], 1),
                             fmt(e["mean_ref"], 1)])
        return ("학습 쪽 변경 (numbers.json G.*)", ["변경", "평가", "차 %p", "상승", "p", "평균", "기준 평균"], rows)
