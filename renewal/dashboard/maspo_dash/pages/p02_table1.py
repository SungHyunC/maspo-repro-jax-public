"""02 Table I per seed: MA-SPO vs MA-PPO (28 commanders each), JAX/JSBSim, team size, paper reference."""
from __future__ import annotations

import pygame

from .. import gfx, text
from ..anim import Tween
from ..chart import Plot, end_labels, fmt, legend, pfmt, pp, tip, ticks
from ..layout import CW, X0
from ..theme import T, mix
from ..widgets import Segmented
from .base import Page

SIZES = (3, 5, 10)
SL = {3: "3대3", 5: "5대5", 10: "10대10"}
FAM = {"public": "공개 코드식", "RLlib": "RLlib식"}


def beeswarm(values, r, cx, ymap, gap=2.0):
    """Dodge layout: place each dot at the free x offset closest to the column centre."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    placed = []
    out = [None] * len(values)
    d = 2 * r + gap
    for i in order:
        y = ymap(values[i])
        k = 0
        while True:
            for sgn in ((0,) if k == 0 else (1, -1)):
                x = cx + sgn * k * (d * 0.55)
                if all((x - px) ** 2 + (y - py) ** 2 >= d * d for px, py in placed):
                    out[i] = (x, y)
                    placed.append((x, y))
                    break
            if out[i] is not None:
                break
            k += 1
    return out


class Table1(Page):
    key = "table1"
    nav = "Table I 시드별"
    nav_en = "Table I per seed"
    title = "Table I 재현: 지휘관 28개씩, 시드마다"
    title_en = "Table I per seed"
    takeaway = "MA-SPO가 MA-PPO보다 모든 크기에서 높고, 논문 값은 시드 분포 안에 있다. 다만 크기 추세는 논문과 반대다"
    subtitle = ("Each dot is one trained commander (8 public-code + 20 RLlib-style update). Dashed: paper's Table I. "
                "Hover a dot for W/D/L.")

    def build(self):
        self.t = self.D.table1()
        self.sources = self.t["src"]
        self.sim = Segmented([("jsbsim", "JSBSim"), ("jax", "JAX")], "jsbsim", self._changed, "시뮬레이터")
        self.size = Segmented([(3, "3대3"), (5, "5대5"), (10, "10대10")], 3, self._changed, "크기")
        self.controls = [self.sim, self.size]
        self.mixer = Tween(1.0, 0.5)
        self.tweens = [self.mixer]
        self.prev = None
        self.cur = None
        self.prev_ref = None
        self.cur_ref = None

    def _changed(self, _v):
        self.prev = self.cur
        self.prev_ref = self.cur_ref
        self.cur = None
        self.mixer.set(0.0, instant=True)
        self.mixer.set(1.0)

    def static_key(self):
        return (self.sim.value, self.size.value, round(self.mixer.get(), 3))

    # ------------------------------------------------------------------ layout of dots
    def _targets(self, plot, cols):
        sim, n = self.sim.value, self.size.value
        pts = [p for p in self.t["points"] if p["sim"] == sim and p["size"] == n]
        out = {}
        for algo, cx in cols.items():
            ps = [p for p in pts if p["algo"] == algo]
            pos = beeswarm([p["win"] for p in ps], 7, cx, plot.y, 2.5)
            for p, xy in zip(ps, pos):
                out[(p["algo"], p["family"], p["seed"])] = (xy, p)
        return out

    def draw_static(self, surf, area):
        sim, n = self.sim.value, self.size.value
        lw = 930
        left = pygame.Rect(X0, area.y, lw, area.h)
        gfx.card(surf, left, 18)
        self.chart_title(surf, left.x + 32, left.y + 26, f"{SL[n]} 승률 · {'JSBSim' if sim == 'jsbsim' else 'JAX'} "
                         f"({self._battles(sim, n)}판씩)", "점 하나 = 지휘관 하나 · ● 공개 코드식  ◆ RLlib식")
        plot = Plot((left.x + 96, left.y + 120, lw - 150, left.h - 190), (0, 1), (0, 100))
        plot.grid_y(surf, ticks(0, 100, 5), lambda v: fmt(v, 0))
        plot.ylabel(surf, "승률 (%)", dx=-70)
        cols = {"MA-SPO": plot.rect.x + plot.rect.w * 0.20, "MA-PPO": plot.rect.x + plot.rect.w * 0.58,
                "FC-SPO": plot.rect.x + plot.rect.w * 0.88}
        col_labels = {a: [] for a in cols}
        colors = {"MA-SPO": T.s("spo"), "MA-PPO": T.s("ppo"), "FC-SPO": T.s("fc")}
        tg = self._targets(plot, cols)
        m = self.mixer.get()
        if self.cur is None or m >= 1.0 or self.prev is None:
            pass
        self.cur = {k: v[0] for k, v in tg.items()}
        paper = self.t["paper"]
        ref_now = {a: paper[a][n] for a in ("MA-SPO", "MA-PPO", "FC-SPO")}
        self.cur_ref = ref_now
        summ = self.t["summary"]
        # sd band + mean + paper line per column
        for algo, cx in cols.items():
            col = colors[algo]
            half = 92 if algo != "FC-SPO" else 52
            if algo != "FC-SPO":
                s = summ.get((algo, sim, n)) or {}
                if s:
                    y0, y1 = plot.y(s["mean"] + s["sd"]), plot.y(s["mean"] - s["sd"])
                    gfx.fill_alpha(surf, (*col, 34), pygame.Rect(cx - half, y0, 2 * half, y1 - y0), 8)
            pv = ref_now.get(algo)
            if self.prev_ref and m < 1:
                pv = self.prev_ref[algo] + (pv - self.prev_ref[algo]) * m
            if pv is not None:
                py = plot.y(pv)
                gfx.dashed(surf, T.s("paper"), [(cx - half - 16, py), (cx + half + 16, py)], 2, 8, 6)
                col_labels[algo].append((cx + half + 16, py, f"논문 {fmt(pv, 0)}", "semibold", T.ink2))
        # dots
        for key, (xy, p) in tg.items():
            x, y = xy
            if self.prev and key in self.prev and m < 1:
                ox, oy = self.prev[key]
                x, y = ox + (x - ox) * m, oy + (y - oy) * m
            col = colors[p["algo"]]
            kind = "diamond" if p["family"] == "RLlib" else "dot"
            gfx.marker(surf, kind, col, (x, y), 7, T.card)
            fam = FAM.get(p["family"], p["family"])
            label = f"{p['algo']} · {fam} 시드 {p['seed']}" if p["algo"] != "FC-SPO" else "FC-SPO (평면 정책, 시드 1개)"
            rows = [(f"{fmt(p['win'], 1)}%", "승", col, kind), (f"{fmt(p['draw'], 1)}%", "무", None),
                    (f"{fmt(p['loss'], 1)}%", "패", None)]
            if p["self_crash"] is not None:
                rows.append((f"{fmt(p['self_crash'], 2)}대", "판당 자기 추락", None))
            self.hits.circle((x, y), 7, tip(label, rows, f"{p['battles']}판 · {p['file'].split('/')[-1]}"))
        # means (drawn over dots)
        for algo, cx in cols.items():
            if algo == "FC-SPO":
                continue
            s = summ.get((algo, sim, n)) or {}
            if not s:
                continue
            my = plot.y(s["mean"])
            pygame.draw.line(surf, T.ink, (cx - 92, my), (cx + 92, my), 3)
        # column labels under the axis
        for algo, cx in cols.items():
            s = summ.get((algo, sim, n)) or {}
            text.draw(surf, algo, (cx, plot.rect.bottom + 18), 19, T.ink, "bold", anchor="midtop")
            if algo == "FC-SPO":
                fc = self.t["fc"].get((sim, n))
                text.draw(surf, "계층 없음 · 시드 1개", (cx, plot.rect.bottom + 44), 14, T.muted, anchor="midtop")
            elif s:
                text.draw(surf, f"평균 {fmt(s['mean'], 1)}% · 표준편차 {fmt(s['sd'], 1)}", (cx, plot.rect.bottom + 44), 14,
                          T.muted, anchor="midtop", tabular=True)
        # mean + paper labels on the right of each column (collision-free, leader lines when moved)
        for algo in ("MA-SPO", "MA-PPO"):
            s = summ.get((algo, sim, n)) or {}
            if s:
                xs = [xy[0] for (xy, p) in tg.values() if p["algo"] == algo] or [cols[algo]]
                lx = max(cols[algo] + 108, max(xs) + 14)
                col_labels[algo].append((lx, plot.y(s["mean"]), f"평균 {fmt(s['mean'], 1)}", "bold", T.ink))
        for algo, labs in col_labels.items():
            end_labels(surf, labs, 22, 14, 8)
        self.plot = plot
        # ---------------------------------------------------------------- right: trend across sizes
        rx = X0 + lw + 24
        rw = CW - lw - 24
        right = pygame.Rect(rx, area.y, rw, 460)
        gfx.card(surf, right, 18)
        self.chart_title(surf, right.x + 28, right.y + 26, "크기별 평균: 추세가 논문과 반대",
                         f"MA-SPO·MA-PPO 지휘관 28개 평균 ({'JSBSim' if sim == 'jsbsim' else 'JAX'})")
        tp = Plot((right.x + 80, right.y + 120, rw - 170, 260), (-0.5, 2.5), (60, 100))
        tp.grid_y(surf, [60, 70, 80, 90, 100], lambda v: fmt(v, 0))
        xi = {3: 0, 5: 1, 10: 2}
        hx = tp.x(xi[n])
        gfx.fill_alpha(surf, (*T.accent, 22), pygame.Rect(hx - 36, tp.rect.top - 6, 72, tp.rect.h + 12), 10)
        for k in SIZES:
            text.draw(surf, SL[k], (tp.x(xi[k]), tp.rect.bottom + 12), 15, T.ink if k == n else T.muted,
                      "semibold" if k == n else "regular", anchor="midtop")
        series = [("MA-SPO", T.s("spo"), "dot"), ("MA-PPO", T.s("ppo"), "dot")]
        labels = []
        for algo, col, kind in series:
            ys = [(summ.get((algo, sim, k)) or {}).get("mean") for k in SIZES]
            pts = [tp.xy(xi[k], v) for k, v in zip(SIZES, ys) if v is not None]
            gfx.polyline(surf, col, pts, 3)
            pr = [paper[algo][k] for k in SIZES]
            ppts = [tp.xy(xi[k], v) for k, v in zip(SIZES, pr)]
            gfx.dashed(surf, mix(T.s("paper"), col, 0.35), ppts, 2, 8, 6)
            for (x, y), v, k in zip(pts, ys, SIZES):
                gfx.dot(surf, col, (x, y), 6, T.card)
                self.hits.circle((x, y), 6, tip(f"{algo} {SL[k]}", [(f"{fmt(v, 1)}%", "재현 평균 (28개)", col),
                                                                    (f"{paper[algo][k]}%", "논문", T.s("paper"))]))
            for (x, y), v in zip(ppts, pr):
                gfx.marker(surf, "hollow", mix(T.s("paper"), col, 0.35), (x, y), 5, T.card)
            lx, ly = pts[-1]
            labels.append((lx, ly, f"{algo} {fmt(ys[-1], 1)}", "semibold", T.ink2))
            px_, py_ = ppts[-1]
            labels.append((px_, py_, f"논문 {algo[3:]} {pr[-1]}", "regular", T.muted))
        end_labels(surf, labels, 21, 14, 12)
        legend(surf, right.x + 28, right.bottom - 36, [("재현 (평균)", T.ink2, "line"), ("논문", T.ink2, "dash")], 14)
        # ---------------------------------------------------------------- right bottom: the gap
        r2 = pygame.Rect(rx, right.bottom + 24, rw, area.bottom - right.bottom - 24)
        gfx.card(surf, r2, 18)
        d = self.t["diff"].get((sim, n)) or {}
        text.draw(surf, f"MA-SPO − MA-PPO · {SL[n]} · {'JSBSim' if sim == 'jsbsim' else 'JAX'}", (r2.x + 28, r2.y + 26),
                  15, T.muted, "semibold")
        vr = text.draw(surf, pp(d.get("diff")), (r2.x + 28, r2.y + 54), 48, T.ink, "bold")
        ci = d.get("ci95") or [None, None]
        text.draw(surf, f"95% CI {fmt(ci[0], 1)} … {fmt(ci[1], 1)}%p", (vr.right + 24, r2.y + 62), 16, T.ink2, "medium",
                  tabular=True)
        text.draw(surf, f"{pfmt(d.get('p_perm'))} (순열 검정, 28 대 28)", (vr.right + 24, r2.y + 88), 15, T.muted)
        ts = self.D.get("final.json", "teamsize", sim) or {}
        yb = r2.y + 136
        pygame.draw.line(surf, T.grid, (r2.x + 28, yb - 12), (r2.right - 28, yb - 12), 1)
        hh = text.draw_wrapped(surf, f"시드 {ts.get('n', '–')}개 모두 10대10 승률이 3대3보다 높다 (+{fmt(ts.get('d_min'), 1)} ~ "
                                     f"+{fmt(ts.get('d_max'), 1)}%p). 논문은 90 → 87 → 83%로 내려간다.",
                               (r2.x + 28, yb), 16, T.ink2, r2.w - 56, line_h=24)
        s3 = summ.get(("MA-SPO", sim, 3)) or {}
        if s3:
            text.draw_wrapped(surf, f"논문 3대3 값 {paper['MA-SPO'][3]}%는 MA-SPO 시드 범위 {fmt(s3.get('min'), 1)}–"
                                    f"{fmt(s3.get('max'), 1)}% 안에 있다 (3대3, {'JSBSim' if sim == 'jsbsim' else 'JAX'}).",
                              (r2.x + 28, yb + hh + 10), 16, T.ink2, r2.w - 56, line_h=24)
        self.hits.rect(pygame.Rect(r2.x + 20, r2.y + 20, r2.w - 40, 110),
                       tip("MA-SPO − MA-PPO", [(pp(d.get("diff")), f"{SL[n]} 평균 차", T.s("spo")),
                                               (pfmt(d.get("p_perm")), "순열 검정 200,000회", None)],
                           "numbers.json › D.spo_minus_ppo.all"))

    def _battles(self, sim, n):
        b = self.t["battles"].get(sim) or {}
        v = b.get(f"{n}v{n}")
        return f"{v[0]:,}" if v else "–"

    def variants(self):
        def s(sim, n):
            def f():
                self.sim.set(sim, notify=False)
                self.size.set(n, notify=False)
                self.prev = None
                self.prev_ref = None
            return f
        return [("", s("jsbsim", 3)), ("jax_10v10", s("jax", 10))]

    def table(self):
        sim, n = self.sim.value, self.size.value
        rows = []
        for p in sorted([p for p in self.t["points"] if p["sim"] == sim and p["size"] == n],
                        key=lambda p: (p["algo"], -p["win"])):
            rows.append([p["algo"], "평면 (계층 없음)" if p["algo"] == "FC-SPO" else FAM.get(p["family"], p["family"]),
                         p["seed"], fmt(p["win"], 1), fmt(p["draw"], 1),
                         fmt(p["loss"], 1), p["battles"]])
        return (f"Table I {SL[n]} · {sim}", ["알고리즘", "방식", "시드", "승 %", "무 %", "패 %", "판"], rows)
