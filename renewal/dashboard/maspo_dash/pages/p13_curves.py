"""13 Learning curves: commander training (paper Fig. 5 analogue), L1 skills SPO vs PPO (Fig. 4 analogue),
Table I win rate every 5M steps, and the L1–L4 skill curriculum."""
from __future__ import annotations

import pygame

from .. import gfx, text
from ..chart import Plot, end_labels, fmt, legend, tip, ticks
from ..layout import CTRL_Y, CW, X0
from ..theme import T, mix
from ..widgets import Segmented
from .base import Page
from .common import note

VIEWS = [("cmd", "지휘관 학습 (Fig. 5 대응)"), ("skill", "스킬 L1: SPO 대 PPO (Fig. 4 대응)"), ("stage", "5M마다 Table I 승률"),
         ("level", "스킬 커리큘럼 L1–L4")]
TAKE = {
    "cmd": "MA-SPO의 학습 보상은 MA-PPO보다 꾸준히 높고, 평면 정책(FC-SPO)은 30M 스텝 뒤에도 손실이 더 많다",
    "skill": "스킬 L1에서 공격 스킬은 SPO가 PPO보다 크게 높고, 교전은 조금 높고, 방어는 비슷하다 (기종·스킬마다 한 번씩 학습)",
    "stage": "학습 도중 Table I 승률은 오르내린다. 마지막 30M이 가장 좋은 시점이 아닌 시드가 많다",
    "level": "L1의 쉬운 스크립트 상대를 지나면 격추율이 크게 내려가고, 피격과 추락은 L2에서 가장 많다",
}
ALG = {"MA-SPO": "spo", "MA-PPO": "ppo", "FC-SPO": "fc"}


class Curves(Page):
    key = "curves"
    nav = "학습 곡선"
    nav_en = "Learning curves"
    title = "학습 곡선"
    title_en = "Learning curves"
    SUBS = {"cmd": "Commander training (cf. paper Fig. 5): mean over seeds with interquartile band; training battles of 100 "
                   "commander steps.",
            "skill": "L1 skill training, SPO vs PPO (cf. paper Fig. 4): mean episode reward, moving mean; one run per "
                     "algorithm, skill and airframe.",
            "stage": "Table I 3v3 win rate of stage snapshots saved every 5M commander steps (JAX, 1,000 battles each).",
            "level": "Skill curriculum, % of evaluation episodes: L1–L2 scripted opponents, L3 self-play vs the L2 policy, "
                     "L4 league of L3 policies; 30M steps per level."}

    @property
    def subtitle(self):
        return self.SUBS[self.view.value]

    def build(self):
        self.c = self.D.curves()
        self.sources = self.c["src"]
        self.view = Segmented(VIEWS, "cmd", self._chg, "보기", size=15)
        self.controls = [self.view]

    @property
    def takeaway(self):
        return TAKE[self.view.value]

    def _chg(self, v):
        self.app.layer_key = None

    def static_key(self):
        return (self.view.value,)

    def draw_static(self, surf, area):
        getattr(self, "v_" + self.view.value)(surf, area)

    # ------------------------------------------------------------------ commander curves (tidy R/data)
    def v_cmd(self, surf, area):
        cmd = self.c.get("cmd") or {}
        if not cmd:
            self.missing(surf, area, "R/data/curve_commander_training_summary.csv")
            return
        gap = 24
        w = (CW - gap) // 2
        for k, (key, title, sub, yd) in enumerate((
                ("reward", "평균 에피소드 보상 (기체당)", "논문 Fig. 5와 같은 지표 · 띠 = 사분위 · MA-SPO·MA-PPO 각 28개, FC-SPO 1개",
                 (-1.2, 1.0)),
                ("net_kills", "판당 격추 − 손실", "학습 전투(100 지휘 스텝) 기준 · 0보다 크면 더 많이 잡는다 · 로그는 29.875M까지",
                 (-0.8, 1.0)))):
            r = pygame.Rect(area.x + k * (w + gap), area.y, w, area.h)
            gfx.card(surf, r, 18)
            self.chart_title(surf, r.x + 28, r.y + 26, title, sub)
            vals = [rw[f"{key}_{q}"] for rows_ in cmd.values() for rw in rows_ for q in ("q25", "q75", "mean")]
            span = max(vals) - min(vals)
            yd = (min(vals) - 0.04 * span, max(vals) + 0.04 * span)
            plot = Plot((r.x + 76, r.y + 116, w - 190, r.h - 190), (0, 30), yd)
            plot.grid_y(surf, ticks(yd[0], yd[1], 5), lambda v: fmt(v, 1))
            plot.grid_x(surf, [0, 5, 10, 15, 20, 25, 30], lambda v: f"{int(v)}M", lines=False)
            plot.baseline(surf, 0)
            text.draw(surf, "지휘 스텝", (plot.rect.right, plot.rect.bottom + 38), 13, T.muted, anchor="topright")
            labels = []
            for algo in ("FC-SPO", "MA-PPO", "MA-SPO"):
                rows = cmd.get(algo)
                if not rows:
                    continue
                col = T.s(ALG[algo])
                lo = [plot.xy(rw["step_M"], rw[f"{key}_q25"]) for rw in rows]
                hi = [plot.xy(rw["step_M"], rw[f"{key}_q75"]) for rw in rows]
                plot.clip(surf)
                gfx.poly_alpha(surf, (*col, 38), hi + lo[::-1])
                pts = [plot.xy(rw["step_M"], rw[f"{key}_mean"]) for rw in rows]
                gfx.polyline(surf, col, pts, 3)
                plot.unclip(surf)
                last = rows[-1]
                n = int(last["n_runs"])
                labels.append((pts[-1][0], pts[-1][1], f"{algo} {fmt(last[f'{key}_mean'], 2)}", "semibold", T.ink2))
                for rw, p in list(zip(rows, pts))[::8]:
                    self.hits.circle(p, 3, tip(f"{algo} · {fmt(rw['step_M'], 2)}M 스텝",
                                               [(fmt(rw[f"{key}_mean"], 3), "평균", col),
                                                (f"{fmt(rw[f'{key}_q25'], 2)} … {fmt(rw[f'{key}_q75'], 2)}", "사분위", None),
                                                (f"{int(rw['n_runs'])}개", "실행 수", None)],
                                               "R/data/curve_commander_training_summary.csv"), hit_r=9)
            end_labels(surf, labels, 22, 14, 10)


    # ------------------------------------------------------------------ skill L1 curves
    def v_skill(self, surf, area):
        sk = self.c.get("skill_l1") or {}
        if not sk:
            self.missing(surf, area, "R/data/curve_skill_l1.csv")
            return
        skills = [("attack", "공격 (cannon)"), ("engage", "교전 (track)"), ("defend", "방어 (escape)")]
        acs = [("F-16", "F-16"), ("A-4", "A-4")]
        gap = 20
        cw = (CW - 2 * gap) // 3
        ch = (area.h - gap) // 2
        for j, (ac, acl) in enumerate(acs):
            for i, (skk, skl) in enumerate(skills):
                r = pygame.Rect(area.x + i * (cw + gap), area.y + j * (ch + gap), cw, ch)
                gfx.card(surf, r, 16)
                text.draw(surf, f"{skl} · {acl}", (r.x + 24, r.y + 20), 17, T.ink, "semibold")
                d = sk.get((skk, ac)) or {}
                allv = [v for s in d.values() for _, v in s]
                if not allv:
                    continue
                lo, hi = min(allv), max(allv)
                pad = (hi - lo) * 0.08 or 1
                xmax = max(x for s in d.values() for x, _ in s)
                plot = Plot((r.x + 64, r.y + 64, cw - 96, ch - 116), (0, xmax), (lo - pad, hi + pad))
                plot.grid_y(surf, ticks(lo - pad, hi + pad, 4), lambda v: fmt(v, 1) if abs(v) < 10 else fmt(v, 0), size=13)
                plot.grid_x(surf, ticks(0, xmax, 4), lambda v: f"{fmt(v, 0)}M", lines=False, size=13)
                for algo, col in (("PPO", T.s("ppo")), ("SPO", T.s("spo"))):
                    s = d.get(algo)
                    if not s:
                        continue
                    pts = [plot.xy(x, y) for x, y in s]
                    gfx.polyline(surf, col, pts, 2)
                    lx, ly = pts[-1]
                    for (x, y), p in list(zip(s, pts))[::12]:
                        self.hits.circle(p, 3, tip(f"{skl} · {acl} · {algo}", [(fmt(y, 2), f"평균 보상 @ {fmt(x, 1)}M", col)],
                                                   "R/data/curve_skill_l1.csv"), hit_r=8)
                if i == 2 and j == 0:
                    legend(surf, r.right - 20, r.y + 30, [("SPO", T.s("spo"), "line"), ("PPO", T.s("ppo"), "line")], 13,
                           anchor="right")

    # ------------------------------------------------------------------ Table I win rate every 5M
    def v_stage(self, surf, area):
        st = self.c.get("stage") or {}
        L = pygame.Rect(area.x, area.y, CW, area.h)
        gfx.card(surf, L, 18)
        self.chart_title(surf, L.x + 32, L.y + 26, "Table I 3대3 승률 (JAX 1,000판), 5M 지휘 스텝마다",
                         "선 하나 = 시드 하나 · 굵은 선 = 방식별 평균")
        fams = [("HH", "MA-SPO 공개 코드식 (s2–s8)", T.s("spo")), ("RL", "MA-SPO RLlib식 (s1–s10)", mix(T.card, T.s("spo"), 0.5)),
                ("D1b", "D1b (s1–s3)", T.s("d1b"))]
        legend(surf, L.right - 32, L.y + 34, [(lab, c, "line") for _, lab, c in fams], 14, anchor="right")
        plot = Plot((L.x + 90, L.y + 116, CW - 300, L.h - 190), (5, 30), (50, 100))
        plot.grid_y(surf, [50, 60, 70, 80, 90, 100], lambda v: fmt(v, 0))
        plot.grid_x(surf, [5, 10, 15, 20, 25, 30], lambda v: f"{int(v)}M", lines=False)
        labels = []
        for fk, lab, col in fams:
            series = st.get(fk) or {}
            for tag, s in series.items():
                pts = [plot.xy(x, y) for x, y in s]
                gfx.polyline(surf, mix(T.card, col, 0.45), pts, 2)
                for (x, y), p in zip(s, pts):
                    self.hits.circle(p, 3, tip(f"{tag}", [(f"{fmt(y, 1)}%", f"{x}M 스텝", col)], "final.json › curves." + fk),
                                     hl=("line", pts), hit_r=8)
            steps = sorted({x for s in series.values() for x, _ in s})
            means = []
            for x in steps:
                vals = [y for s in series.values() for xx, y in s if xx == x]
                if vals:
                    means.append((x, sum(vals) / len(vals)))
            mp = [plot.xy(x, y) for x, y in means]
            gfx.polyline(surf, col, mp, 4)
            if mp:
                short = {"HH": "공개 코드식", "RL": "RLlib식", "D1b": "D1b"}[fk]
                labels.append((mp[-1][0], mp[-1][1], f"{short} 평균 {fmt(means[-1][1], 1)}", "bold", T.ink))
        end_labels(surf, labels, 22, 14, 12)

    # ------------------------------------------------------------------ skill curriculum L1-L4
    def v_level(self, surf, area):
        sk = self.c.get("skills") or {}
        tasks = [("cannon", "공격 (cannon)"), ("track", "교전 (track)"), ("escape", "방어 (escape)")]
        acs = [("f16", "F-16"), ("A4", "A-4")]
        gap = 20
        cw = (CW - 2 * gap) // 3
        ch = (area.h - gap) // 2
        mets = [("opp_killed", "상대 격추", T.s("blue")), ("agent_killed", "격추당함", T.s("red")),
                ("agent_crashed", "자기 추락", T.s("geo"))]
        for j, (ac, acl) in enumerate(acs):
            for i, (tk, tl) in enumerate(tasks):
                r = pygame.Rect(area.x + i * (cw + gap), area.y + j * (ch + gap), cw, ch)
                gfx.card(surf, r, 16)
                text.draw(surf, f"{tl} · {acl}", (r.x + 24, r.y + 20), 17, T.ink, "semibold")
                plot = Plot((r.x + 56, r.y + 70, cw - 84, ch - 122), (-0.5, 3.5), (0, 100))
                plot.grid_y(surf, [0, 25, 50, 75, 100], lambda v: fmt(v, 0), size=13)
                for lv in range(4):
                    e = sk.get(f"{tk}_L{lv + 1}_{ac}")
                    cx = plot.x(lv)
                    text.draw(surf, f"L{lv + 1}", (cx, plot.rect.bottom + 10), 13, T.ink2, anchor="midtop")
                    if not e:
                        continue
                    for m, (key, lab, col) in enumerate(mets):
                        v = e.get(key, 0)
                        x0 = cx - 27 + m * 18
                        gfx.vbar(surf, col, x0, x0 + 15, plot.y(0), plot.y(v), 3)
                        self.hits.rect(pygame.Rect(x0, plot.y(max(v, 4)), 15, plot.y(0) - plot.y(max(v, 4))),
                                       tip(f"{tl} {acl} L{lv + 1}", [(f"{fmt(e.get(k_, 0), 1)}%", l_, c_, "rect") for k_, l_, c_ in mets] +
                                           [(fmt(e.get("reward"), 2), "평균 보상", None), (f"{fmt(e.get('steps_M'), 1)}M", "학습 걸음", None)],
                                           f"thesis_data.json › skills.{tk}_L{lv + 1}_{ac}"))
                if i == 2 and j == 0:
                    legend(surf, r.right - 18, r.y + 30, [(lab, col, "rect") for _, lab, col in mets], 12, 12, anchor="right")
    def variants(self):
        def s(v):
            def f():
                self.view.set(v, notify=False)
            return f
        return [(v, s(v)) for v, _ in VIEWS]

    def table(self):
        v = self.view.value
        if v == "level":
            sk = self.c.get("skills") or {}
            rows = [[k, fmt(e.get("opp_killed"), 1), fmt(e.get("agent_killed"), 1), fmt(e.get("agent_crashed"), 1),
                     fmt(e.get("reward"), 2), fmt(e.get("steps_M"), 1)] for k, e in sk.items()]
            return ("스킬 커리큘럼 (thesis_data.json › skills)", ["스킬", "상대 격추 %", "격추당함 %", "자기 추락 %", "보상", "걸음 M"], rows)
        if v == "stage":
            rows = []
            for fk, series in (self.c.get("stage") or {}).items():
                for tag, s_ in series.items():
                    rows.append([tag] + [fmt(y, 1) for _, y in s_])
            return ("5M마다 Table I 3대3 JAX 승률 (%)", ["지휘관", "5M", "10M", "15M", "20M", "25M", "30M"], rows)
        cmd = self.c.get("cmd") or {}
        rows = []
        for algo, rs in cmd.items():
            for rw in rs[::24] + [rs[-1]]:
                rows.append([algo, fmt(rw["step_M"], 2), int(rw["n_runs"]), fmt(rw["reward_mean"], 3), fmt(rw["net_kills_mean"], 3)])
        return ("지휘관 학습 곡선 (3M 간격 표본)", ["알고리즘", "스텝 M", "실행", "평균 보상", "격추 − 손실"], rows)
