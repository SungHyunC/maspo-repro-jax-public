"""01 Overview: headline KPIs and the pipeline diagram."""
from __future__ import annotations

import math

import pygame

from .. import anim, gfx, text
from ..chart import fmt, pfmt, pp, sci, tip
from ..layout import CW, X0
from ..theme import T, mix
from .base import Page
from .common import tile


class Overview(Page):
    key = "overview"
    nav = "개요"
    nav_en = "Overview"
    title = "MA-SPO 계층형 공중전 재현 연구"
    title_en = "Overview"
    takeaway = "논문의 핵심 주장(계층 구조, MA-SPO > MA-PPO)은 재현되었고, 수치 차이는 시드·탄약 규칙·추락에서 나온다"
    subtitle = ("Reproduction of Selmonaj et al. (IEEE ICA 2025): JAX port of JSBSim + HHMARL, 56 commanders, "
                "2.7 M evaluated battles")

    def build(self):
        self.o = self.D.overview()
        self.sp = self.D.speed()
        se = self.D.sim_equiv()
        self.lock = se["lock"]
        self.fdm = se["fdm"]
        self.skills = self.D.num("B.count.skill_libraries")
        self.battles_per = self.D.num("D.battles.jsbsim")
        self.sources = self.o["src"] + ["numbers.json › B.count.skill_libraries, C.fdm.max_alt_err_ft, D.battles.*"]
        self.flow_t0 = anim.now()

    def draw_static(self, surf, area):
        o = self.o
        gap = 24
        tw = (CW - 3 * gap) // 4
        th = 196
        y = area.y
        spo = o["spo_jsb"]
        paper = o["paper_spo"]
        # 1. hero tile: our MA-SPO in JSBSim
        r = pygame.Rect(X0, y, tw, th)
        gfx.card(surf, r, 18)
        text.draw(surf, f"MA-SPO 승률 (%) · JSBSim · 시드 {o['n_seeds']}개", (r.x + 28, r.y + 26), 15, T.muted, "semibold")
        xx = r.x + 28
        for i, (lab, v, pv) in enumerate(zip(("3대3", "5대5", "10대10"), spo, paper)):
            cx = xx + i * ((tw - 56) // 3)
            rr = text.draw(surf, fmt(v, 1), (cx, r.y + 56), 40, T.ink, "bold")
            text.draw(surf, lab, (cx, rr.bottom + 6), 14, T.muted, "medium")
            text.draw(surf, f"논문 {pv}", (cx, rr.bottom + 28), 14, T.ink2, "medium")
            self.hits.rect(pygame.Rect(cx - 6, r.y + 54, (tw - 56) // 3, 110),
                           tip(f"MA-SPO {lab} (JSBSim)", [(fmt(v, 1) + "%", "재현 평균 (지휘관 28개)", T.s("spo")),
                                                          (f"{pv}%", "논문 Table I", T.s("paper"))],
                               "numbers.json › D.t1.all.spo.jsbsim, A.paper.spo.win"))
        text.draw(surf, f"3대3 시드 범위 {fmt(o['seed_range_3'][0], 0)}–{fmt(o['seed_range_3'][1], 0)}% 안에 논문 값",
                  (r.x + 28, r.bottom - 34), 14, T.muted)
        # 2. gap
        r2 = pygame.Rect(X0 + (tw + gap), y, tw, th)
        g = o["gap_jsb"]
        tile(surf, r2, "MA-SPO − MA-PPO · JSBSim", f"+{fmt(min(g), 1)} ~ +{fmt(max(g), 1)}%p",
             "3대3 · 5대5 · 10대10 모두 MA-SPO가 높다", value_size=40,
             sub2=f"순열 검정 {pfmt(o['gap_p'][0])} 이하 · 28 대 28")
        self.hits.rect(r2, tip("MA-SPO − MA-PPO (JSBSim)", [(pp(v), f"{s}대{s}  {pfmt(p)}", T.s("spo"))
                                                             for v, s, p in zip(g, (3, 5, 10), o["gap_p"])],
                               "numbers.json › D.spo_minus_ppo.all.jsbsim.* (순열 검정 200,000회)"))
        # 3. equivalence
        r3 = pygame.Rect(X0 + 2 * (tw + gap), y, tw, th)
        tile(surf, r3, "두 시뮬레이터의 승률 차 (JSBSim − JAX)", f"{fmt(o['sim_mean'], 2)}%p",
             f"{o['sim_pairs']}쌍 · TOST ±{fmt(o['sim_tost'], 2)}%p로 동등", value_size=40,
             sub2=f"95% CI {fmt(o['sim_ci95'][0], 2)} … {fmt(o['sim_ci95'][1], 2)}%p")
        self.hits.rect(r3, tip("시뮬레이터 동등성", [(f"{fmt(o['sim_mean'], 2)}%p", "평균 차", T.s("jsbsim")),
                                                 (f"±{fmt(o['sim_tost'], 2)}%p", "TOST 동등 한계", None),
                                                 (str(o["sim_pairs"]), "지휘관-크기 쌍", None)],
                               "numbers.json › C.sim2sim.all.*"))
        # 4. speed
        r4 = pygame.Rect(X0 + 3 * (tw + gap), y, tw, th)
        days = o["cpu_days"]
        tile(surf, r4, "지휘관 1개 학습 (30M 지휘 스텝)", f"{fmt(days[0], 0)}일 → {fmt(o['gpu_h'], 0)}시간",
             f"CPU 32코어 → A100 MIG 1조각 · 약 {fmt(o['speedup'], 0)}배", value_size=40,
             sub2="같은 공개 코드식 업데이트, 같은 v4 설정")
        self.hits.rect(r4, tip("학습 속도", [(f"{fmt(days[0], 1)}–{fmt(days[1], 1)}일", "저자 코드 CPU (환산)", T.s("jsbsim")),
                                          (f"{fmt(o['gpu_h'], 1)}시간", "JAX, A100 1g 조각", T.s("jax"))],
                               "numbers.json › B.cpu.cmd_v4.days_30M, B.gpu.cmd_x.1g.hours_30M, B.speedup.cmd_1g_vs_cpu"))

        # ---------------------------------------------------------------- pipeline
        py = y + th + 30
        ph = 330
        pr = pygame.Rect(X0, py, CW, ph)
        gfx.card(surf, pr, 18)
        self.chart_title(surf, pr.x + 32, pr.y + 26, "연구 파이프라인", "Pipeline: from the authors' CPU code to "
                                                                    "multi-seed evaluation in both simulators")
        lock_eps = self.lock.get("episodes") if self.lock else None
        nodes = [
            ("저자 코드", "JSBSim + HHMARL", "공개 코드 · CPU 32코어", "base"),
            ("JAX 이식", "F-16 · A-4 비행역학", "float64 물리 · GPU 병렬", "jax"),
            ("동등성 5단계", f"비행역학 오차 {sci(self.fdm.get('max_alt_err_ft')) if self.fdm.get('max_alt_err_ft') else '–'} ft",
             f"{o['sim_pairs']}쌍 · TOST ±{fmt(o['sim_tost'], 2)}%p", "jsbsim"),
            ("스킬 학습", "공격 · 교전 · 방어", f"L1–L4 × 2기종 = {self._skills()}개", "safe"),
            ("지휘관 학습", "MA-SPO 28 + MA-PPO 28", "1.5초마다 옵션 선택", "spo"),
            ("평가 · 분석", f"{fmt(o['battles'], 0)}판", "JAX + JSBSim 재평가", "ppo"),
        ]
        n = len(nodes)
        left, right = pr.x + 130, pr.right - 130
        cy = pr.y + 150
        step = (right - left) / (n - 1)
        self.node_pos = []
        for i, (t1, t2, t3, col) in enumerate(nodes):
            cx = left + i * step
            self.node_pos.append((cx, cy))
            if i < n - 1:
                x0, x1 = cx + 46, cx + step - 46
                pygame.draw.line(surf, T.grid, (x0, cy), (x1, cy), 3)
                gfx.arrow_head(surf, T.axis, (x1 + 2, cy), 0, 11)
        for i, (t1, t2, t3, col) in enumerate(nodes):
            cx, cyy = self.node_pos[i]
            c = T.s(col)
            gfx.dot(surf, mix(T.card, c, 0.16), (cx, cyy), 40)
            gfx.dot(surf, c, (cx, cyy), 28)
            text.draw(surf, str(i + 1), (cx, cyy), 22, (255, 255, 255), "bold", anchor="center")
            text.draw(surf, t1, (cx, cyy + 58), 19, T.ink, "bold", anchor="midtop")
            text.draw(surf, t2, (cx, cyy + 88), 15, T.ink2, "medium", anchor="midtop")
            text.draw(surf, t3, (cx, cyy + 112), 14, T.muted, anchor="midtop")
            self.hits.circle((cx, cyy), 30, tip(f"{i + 1}. {t1}", [(t2, "", c), (t3, "", None)]), key=i)
        # ---------------------------------------------------------------- bottom row
        by = py + ph + 30
        bh = area.bottom - by
        bw = (CW - 2 * gap) // 3
        fc = o["fc_jsb"]
        fcw = [v[0] for v in fc if v]
        tile(surf, (X0, by, bw, bh), "계층 구조가 핵심 · FC-SPO (평면)",
             f"{fmt(min(fcw), 1)}–{fmt(max(fcw), 1)}%" if fcw else "데이터 없음",
             "계층 없이 학습한 정책은 JSBSim에서 거의 이기지 못한다 (논문 0%)", value_size=38, accent=T.s("fc"))
        sr = o["seed_range_3"]
        tile(surf, (X0 + bw + gap, by, bw, bh), "결과를 가장 크게 좌우한 것: 학습 시드",
             f"{fmt(sr[0], 0)}–{fmt(sr[1], 0)}%", "MA-SPO 3대3 JSBSim 승률의 시드 범위. 다음은 탄약 규칙, 고도 한계 추락",
             value_size=38, accent=T.s("spo"))
        pl = o["planner_jsb"] or {}
        dv = o["devices_jsb"] or {}
        rr = pygame.Rect(X0 + 2 * (bw + gap), by, bw, bh)
        tile(surf, rr, "재현을 넘어서 · 재학습 없이 시험 때만",
             f"{fmt(pl.get('off'), 1)} → {fmt(pl.get('on'), 1)}%",
             f"미리 보기 플래너 (JSBSim 3대3). 안전 장치는 {fmt(dv.get('none'), 1)} → {fmt(dv.get('all3'), 1)}%",
             value_size=38, accent=T.s("planner"), sub2="재현 결과와 별개: 전체 상태와 시뮬레이터를 모델로 씀")

    def _sci(self, v):
        if v is None:
            return "–"
        e = int(math.floor(math.log10(abs(v))))
        return f"10{str(e).translate(str.maketrans('0123456789-', '⁰¹²³⁴⁵⁶⁷⁸⁹⁻'))}"

    def _skills(self):
        s = self.skills
        if isinstance(s, dict):
            return s.get("GPU(JAX) runs_v4", "–")
        return "–"

    def draw_dynamic(self, surf, mouse, hover):
        if not getattr(self, "node_pos", None):
            return
        t = (anim.now() - self.flow_t0) if not anim.INSTANT else 0.35
        for i in range(len(self.node_pos) - 1):
            (x0, y0), (x1, _) = self.node_pos[i], self.node_pos[i + 1]
            a, b = x0 + 46, x1 - 50
            for k in range(2):
                f = ((t * 0.32) + k * 0.5 + i * 0.13) % 1.0
                x = a + (b - a) * f
                alpha = math.sin(math.pi * f)
                gfx.dot(surf, mix(T.card, T.accent, 0.35 + 0.65 * alpha), (x, y0), 4.5)

    def live(self):
        return False

    def table(self):
        o = self.o
        rows = [["MA-SPO 승률 JSBSim (%)"] + [fmt(v, 1) for v in o["spo_jsb"]],
                ["MA-PPO 승률 JSBSim (%)"] + [fmt(v, 1) for v in o["ppo_jsb"]],
                ["논문 MA-SPO (%)"] + [str(v) for v in o["paper_spo"]],
                ["MA-SPO − MA-PPO (%p)"] + [fmt(v, 1, True) for v in o["gap_jsb"]],
                ["FC-SPO JSBSim 승률 (%)"] + [fmt(v[0], 1) if v else "–" for v in o["fc_jsb"]]]
        return ("개요", ["항목", "3대3", "5대5", "10대10"], rows)
