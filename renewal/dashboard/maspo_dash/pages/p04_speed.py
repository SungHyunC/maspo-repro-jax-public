"""04 Speed and cost: CPU author code vs JAX on one GPU slice."""
from __future__ import annotations

import pygame

from .. import gfx, text
from ..chart import Plot, fmt, legend, tip, ticks
from ..layout import CW, X0
from ..theme import T, mix
from .base import Page
from .common import note


class Speed(Page):
    key = "speed"
    nav = "속도와 비용"
    nav_en = "Speed & cost"
    title = "JAX 이식으로 얼마나 빨라졌나"
    title_en = "Speed & cost"
    takeaway = "지휘관 하나를 학습하는 데 CPU 32코어로 약 6일 걸리던 것이 GPU 조각 하나로 약 21시간 (약 7배)"
    subtitle = ("Same public-code update and v4 configuration; CPU times are measured speeds converted to 30M commander "
                "steps, JAX times are measured.")

    def build(self):
        self.s = self.D.speed()
        self.sources = self.s["src"]

    def draw_static(self, surf, area):
        s = self.s
        gap = 24
        lw = 880
        top_h = 380
        # ---------------------------------------------------------------- A: hours per commander
        A = pygame.Rect(X0, area.y, lw, top_h)
        gfx.card(surf, A, 18)
        self.chart_title(surf, A.x + 32, A.y + 26, "지휘관 1개 학습 시간 (30M 지휘 스텝)", "시간 (h) · 막대 끝 숫자 = 시간")
        pv = s["paper_vs"] or {}
        lo, hi = (s["cpu_h30"] or [None, None])
        rows = [
            ("논문이 적은 값", "RLlib, 32코어 3.6 GHz CPU (서술)", pv.get("paper_h_per_commander"), None, T.s("paper"), "paper"),
            ("저자 공개 코드 · CPU 32코어", "실측 속도 55–58 스텝/s를 30M으로 환산", (lo + hi) / 2 if lo else None, (lo, hi),
             T.s("jsbsim"), "cpu"),
            ("JAX · A100 MIG 1조각 (공개 코드식)", "실측 · 중앙 속도 395 스텝/s", s["gpu_h30"], None, T.s("jax"), "gpu"),
            ("JAX · A100 MIG 1조각 (RLlib식)", "실측 · 중앙 속도 371 스텝/s", s["gpu_rl_h30"], None, mix(T.s("jax"), T.card, 0.35), "gpu2"),
        ]
        plot = Plot((A.x + 330, A.y + 108, lw - 330 - 110, 4 * 58), (0, 160), (0, 4))
        plot.grid_x(surf, [0, 40, 80, 120, 160], lambda v: fmt(v, 0), lines=True)
        for i, (lab, sub, v, rng, col, kind) in enumerate(rows):
            y = plot.rect.y + i * 58 + 8
            text.draw(surf, lab, (A.x + 32, y + 2), 16, T.ink, "semibold")
            text.draw(surf, sub, (A.x + 32, y + 24), 13, T.muted)
            if v is None:
                text.draw(surf, "데이터 없음", (plot.rect.x + 8, y + 14), 14, T.muted, anchor="midleft")
                continue
            x1 = plot.x(v)
            if kind == "paper":
                gfx.rrect_outline(surf, col, pygame.Rect(plot.rect.x, y + 4, x1 - plot.rect.x, 22), 4, 2)
                lbl = f"최대 {fmt(v, 0)} h"
            else:
                gfx.hbar(surf, col, y + 4, y + 26, plot.rect.x, x1, 4)
                lbl = f"{fmt(v, 1)} h" if kind != "cpu" else f"{rng[0]}–{rng[1]} h"
            if rng:
                xa, xb = plot.x(rng[0]), plot.x(rng[1])
                pygame.draw.line(surf, T.ink, (xa, y + 15), (xb, y + 15), 2)
                pygame.draw.line(surf, T.ink, (xa, y + 8), (xa, y + 22), 2)
                pygame.draw.line(surf, T.ink, (xb, y + 8), (xb, y + 22), 2)
                x1 = max(x1, xb)
            text.draw(surf, lbl, (x1 + 10, y + 15), 16, T.ink, "bold", anchor="midleft", tabular=True)
            self.hits.rect(pygame.Rect(A.x + 24, y - 4, lw - 48, 52), tip(lab, [(lbl, sub, col, "rect")],
                                                                          "numbers.json › B.paper_vs_public_cpu, "
                                                                          "B.cpu.cmd_v4.hours_30M, B.gpu.cmd_*.1g.hours_30M"))
        text.draw(surf, f"≈ {fmt(s['speedup'], 0)}배 (공개 코드식) · {fmt(s['speedup_rl'], 1)}배 (RLlib식)",
                  (A.right - 32, A.y + 30), 22, T.ink, "bold", anchor="topright")
        # ---------------------------------------------------------------- B: steps per second by device
        B = pygame.Rect(X0 + lw + gap, area.y, CW - lw - gap, top_h)
        gfx.card(surf, B, 18)
        self.chart_title(surf, B.x + 28, B.y + 26, "지휘관 학습 속도", "지휘 스텝/초 · 학습 단계별 중앙값 (막대) · 사분위 (선)")
        devs = [("A100 1g", "1g"), ("A100 2g", "2g"), ("A100 3g", "3g"), ("RTX PRO 6000", "rtx")]
        bp = Plot((B.x + 70, B.y + 104, B.w - 170, 196), (-0.5, 3.5), (0, 500))
        bp.grid_y(surf, [0, 100, 200, 300, 400, 500], lambda v: fmt(v, 0))
        cpu = s["cpu_sps"] or []
        for i, (lab, k) in enumerate(devs):
            cx = bp.x(i)
            for j, (src, col, name) in enumerate(((s["gpu_x"], T.s("jax"), "공개 코드식"),
                                                  (s["gpu_rl"], mix(T.s("jax"), T.card, 0.4), "RLlib식"))):
                d = (src or {}).get(k)
                if not d:
                    continue
                x0 = cx - 34 + j * 36
                gfx.vbar(surf, col, x0, x0 + 32, bp.y(0), bp.y(d["median"]), 4)
                pygame.draw.line(surf, T.ink, (x0 + 16, bp.y(d["p25"])), (x0 + 16, bp.y(d["p75"])), 2)
                self.hits.rect(pygame.Rect(x0, bp.y(d["max"]) - 6, 32, bp.y(0) - bp.y(d["max"]) + 6),
                               tip(f"{lab} · {name} 학습기", [(f"{d['median']}", "중앙값 (지휘 스텝/초)", col, "rect"),
                                                            (f"{d['p25']}–{d['p75']}", "사분위", None),
                                                            (f"{d['stages']}", "학습 단계 수", None)],
                                   f"numbers.json › B.gpu.cmd_{'x' if j == 0 else 'rl'}.{k}.steps_per_s"))
            text.draw(surf, lab, (cx, bp.rect.bottom + 12), 14, T.ink2, anchor="midtop")
        if cpu:
            cm = sum(cpu) / len(cpu)
            yy = bp.y(cm)
            gfx.dashed(surf, T.s("jsbsim"), [(bp.rect.left, yy), (bp.rect.right + 8, yy)], 2, 7, 5)
            text.draw(surf, "CPU", (bp.rect.right + 14, yy - 10), 13, T.ink2, "semibold", anchor="midleft")
            text.draw(surf, f"{fmt(min(cpu), 0)}–{fmt(max(cpu), 0)}", (bp.rect.right + 14, yy + 8), 13, T.ink2, anchor="midleft",
                      tabular=True)
            self.hits.rect(pygame.Rect(bp.rect.left, yy - 5, bp.rect.w + 60, 10),
                           tip("저자 코드 CPU 32코어", [(" / ".join(fmt(v, 1) for v in cpu), "지휘 스텝/초 (시드 3개)", T.s("jsbsim"))],
                               "numbers.json › B.cpu.cmd_v4.steps_per_s"))
        legend(surf, B.x + 28, B.bottom - 30, [("공개 코드식 학습기", T.s("jax"), "rect"),
                                                ("RLlib식 학습기", mix(T.s("jax"), T.card, 0.4), "rect"),
                                                ("CPU", T.s("jsbsim"), "dash")], 14, 20)
        # ---------------------------------------------------------------- bottom row
        by = area.y + top_h + gap
        bh = area.bottom - by
        bw = (CW - 2 * gap) // 3
        # C: evaluation
        C = pygame.Rect(X0, by, bw, bh)
        gfx.card(surf, C, 18)
        self.chart_title(surf, C.x + 28, C.y + 26, "Table I 평가 · 3대3 1판당", "벽시계 시간 (초), 중앙값")
        vals = [("JSBSim · CPU 8코어", s["eval_jsb"], T.s("jsbsim")), ("JAX · GPU 조각 1개", s["eval_jax"], T.s("jax"))]
        ep = Plot((C.x + 28, C.y + 110, bw - 150, 120), (0, 4), (0, 2))
        for i, (lab, v, col) in enumerate(vals):
            y = ep.rect.y + i * 62
            text.draw(surf, lab, (C.x + 28, y), 15, T.ink2, "medium")
            if v is None:
                continue
            gfx.hbar(surf, col, y + 24, y + 46, ep.rect.x, ep.x(v), 4)
            text.draw(surf, f"{fmt(v, 2)} s", (ep.x(v) + 10, y + 35), 16, T.ink, "bold", anchor="midleft", tabular=True)
            self.hits.rect(pygame.Rect(C.x + 20, y - 4, bw - 40, 56), tip(lab, [(f"{fmt(v, 2)} s", "1판당 (3대3)", col, "rect")],
                                                                           "numbers.json › B.eval.*_s_per_battle_3v3"))
        thr = self.D.num("B.eval.jax_aircraft_steps_per_s_3v3") or {}
        if thr:
            text.draw(surf, f"JAX 처리량: 초당 기체-결정 {fmt(thr.get('median'), 0)}개", (C.x + 28, ep.rect.y + 138), 15, T.ink,
                      "semibold", tabular=True)
            text.draw(surf, f"중앙값 · 범위 {fmt(thr.get('min'), 0)}–{fmt(thr.get('max'), 0)} · 결과 파일 {thr.get('files', '–')}개",
                      (C.x + 28, ep.rect.y + 162), 13, T.muted, tabular=True)
        if s["eval_jsb"] and s["eval_jax"]:
            text.draw(surf, f"{fmt(s['eval_speedup'], 0)}배", (C.right - 28, C.y + 26), 30, T.ink, "bold", anchor="topright")
            text.draw_wrapped(surf, f"1,000판으로 환산하면 JSBSim 약 {fmt(s['eval_jsb'] * 1000 / 60, 0)}분, JAX 약 "
                                    f"{fmt(s['eval_jax'] * 1000 / 60, 1)}분 (JAX는 컴파일 포함, 1,000판 동시)",
                              (C.x + 28, C.bottom - 74), 14, T.muted, bw - 56, line_h=20)
        # D: skills
        Dr = pygame.Rect(X0 + bw + gap, by, bw, bh)
        gfx.card(surf, Dr, 18)
        self.chart_title(surf, Dr.x + 28, Dr.y + 26, "스킬 한 단계 (30M 걸음)", "학습 시간 (h), 중앙값")
        sc = s["skill_cpu_h"] or [None, None, None]
        a4, f16 = s["skill_gpu_a4"] or {}, s["skill_gpu_f16"] or {}
        vals = [("저자 코드 · CPU (6개 동시)", sc[1], T.s("jsbsim"), f"{fmt(sc[0], 1)}–{fmt(sc[2], 1)} h 범위"),
                ("JAX · A100 1g · A-4", (a4.get("median") or 0) / 60, T.s("jax"), f"{a4.get('levels', '–')}단계"),
                ("JAX · A100 1g · F-16", (f16.get("median") or 0) / 60, mix(T.s("jax"), T.card, 0.35), f"{f16.get('levels', '–')}단계")]
        sp = Plot((Dr.x + 28, Dr.y + 104, bw - 150, 160), (0, 28), (0, 3))
        for i, (lab, v, col, note_) in enumerate(vals):
            y = sp.rect.y + i * 52
            text.draw(surf, lab, (Dr.x + 28, y), 14, T.ink2, "medium")
            if not v:
                continue
            gfx.hbar(surf, col, y + 22, y + 40, sp.rect.x, sp.x(v), 4)
            text.draw(surf, f"{fmt(v, 1)} h", (sp.x(v) + 10, y + 31), 15, T.ink, "bold", anchor="midleft", tabular=True)
            self.hits.rect(pygame.Rect(Dr.x + 20, y - 4, bw - 40, 48), tip(lab, [(f"{fmt(v, 2)} h", note_, col, "rect")],
                                                                            "numbers.json › B.cpu.skill_v4.hours_per_level, "
                                                                            "B.gpu.skill.1g.*.min_per_level"))
        text.draw(surf, f"{fmt(s['skill_speedup'], 1)}배", (Dr.right - 28, Dr.y + 26), 30, T.ink, "bold", anchor="topright")
        # E: GPU budget
        E = pygame.Rect(X0 + 2 * (bw + gap), by, bw, bh)
        gfx.card(surf, E, 18)
        self.chart_title(surf, E.x + 28, E.y + 26, f"GPU 사용량 ≈ {fmt(s['total_h'], 0)} 조각-시간",
                         f"학습 {fmt(s['train_total'], 0)} + JAX 평가 약 {fmt(s['eval_h'], 0)} (대략, 백 단위)")
        parts = [("v4 지휘관", s["train_v4_cmd"], T.s("spo")), ("v4 스킬", s["train_v4_skill"], T.s("safe")),
                 ("v3 시기", (s["train_v3_cmd"] or 0) + (s["train_v3_skill"] or 0), T.s("fc")),
                 ("JAX 평가", s["eval_h"], T.s("jax"))]
        tot = sum(p[1] or 0 for p in parts)
        x = E.x + 28
        y = E.y + 112
        wbar = bw - 56
        for lab, v, col in parts:
            w = int(wbar * (v or 0) / tot) if tot else 0
            gfx.rrect(surf, col, pygame.Rect(x, y, max(2, w - 2), 30), 4)
            self.hits.rect(pygame.Rect(x, y, max(2, w - 2), 30), tip(lab, [(f"{fmt(v, 0)} h", "조각-시간", col, "rect")],
                                                                     "numbers.json › B.gpu.train_hours.*, B.gpu.eval_hours_jax_approx"))
            x += w
        yy = y + 48
        for i, (lab, v, col) in enumerate(parts):
            cx = E.x + 28 + (i % 2) * (wbar // 2)
            cy = yy + (i // 2) * 28
            gfx.rrect(surf, col, pygame.Rect(cx, cy + 3, 12, 12), 3)
            text.draw(surf, f"{lab} {fmt(v, 0)}", (cx + 20, cy), 14, T.ink2, tabular=True)
        bd = s["by_device"] or {}
        text.draw(surf, "지휘관 학습 단계 시간 (GPU 종류별, h)", (E.x + 28, yy + 72), 13, T.muted, "semibold")
        text.draw_wrapped(surf, " · ".join(f"{k.split(' ')[0]} {k.split(' ')[1] if ' ' in k else ''} {fmt(v, 0)}".replace("  ", " ")
                                           for k, v in bd.items()), (E.x + 28, yy + 94), 14, T.ink2, wbar, line_h=20)

    def table(self):
        s = self.s
        rows = [["CPU 지휘관 학습 속도 (스텝/s)", ", ".join(fmt(v, 1) for v in s["cpu_sps"] or [])],
                ["CPU 30M 환산 (h)", "–".join(str(v) for v in s["cpu_h30"] or [])],
                ["JAX 1g 30M (h)", fmt(s["gpu_h30"], 1)], ["학습 속도비", fmt(s["speedup"], 1)],
                ["평가 1판당 JSBSim / JAX (s)", f"{fmt(s['eval_jsb'], 2)} / {fmt(s['eval_jax'], 2)}"],
                ["GPU 학습 시간 합 (h)", fmt(s["train_total"], 0)], ["GPU 합계 대략 (h)", fmt(s["total_h"], 0)]]
        return ("속도와 비용", ["항목", "값"], rows)
