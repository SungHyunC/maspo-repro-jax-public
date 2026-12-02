"""03 Simulator equivalence in five steps (JAX port vs JSBSim)."""
from __future__ import annotations

import math

import pygame

from .. import gfx, text
from ..chart import Plot, fmt, legend, log_ticks, pfmt, sci, tip, ticks
from ..layout import CHART_BOTTOM, CTRL_Y, CW, X0
from ..theme import T, mix
from ..widgets import Segmented, Stepper
from .base import Page
from .common import note, status_badge

STEPS = ["비행역학", "lock-step 환경", "학습 업데이트 1회", "같은 정책 평가", "학습 결과"]
STEP_TAKE = [
    "같은 조종 입력이면 두 시뮬레이터의 비행이 반올림 오차 수준으로 같다. 늦게 벌어지는 것은 혼돈 때문이다",
    "같은 행동을 넣으면 스킬 환경 72판이 모두 같은 스텝에 같은 결과로 끝난다",
    "같은 데이터로 한 번 업데이트한 신경망 가중치가 2.4×10⁻⁷ 안에서 같다",
    "같은 지휘관을 두 시뮬레이터로 평가한 승률 차는 표본 오차뿐이다 (435쌍, TOST ±0.39%p)",
    "각 시뮬레이터에서 처음부터 학습한 정책의 성능 분포가 다르지 않다",
]


class SimEquiv(Page):
    key = "simequiv"
    nav = "시뮬레이터 동등성"
    nav_en = "Simulator equivalence"
    title = "JAX 이식과 JSBSim은 같은 시뮬레이터인가: 5단계 검증"
    title_en = "Simulator equivalence"
    subtitle = ("Chaotic flight cannot match trajectories forever, so equivalence is shown at five levels: dynamics, "
                "environment, update, evaluation, training.")

    def build(self):
        self.d = self.D.sim_equiv()
        self.sources = self.d["src"]
        self.step = Stepper(STEPS, 3, self._changed)
        self.ac = Segmented([("f16", "F-16"), ("A4", "A-4")], "f16", self._sub, "기체")
        self.tr = Segmented([("commander", "지휘관 학습기"), ("skill", "스킬 학습기")], "commander", self._sub, "학습기")
        self.controls = [self.step]

    @property
    def takeaway(self):
        return STEP_TAKE[self.step.value]

    def _changed(self, v):
        self.app.layer_key = None

    def _sub(self, v):
        self.app.layer_key = None

    def layout_controls(self):
        self.step.layout(X0, CTRL_Y - 6, CW)
        a = self.area
        w = self.ac.layout(0, 0)
        self.ac.layout(a.x + 1000 - 32 - w, a.y + 22)
        w = self.tr.layout(0, 0)
        self.tr.layout(a.x + CW - 32 - w, a.y + 22)

    @property
    def area(self):
        return pygame.Rect(X0, 300, CW, CHART_BOTTOM - 300)

    def sub_controls(self):
        return {0: [self.ac], 2: [self.tr]}.get(self.step.value, [])

    def draw_controls(self, surf, mouse):
        self.step.draw(surf, mouse)
        for c in self.sub_controls():
            c.draw(surf, mouse)

    def controls_event(self, e, mouse):
        if self.step.event(e, mouse):
            return True
        for c in self.sub_controls():
            if c.event(e, mouse):
                return True
        return False

    def on_event(self, e, mouse):
        if e.type == pygame.KEYDOWN and e.key in (pygame.K_DOWN, pygame.K_PERIOD):
            self.step.set(self.step.value + 1)
            return True
        if e.type == pygame.KEYDOWN and e.key in (pygame.K_UP, pygame.K_COMMA):
            self.step.set(self.step.value - 1)
            return True
        return False

    def controls_animating(self):
        return self.step.animating or self.ac.animating or self.tr.animating

    def static_key(self):
        return (self.step.value, self.ac.value, self.tr.value)

    def draw_static(self, surf, area):
        [self.s_fdm, self.s_lock, self.s_update, self.s_eval, self.s_train][self.step.value](surf, area)

    # ================================================================== step 1: flight dynamics
    def s_fdm(self, surf, area):
        lw = 1000
        L = pygame.Rect(area.x, area.y, lw, area.h)
        gfx.card(surf, L, 18)
        div = self.d["div"].get(self.ac.value)
        self.chart_title(surf, L.x + 32, L.y + 26, "60초 무작위 조종 비행 6개: 두 궤적 사이 거리",
                         "각 시각까지의 최대 거리 (ft, 로그 눈금) · 같은 출발 조건, 같은 조종 입력")
        if not div:
            self.missing(surf, L.inflate(-60, -120), "divergence_*.npz")
            return
        plot = Plot((L.x + 100, L.y + 150, lw - 150, L.h - 250), (0, 60), (1e-12, 1e3), ylog=True)
        yt = [1e-12, 1e-9, 1e-6, 1e-3, 1, 1e3]
        plot.grid_y(surf, yt, lambda v: sci(v, 0) if v != 1 else "1")
        plot.grid_x(surf, [0, 10, 20, 30, 40, 50, 60], lambda v: f"{int(v)}", lines=False)
        plot.xlabel(surf, "비행 시간 (초)", dy=36)
        y1 = plot.y(1.0)
        gfx.dashed(surf, T.muted, [(plot.rect.left, y1), (plot.rect.right, y1)], 1, 4, 4)
        text.draw(surf, "1 ft", (plot.rect.right - 4, y1 - 4), 13, T.muted, anchor="bottomright")
        import numpy as np
        t = div["t"]
        idx = list(range(0, len(t), 15)) + [len(t) - 1]
        cj, cs = T.s("jax"), T.s("jsbsim")
        if "env" not in div:
            div["env"] = {k: np.maximum.accumulate(np.asarray(div[k], dtype=float), axis=1) for k in ("jax", "jsb2")}
        plot.clip(surf)
        for ic in range(div["jax"].shape[0]):
            for key, col, dashed in (("jsb2", cs, True), ("jax", cj, False)):
                env = div["env"][key][ic]
                pts = [plot.xy(t[i], max(float(env[i]), 1.2e-12)) for i in idx]
                if dashed:
                    gfx.dashed(surf, mix(T.card, col, 0.85), pts, 2, 6, 4)
                else:
                    gfx.polyline(surf, mix(T.card, col, 0.9), pts, 2)
        plot.unclip(surf)
        legend(surf, L.x + 32, L.y + 104, [("JAX 대 JSBSim", cj, "line"),
                                            ("JSBSim 대 JSBSim(+10⁻⁹ ft/s 교란)", cs, "dash")], 15)
        self.div_plot = (plot, div)
        # crosshair hit area
        self.hits.rect(plot.rect, None, hl=("none",), key="xhair")
        # right panel
        R = pygame.Rect(area.x + lw + 24, area.y, CW - lw - 24, area.h)
        gfx.card(surf, R, 18)
        f = self.d["fdm"]
        x = R.x + 28
        y = R.y + 28
        text.draw(surf, "짧은 비행 10개 (3초, 100 Hz)", (x, y), 15, T.muted, "semibold")
        rr = text.draw(surf, sci(f["max_alt_err_ft"]) + " ft", (x, y + 28), 42, T.ink, "bold")
        text.draw(surf, f"고도 최대 오차 · 매 프레임 {f['variables']}개 변수 비교", (x, rr.bottom + 6), 15, T.ink2)
        y = rr.bottom + 52
        text.draw(surf, "변수별 최대 오차", (x, y), 15, T.muted, "semibold")
        bv = f.get("by_var") or {}
        labels = {"position/h-sl-ft": ("고도", "ft"), "velocities/u-fps": ("전진 속도", "ft/s"),
                  "attitude/pitch-rad": ("피치", "rad"), "aero/alpha-rad": ("받음각", "rad"),
                  "aero/qbar-psf": ("동압", "psf"), "propulsion/engine/thrust-lbs": ("추력", "lbf")}
        bp = Plot((x + 110, y + 34, R.w - 56 - 200, 6 * 34), (1e-16, 1e-6), (0, 6), xlog=True)
        for i, (k, v) in enumerate(bv.items()):
            yy = bp.rect.y + i * 34 + 8
            lab, unit = labels.get(k, (k, ""))
            text.draw(surf, lab, (x, yy + 9), 15, T.ink2, anchor="midleft")
            x1 = bp.x(v)
            gfx.hbar(surf, T.s("jax"), yy, yy + 18, bp.rect.x, x1, 4)
            text.draw(surf, f"{sci(v)} {unit}", (x1 + 8, yy + 9), 14, T.ink2, anchor="midleft", tabular=True)
            self.hits.rect(pygame.Rect(x, yy - 4, R.w - 56, 26), tip(f"{lab} ({k})", [(f"{sci(v)} {unit}", "최대 절대 오차",
                                                                                        T.s("jax"), "rect")]))
        y = bp.rect.bottom + 22
        dv = f.get("divergence") or {}
        body = (f"60초 비행 {dv.get('flights', '–')}개 중 JAX와 JSBSim이 1 ft 넘게 벌어진 것은 {dv.get('jax_jsbsim_over_1ft', '–')}개. "
                "같은 시각에 JSBSim 자신도 10⁻⁹ ft/s 교란만으로 벌어진다: "
                + "; ".join(c.replace("JAX-JSBSim", "JAX–JSBSim") for c in dv.get("cases", [])))
        nh = R.bottom - y - 24
        note(surf, (x, y, R.w - 56, nh), "혼돈이지 모델 오차가 아니다", body, T.s("jsbsim"))

    # ================================================================== step 2: lock-step environment
    def s_lock(self, surf, area):
        lk = self.d["lock"]
        cfg = lk.get("configs") or []
        lw = 1040
        L = pygame.Rect(area.x, area.y, lw, area.h)
        gfx.card(surf, L, 18)
        self.chart_title(surf, L.x + 32, L.y + 26, "스킬 환경 24개 설정 × 3판 (무작위 행동, 같은 입력)",
                         "칸마다: 같은 결과로 끝난 판 · 비교한 스텝 · 관측 최대 차 (정규화 단위)")
        if not cfg:
            self.missing(surf, L.inflate(-60, -140), "results_evidence/env_*.txt")
        tasks = [("cannon", "공격 (cannon)"), ("track", "교전 (track)"), ("escape", "방어 (escape)")]
        gx, gy = L.x + 190, L.y + 150
        cw, ch = (lw - 190 - 40) // 8, 150
        for j in range(8):
            lv, ac = j // 2 + 1, ("F-16", "A-4")[j % 2]
            text.draw(surf, f"L{lv} · {ac}", (gx + j * cw + cw // 2, gy - 14), 15, T.muted, "semibold", anchor="midbottom")
        for i, (tk, tl) in enumerate(tasks):
            text.draw(surf, tl, (L.x + 32, gy + i * (ch + 14) + ch // 2), 16, T.ink2, "semibold", anchor="midleft")
            for j in range(8):
                lv, ac = j // 2 + 1, ("f16", "A4")[j % 2]
                c = next((c for c in cfg if c["task"] == tk and c["level"] == lv and c["ac"] == ac), None)
                r = pygame.Rect(gx + j * cw + 4, gy + i * (ch + 14), cw - 8, ch)
                if c is None:
                    gfx.rrect(surf, T.hover, r, 12)
                    continue
                v = min(1.0, max(0.0, (math.log10(max(c["obs"], 1e-16)) + 16) / 14))
                fill = mix(T.card2, T.s("jax"), 0.08 + 0.32 * v)
                gfx.rrect(surf, fill, r, 12)
                ok = c["same_end"] == c["episodes"]
                status_badge(surf, (r.x + 12, r.y + 12), ok)
                text.draw(surf, f"{c['same_end']}/{c['episodes']}", (r.x + 42, r.y + 23), 17, T.ink, "bold", anchor="midleft",
                          tabular=True)
                text.draw(surf, f"{c['steps']:,} 스텝", (r.x + 12, r.y + 56), 14, T.ink2, tabular=True)
                text.draw(surf, sci(c["obs"]), (r.x + 12, r.y + 80), 15, T.ink, "semibold", tabular=True)
                if c["mismatch"]:
                    text.draw(surf, "10⁻⁴ 초과", (r.x + 12, r.y + 106), 13, T.muted)
                    text.draw(surf, f"{c['mismatch']}스텝", (r.x + 12, r.y + 124), 13, T.muted)
                self.hits.rect(r, tip(f"{tk} L{lv} {ac}", [(f"{c['same_end']}/{c['episodes']}", "같은 스텝·같은 결과로 끝난 판",
                                                            T.good, "dot"),
                                                           (f"{c['steps']:,}", "비교한 스텝", None),
                                                           (sci(c["obs"]), "관측 최대 차", None),
                                                           (str(c["mismatch"]), "관측 차 > 10⁻⁴ 스텝", None)],
                                      f"results_evidence/env_{tk}_L{lv}_{ac}.txt"))
        legend(surf, L.x + 32, L.bottom - 34, [("칸 색이 진할수록 관측 차가 크다 (그래도 결과는 같다)", mix(T.card2, T.s("jax"), 0.4), "rect")], 14)
        # right panel
        R = pygame.Rect(area.x + lw + 24, area.y, CW - lw - 24, area.h)
        gfx.card(surf, R, 18)
        x, y = R.x + 28, R.y + 28
        text.draw(surf, "같은 스텝, 같은 결과로 끝난 판", (x, y), 15, T.muted, "semibold")
        rr = text.draw(surf, str(lk.get("identical", "–")), (x, y + 28), 52, T.ink, "bold")
        text.draw(surf, f"비교한 스텝 {lk.get('steps', 0):,}개", (x, rr.bottom + 8), 16, T.ink2, tabular=True)
        y = rr.bottom + 60
        mm = lk.get("mismatched") or {}
        alt = mm.get("opponent_altitude_m_at_mismatch") or ["–", "–"]
        note(surf, (x, y, R.w - 56, 150), "관측이 10⁻⁴ 넘게 다른 스텝",
             f"{mm.get('steps', '–')}스텝 (F-16 L3–L4 설정). 모두 상대기가 지면 근처(고도 {alt[0]}–{alt[1]} m)에서 튕길 때이며, "
             f"그 판들도 끝나는 시점과 결과는 같다. 최대 관측 차 {lk.get('worst', '–')}.", T.s("jax"))
        y += 174
        cm = lk.get("commander") or {}
        text.draw(surf, "지휘관 환경 lock-step (3대3)", (x, y), 15, T.muted, "semibold")
        rr = text.draw(surf, f"{cm.get('identical_status', '–')}/{cm.get('battles', '–')}", (x, y + 28), 40, T.ink, "bold")
        text.draw(surf, f"지휘 스텝 {cm.get('commander_steps', '–')}개, 다른 스텝 {cm.get('mismatched_steps', '–')}개",
                  (x, rr.bottom + 8), 16, T.ink2)

    # ================================================================== step 3: one update
    def s_update(self, surf, area):
        tr = self.d["trainer"]
        secs = tr.get(self.tr.value) or []
        L = pygame.Rect(area.x, area.y, CW, area.h)
        gfx.card(surf, L, 18)
        if not secs:
            self.missing(surf, L.inflate(-60, -140), f"results_evidence/trainer_{self.tr.value}.txt")
            return
        self.chart_title(surf, L.x + 32, L.y + 26, "같은 배치로 업데이트한 뒤 PyTorch(공개 코드)와 JAX의 최대 절대 차",
                         "로그 눈금 · 같은 초기 가중치, 같은 데이터, 같은 하이퍼파라미터")
        names = []
        for s in secs:
            for k, v in s["rows"]:
                if k not in names:
                    names.append(k)
        ko = {"GAE advantages (standardized)": "GAE 이점 (표준화)", "GAE returns (rel)": "GAE 반환값 (상대)",
              "actor loss per minibatch (rel)": "actor 손실 (상대)", "critic loss per minibatch (rel)": "critic 손실 (상대)",
              "KL per minibatch": "미니배치 KL", "F-16 commander weights": "F-16 지휘관 가중치",
              "A-4 commander weights": "A-4 지휘관 가중치", "critic weights": "critic 가중치",
              "updated option probabilities": "업데이트 후 옵션 확률", "mean KL of the update": "업데이트 평균 KL",
              "new KL coefficient": "새 KL 계수", "actor weights": "actor 가중치",
              "updated policy mean action": "업데이트 후 평균 행동"}
        rh = min(48, (L.h - 230) // max(1, len(names)))
        plot = Plot((L.x + 290, L.y + 150, CW - 290 - 540, len(names) * rh), (1e-11, 1e-4), (0, len(names)), xlog=True)
        plot.grid_x(surf, log_ticks(1e-11, 1e-4), lambda v: sci(v, 0), lines=True)
        cols = [mix(T.card, T.s("jax"), 0.55), T.s("jax")]
        bh = max(8, (rh - 14) // 2)
        for i, k in enumerate(names):
            y = plot.rect.y + i * rh
            text.draw(surf, ko.get(k, k), (plot.rect.x - 18, y + rh // 2), 15, T.ink2, anchor="midright")
            for j, s in enumerate(secs[:2]):
                v = dict(s["rows"]).get(k)
                yy = y + 5 + j * (bh + 3)
                if v is None:
                    continue
                if v <= 0:
                    text.draw(surf, "0 (완전히 같음)", (plot.rect.x + 6, yy + bh // 2), 13, T.muted, anchor="midleft")
                    continue
                x1 = plot.x(max(v, 1.1e-11))
                gfx.hbar(surf, cols[j], yy, yy + bh, plot.rect.x, x1, 3)
                text.draw(surf, sci(v, 2), (x1 + 8, yy + bh // 2), 13, T.ink2, anchor="midleft", tabular=True)
                self.hits.rect(pygame.Rect(plot.rect.x, yy - 2, plot.rect.w, bh + 4),
                               tip(ko.get(k, k), [(sci(v, 2), s["title"], cols[j], "rect")],
                                   f"results_evidence/trainer_{self.tr.value}.txt"))
        legend(surf, L.x + 32, L.y + 98, [(f"한 단계 ({secs[0]['title']})", cols[0], "rect")] +
               ([(f"논문 설정 전체 업데이트 ({secs[1]['title'].split('(')[-1].rstrip(')')})", cols[1], "rect")]
                if len(secs) > 1 else []), 14)
        verdict = tr.get(self.tr.value + "_verdict", "")
        wmax = max([v for s_ in secs for k, v in s_["rows"] if "weights" in k] or [0])
        nr = pygame.Rect(L.right - 460, L.y + 150, 420, 230)
        note(surf, nr, "판정: PASS" if verdict.startswith("PASS") else "판정",
             f"기준: 가중치 차가 한 단계는 스텝 크기의 1% 안, 전체 업데이트는 총 변화의 0.1% 안. 가장 큰 가중치 차 "
             f"{sci(wmax, 2)}은 float32 반올림 수준이다. (로그: {verdict})", T.good)

    # ================================================================== step 4: same policy, both simulators
    def s_eval(self, surf, area):
        pairs = self.d["pairs"]
        st = self.d["stats"] or {}
        w1 = 560
        L = pygame.Rect(area.x, area.y, w1, area.h)
        gfx.card(surf, L, 18)
        self.chart_title(surf, L.x + 28, L.y + 24, f"지휘관-크기 {len(pairs)}쌍", "같은 지휘관의 JAX 승률 대 JSBSim 승률")
        plot = Plot((L.x + 76, L.y + 124, w1 - 110, w1 - 130), (0, 100), (0, 100))
        plot.grid_y(surf, ticks(0, 100, 5), lambda v: fmt(v, 0))
        plot.grid_x(surf, ticks(0, 100, 5), lambda v: fmt(v, 0))
        gfx.line(surf, T.axis, plot.xy(0, 0), plot.xy(100, 100), 1)
        plot.xlabel(surf, "JAX 승률 (%)", dy=36)
        plot.ylabel(surf, "JSBSim 승률 (%)", dx=-60)
        scol = {3: T.s("jsbsim"), 5: mix(T.s("jsbsim"), T.card, 0.35), 10: mix(T.s("jsbsim"), T.ink, 0.35)}
        kinds = {3: "dot", 5: "diamond", 10: "square"}
        for p in pairs:
            xy = plot.xy(p["jax"], p["jsb"])
            gfx.marker(surf, kinds[p["size"]], scol[p["size"]], xy, 3.5)
            self.hits.circle(xy, 4, tip(f"{p['tag']} · {p['size']}대{p['size']}",
                                        [(f"{fmt(p['jax'], 1)}%", f"JAX ({p['nj']}판)", T.s("jax")),
                                         (f"{fmt(p['jsb'], 2)}%", f"JSBSim ({p['nb']}판)", T.s("jsbsim")),
                                         (fmt(p["diff"], 2, True) + "%p", "JSBSim − JAX", None),
                                         (fmt(p["z"], 2, True), "표준화 차 z", None)],
                                        f"{p['trained']}에서 학습 · evidence.json commander_pairs"), hit_r=6)
        legend(surf, L.x + 76, L.bottom - 34, [("3대3", scol[3], "dot"), ("5대5", scol[5], "diamond"),
                                                ("10대10", scol[10], "square")], 14)
        # histogram of z vs N(0,1)
        w2 = 520
        M = pygame.Rect(L.right + 24, area.y, w2, area.h)
        gfx.card(surf, M, 18)
        self.chart_title(surf, M.x + 28, M.y + 24, "표준화 차 z의 분포", "z = (JSBSim − JAX) / 표본 오차 · 곡선 = N(0, 1) × 435")
        zs = [p["z"] for p in pairs]
        bins = [-4 + 0.5 * i for i in range(17)]
        counts = [0] * 16
        for z in zs:
            k = int((z + 4) // 0.5)
            if 0 <= k < 16:
                counts[k] += 1
        hp = Plot((M.x + 70, M.y + 110, w2 - 110, area.h - 230), (-4, 4), (0, max(counts) * 1.15 + 5))
        hp.grid_y(surf, ticks(0, max(counts) * 1.15 + 5, 4), lambda v: fmt(v, 0))
        hp.grid_x(surf, [-4, -2, 0, 2, 4], lambda v: fmt(v, 0), lines=False)
        hp.baseline(surf, 0)
        for i, c in enumerate(counts):
            x0, x1 = hp.x(bins[i]) + 1, hp.x(bins[i + 1]) - 1
            gfx.vbar(surf, mix(T.s("jsbsim"), T.card, 0.25), x0, x1, hp.y(0), hp.y(c), 3)
            self.hits.rect(pygame.Rect(x0, hp.y(c), x1 - x0, hp.y(0) - hp.y(c) + 1),
                           tip(f"z {fmt(bins[i], 1)} … {fmt(bins[i + 1], 1)}",
                               [(f"{c}쌍", "관측", T.s("jsbsim"), "rect"),
                                (fmt(len(zs) * (_ncdf(bins[i + 1]) - _ncdf(bins[i])), 1) + "쌍", "N(0,1) 기대", T.ink)]))
        curve = [hp.xy(z, len(zs) * 0.5 * math.exp(-z * z / 2) / math.sqrt(2 * math.pi)) for z in
                 [-4 + i * 0.05 for i in range(161)]]
        gfx.polyline(surf, T.ink, curve, 2)
        hp.xlabel(surf, "z", dy=34)
        zc = self.d.get("zcheck") or {}
        text.draw(surf, f"평균 {fmt(st.get('z_mean'), 3)} · 표준편차 {fmt(st.get('z_sd'), 3)}", (M.x + 28, M.bottom - 64), 15,
                  T.ink2, "semibold", tabular=True)
        text.draw(surf, f"χ² = {fmt(st.get('chi2'), 1)}, 자유도 {st.get('chi2_df', '–')}, {pfmt(st.get('chi2_p'))} · "
                        f"95% 밖 {st.get('outside_95', '–')}쌍 (기대 {fmt(st.get('expected_outside_95'), 1)})",
                  (M.x + 28, M.bottom - 38), 14, T.muted, tabular=True)
        # TOST bar
        R = pygame.Rect(M.right + 24, area.y, CW - w1 - w2 - 48, area.h)
        gfx.card(surf, R, 18)
        self.chart_title(surf, R.x + 28, R.y + 24, "동등성 검정 (TOST)", "평균 차의 90% CI를 담는 가장 작은 대칭 한계")
        tp = Plot((R.x + 40, R.y + 150, R.w - 80, 60), (-1.2, 1.2), (0, 1))
        m = st.get("tost_margin_pp") or 0
        md = st.get("mean_diff_pp") or 0
        ci90 = st.get("ci90_mean_diff_pp") or [0, 0]
        ci95 = st.get("ci95_mean_diff_pp") or [0, 0]
        gfx.fill_alpha(surf, (*T.good, 40), pygame.Rect(tp.x(-m), tp.rect.y - 26, tp.x(m) - tp.x(-m), tp.rect.h + 52), 8)
        for v in (-1, -0.5, 0, 0.5, 1):
            xx = tp.x(v)
            pygame.draw.line(surf, T.grid if v else T.axis, (xx, tp.rect.y - 26), (xx, tp.rect.bottom + 26), 1)
            text.draw(surf, fmt(v, 1, True) if v else "0", (xx, tp.rect.bottom + 34), 14, T.muted, anchor="midtop", tabular=True)
        cy = tp.rect.centery
        gfx.line(surf, T.ink2, (tp.x(ci95[0]), cy), (tp.x(ci95[1]), cy), 2)
        gfx.rrect(surf, T.s("jsbsim"), pygame.Rect(tp.x(ci90[0]), cy - 9, tp.x(ci90[1]) - tp.x(ci90[0]), 18), 6)
        gfx.dot(surf, T.ink, (tp.x(md), cy), 7, T.card)
        text.draw(surf, f"±{fmt(m, 2)}%p", (tp.x(m), tp.rect.y - 34), 15, T.ink, "bold", anchor="midbottom")
        text.draw(surf, "%p (JSBSim − JAX)", (tp.rect.centerx, tp.rect.bottom + 60), 14, T.muted, anchor="midtop")
        self.hits.rect(pygame.Rect(tp.x(-1.2), tp.rect.y - 26, tp.rect.w, tp.rect.h + 52),
                       tip("평균 승률 차 (JSBSim − JAX)", [(fmt(md, 2, True) + "%p", "평균", T.ink, "dot"),
                                                         (f"{fmt(ci90[0], 2)} … {fmt(ci90[1], 2)}", "90% CI", T.s("jsbsim"), "rect"),
                                                         (f"{fmt(ci95[0], 2)} … {fmt(ci95[1], 2)}", "95% CI", T.ink2),
                                                         (f"±{fmt(m, 2)}%p", "TOST 동등 한계", T.good, "rect")],
                           "evidence.json › commanders (Agresti–Caffo 표본 오차)"))
        y = tp.rect.bottom + 104
        text.draw(surf, "크기", (R.x + 28, y), 14, T.muted, "semibold")
        text.draw(surf, "평균 차", (R.x + 196, y), 14, T.muted, "semibold", anchor="topright")
        text.draw(surf, "TOST 한계", (R.right - 28, y), 14, T.muted, "semibold", anchor="topright")
        y += 28
        bs = self.d.get("by_size") or {}
        for n in ("3", "5", "10"):
            b = bs.get(n) or {}
            text.draw(surf, f"{n}대{n}", (R.x + 28, y), 16, T.ink2, "semibold")
            text.draw(surf, f"{fmt(b.get('mean_diff_pp'), 2, True)}%p", (R.x + 196, y), 16, T.ink, "bold", anchor="topright",
                      tabular=True)
            text.draw(surf, f"±{fmt(b.get('tost_margin_pp'), 2)}%p", (R.right - 28, y), 16, T.ink2, anchor="topright",
                      tabular=True)
            self.hits.rect(pygame.Rect(R.x + 20, y - 4, R.w - 40, 28),
                           tip(f"{n}대{n} ({b.get('pairs')}쌍)", [(f"{fmt(b.get('mean_diff_pp'), 2, True)}%p", "평균 차", T.s("jsbsim")),
                                                                 (f"±{fmt(b.get('tost_margin_pp'), 2)}%p", "TOST 한계", None),
                                                                 (pfmt(b.get("chi2_p")), "χ² 검정", None)]))
            y += 32
        y += 14
        sd, sl = self.d.get("stats_draw") or {}, self.d.get("stats_loss") or {}
        note(surf, (R.x + 28, y, R.w - 56, R.bottom - y - 24), "무승부·패배도 같다",
             f"무승부 차 {fmt(sd.get('mean_diff_pp'), 2, True)}%p (χ² {pfmt(sd.get('chi2_p'))}), 패배 차 "
             f"{fmt(sl.get('mean_diff_pp'), 2, True)}%p (χ² {pfmt(sl.get('chi2_p'))}). 히스토그램은 반올림된 쌍별 승률에서 다시 "
             f"계산 (χ² {fmt(zc.get('chi2'), 1)}).", T.s("jsbsim"))

    # ================================================================== step 5: training outcomes
    def s_train(self, surf, area):
        te = self.d.get("training") or {}
        items = [("skill_cannon_L1_f16", "공격 스킬 L1 · F-16", "격추율 (%)", 100),
                 ("skill_cannon_L1_A4", "공격 스킬 L1 · A-4", "격추율 (%)", 100),
                 ("commander_2M_3v3", "지휘관 2M · 3대3", "승률 (%)", 1),
                 ("commander_2M_5v5", "지휘관 2M · 5대5", "승률 (%)", 1),
                 ("commander_2M_10v10", "지휘관 2M · 10대10", "승률 (%)", 1)]
        n = len(items)
        gap = 20
        w = (CW - gap * (n - 1)) // n
        for i, (k, lab, unit, mul) in enumerate(items):
            r = pygame.Rect(area.x + i * (w + gap), area.y, w, area.h - 120)
            gfx.card(surf, r, 18)
            text.draw(surf, lab, (r.x + 24, r.y + 24), 18, T.ink, "semibold")
            e = te.get(k)
            if not e:
                self.missing(surf, r.inflate(-40, -120), f"evidence.json › training_equivalence.{k}")
                continue
            a = [v * mul for v in e["jsbsim_trained"]]
            b = [v * mul for v in e["jax_trained"]]
            lo, hi = min(a + b), max(a + b)
            pad = max(4.0, (hi - lo) * 0.25)
            plot = Plot((r.x + 70, r.y + 96, w - 100, r.h - 210), (0, 1), (max(0, lo - pad), min(100, hi + pad)))
            plot.grid_y(surf, ticks(max(0, lo - pad), min(100, hi + pad), 4), lambda v: fmt(v, 0))
            for j, (vals, col, name) in enumerate(((a, T.s("jsbsim"), "JSBSim에서 학습"), (b, T.s("jax"), "JAX에서 학습"))):
                cx = plot.rect.x + plot.rect.w * (0.28 + 0.44 * j)
                for q, v in enumerate(sorted(vals)):
                    off = ((q % 3) - 1) * 11
                    xy = (cx + off, plot.y(v))
                    gfx.dot(surf, col, xy, 6, T.card)
                    self.hits.circle(xy, 6, tip(f"{lab} · {name}", [(fmt(v, 1), unit, col, "dot")]))
                mu = sum(vals) / len(vals)
                pygame.draw.line(surf, T.ink, (cx - 26, plot.y(mu)), (cx + 26, plot.y(mu)), 3)
                text.draw(surf, name.replace("에서 학습", ""), (cx, plot.rect.bottom + 14), 15, T.ink2, "semibold", anchor="midtop")
                text.draw(surf, f"시드 {len(vals)}개", (cx, plot.rect.bottom + 36), 13, T.muted, anchor="midtop")
            text.draw(surf, unit, (r.x + 24, r.y + 56), 14, T.muted)
            ma, mb = sum(a) / len(a), sum(b) / len(b)
            text.draw(surf, f"평균 {fmt(ma, 1)} 대 {fmt(mb, 1)}", (r.x + 24, r.bottom - 52), 15, T.ink, "semibold", tabular=True)
            text.draw(surf, f"순열 검정 {pfmt(e['perm_p'])}", (r.x + 24, r.bottom - 28), 14, T.muted)
        nr = pygame.Rect(area.x, area.bottom - 96, CW, 96)
        note(surf, nr, "같은 설정, 다른 시뮬레이터",
             "한쪽 시뮬레이터에서 학습한 정책이 다른 쪽에서 학습한 정책보다 낫거나 못하다는 증거가 없다 (모든 순열 검정 p ≥ 0.27). "
             "지휘관 2M 비교는 시드가 적어 작은 차이(80% 검정력 최소 차 10–18%p)는 가려낼 수 없다.", T.s("jax"))

    # ------------------------------------------------------------------ crosshair for the divergence chart
    def draw_dynamic(self, surf, mouse, hover):
        if self.step.value != 0 or not hover or hover[4] != "xhair" or not getattr(self, "div_plot", None):
            return
        plot, div = self.div_plot
        t = plot.inv_x(mouse[0])
        i = int(max(0, min(len(div["t"]) - 1, round(t / div["dt"]) - 1)))
        x = plot.x(div["t"][i])
        pygame.draw.line(surf, T.muted, (x, plot.rect.top), (x, plot.rect.bottom), 1)
        rows = []
        for ic in range(div["jax"].shape[0]):
            rows.append((f"{sci(max(float(div['jax'][ic][i]), 1e-300), 1)} / {sci(max(float(div['jsb2'][ic][i]), 1e-300), 1)}",
                         f"IC {ic} (JAX · JSBSim 자기)", T.s("jax")))
        from ..chart import draw_tooltip
        draw_tooltip(surf, mouse, tip(f"t = {fmt(div['t'][i], 2)} s · 거리 (ft)", rows,
                                      "results_evidence/divergence_" + self.ac.value + ".npz"), plot.rect.inflate(400, 200))

    def variants(self):
        def s(k):
            def f():
                self.step.value = k
                self.step.prog.set(float(k), instant=True)
            return f
        return [(f"step{k + 1}", s(k)) for k in range(5)]

    def table(self):
        st = self.d["stats"] or {}
        rows = [["쌍 수", st.get("pairs")], ["평균 차 (%p)", fmt(st.get("mean_diff_pp"), 3)],
                ["95% CI", f"{fmt(st.get('ci95_mean_diff_pp', [0, 0])[0], 3)} … {fmt(st.get('ci95_mean_diff_pp', [0, 0])[1], 3)}"],
                ["TOST 한계 (±%p)", fmt(st.get("tost_margin_pp"), 3)], ["z 평균", fmt(st.get("z_mean"), 4)],
                ["z 표준편차", fmt(st.get("z_sd"), 4)], ["χ²", fmt(st.get("chi2"), 2)], ["χ² p", fmt(st.get("chi2_p"), 3)],
                ["95% 밖 / 기대", f"{st.get('outside_95')} / {fmt(st.get('expected_outside_95'), 2)}"]]
        return ("시뮬레이터 동등성 (evidence.json › commanders)", ["항목", "값"], rows)


def _ncdf(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))
