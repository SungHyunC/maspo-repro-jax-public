"""05 What drives the differences: seeds, update style vs number of seeds, ammunition rule, crash causes,
crash-vs-win, team-size attrition model."""
from __future__ import annotations

import pygame

from .. import gfx, text
from ..chart import Plot, end_labels, fmt, legend, pfmt, pp, tip, ticks
from ..layout import CTRL_Y, CW, X0
from ..theme import T, mix
from ..widgets import Segmented
from .base import Page
from .common import halo_label, note

VIEWS = [("seed", "학습 시드"), ("style", "업데이트 방식 vs 시드 수"), ("ammo", "탄약 규칙"), ("cause", "추락 원인"),
         ("crash", "추락 대 승률"), ("size", "편대 크기 모형")]
TAKE = {
    "seed": "같은 설정에서 시드만 바꿔도 3대3 승률이 59–95%로 흩어진다. 학습 도중에도 오르내린다",
    "style": "시드 1개 비교의 +17%p는 시드를 8·20개로 늘리자 +6.4%p로 줄었다 (3대3만, 5·10대는 차이 없음)",
    "ammo": "논문에 없는 '연사 10회' 규칙을 풀면 MA-SPO는 논문 수준(약 90%)으로 오르고, MA-PPO는 오히려 떨어진다",
    "cause": "우리 기체 손실의 약 62%는 격추가 아니라 스스로 추락한 것이고, 그 약 3/4이 고도 한계 이탈이다",
    "crash": "판당 자기 추락이 1대 늘 때마다 3대3 승률이 약 40%p 떨어진다 (지휘관 28개, r = −0.93)",
    "size": "상대 손실 비율이 0.5를 넘으면 편대가 클수록 승률이 오른다. 논문의 하락 추세는 이 비율이 크게 떨어져야 나온다",
}


class Drivers(Page):
    key = "drivers"
    nav = "차이를 만드는 요인"
    nav_en = "What drives differences"
    title = "무엇이 승률 차이를 만드나"
    title_en = "What drives differences"
    subtitle = ("Seed variance is the largest factor, followed by two undocumented rules of the public code "
                "(ten cannon bursts, altitude-limit crashes).")

    def build(self):
        self.d = self.D.drivers()
        self.sources = self.d["src"]
        self.view = Segmented(VIEWS, "seed", self._chg, "보기", size=15)
        self.sim = Segmented([("jsbsim", "JSBSim"), ("jax", "JAX")], "jsbsim", self._chg, "시뮬레이터", size=15)
        self.size = Segmented([(3, "3대3"), (5, "5대5"), (10, "10대10")], 3, self._chg, "크기", size=15)
        self.controls = [self.view, self.sim, self.size]

    @property
    def takeaway(self):
        if self.view.value == "style":
            st = {s["label"]: s for s in self.d["style"] if s["sim"] == self.sim.value}
            one = next((v for k, v in st.items() if k.startswith("시드 1개")), {})
            big = next((v for k, v in st.items() if k.startswith("20개")), {})
            return (f"시드 1개씩 비교한 {pp(one.get('diff'))}는 시드를 8·20개로 늘리자 {pp(big.get('diff'))}로 줄었다 "
                    f"({self.simname()} 3대3). 95% 신뢰구간에 0이 들어 효과는 불확실하다")
        return TAKE[self.view.value]

    def _chg(self, v):
        self.app.layer_key = None

    def visible(self):
        v = self.view.value
        out = [self.view]
        if v in ("seed", "style", "crash"):
            out.append(self.sim)
        if v == "ammo":
            out.append(self.size)
        return out

    def layout_controls(self):
        x = X0
        x += self.view.layout(x, CTRL_Y) + 40
        self.sim.layout(x, CTRL_Y)
        self.size.layout(x, CTRL_Y)

    def draw_controls(self, surf, mouse):
        for c in self.visible():
            c.draw(surf, mouse)

    def controls_event(self, e, mouse):
        for c in self.visible():
            if c.event(e, mouse):
                return True
        return False

    def static_key(self):
        return (self.view.value, self.sim.value, self.size.value)

    def draw_static(self, surf, area):
        getattr(self, "v_" + self.view.value)(surf, area)

    def simname(self):
        return "JSBSim" if self.sim.value == "jsbsim" else "JAX"

    # ================================================================== seeds
    def v_seed(self, surf, area):
        sim = self.sim.value
        lw = 820
        L = pygame.Rect(area.x, area.y, lw, area.h)
        gfx.card(surf, L, 18)
        pts = sorted([p for p in self.d["points"] if p["algo"] == "MA-SPO" and p["size"] == 3 and p["sim"] == sim],
                     key=lambda p: p["win"])
        self.chart_title(surf, L.x + 32, L.y + 26, f"MA-SPO 지휘관 {len(pts)}개의 3대3 승률 ({self.simname()})",
                         "낮은 순서로 정렬 · ● 공개 코드식  ◆ RLlib식 · 점선 = 논문 90%")
        plot = Plot((L.x + 80, L.y + 110, lw - 130, L.h - 190), (-0.7, len(pts) - 0.3), (50, 100))
        plot.grid_y(surf, [50, 60, 70, 80, 90, 100], lambda v: fmt(v, 0))
        paper = self.d["paper_spo"][0]
        py = plot.y(paper)
        gfx.dashed(surf, T.s("paper"), [(plot.rect.left, py), (plot.rect.right, py)], 2, 8, 6)
        text.draw(surf, f"논문 {paper}", (plot.rect.left + 6, py - 6), 14, T.ink, "semibold", anchor="bottomleft")
        col = T.s("spo")
        for i, p in enumerate(pts):
            x = plot.x(i)
            y = plot.y(p["win"])
            pygame.draw.line(surf, mix(T.card, col, 0.45), (x, plot.y(50)), (x, y), 2)
            kind = "diamond" if p["family"] == "RLlib" else "dot"
            gfx.marker(surf, kind, col, (x, y), 6, T.card)
            fam = "RLlib식" if p["family"] == "RLlib" else "공개 코드식"
            self.hits.circle((x, y), 6, tip(f"MA-SPO · {fam} 시드 {p['seed']}",
                                            [(f"{fmt(p['win'], 1)}%", "3대3 승률", col, kind),
                                             (f"{fmt(p['self_crash'], 2)}대", "판당 자기 추락", None)]))
        lo, hi = pts[0], pts[-1]
        text.draw(surf, f"{fmt(lo['win'], 1)}%", (plot.x(0), plot.y(lo["win"]) + 14), 15, T.ink, "bold", anchor="midtop")
        text.draw(surf, f"{fmt(hi['win'], 1)}%", (plot.x(len(pts) - 1), plot.y(hi["win"]) - 14), 15, T.ink, "bold",
                  anchor="midbottom")
        s = self.D.num(f"D.t1.all.spo.{sim}.3v3") or {}
        text.draw(surf, f"평균 {fmt(s.get('mean'), 1)}% · 표준편차 {fmt(s.get('sd'), 1)}%p · 범위 {fmt(s.get('min'), 1)}–"
                        f"{fmt(s.get('max'), 1)}%", (L.x + 80, L.bottom - 40), 15, T.ink2, "semibold", tabular=True)
        # stage curves
        R = pygame.Rect(area.x + lw + 24, area.y, CW - lw - 24, area.h)
        gfx.card(surf, R, 18)
        self.chart_title(surf, R.x + 28, R.y + 26, "학습 도중의 승률 (5M 지휘 스텝마다)",
                         "Table I 3대3, JAX 1,000판 · 가로축 = 지휘 스텝 · 선 하나 = 시드 하나")
        cv = self.d["curves"] or {}
        cp = Plot((R.x + 70, R.y + 110, R.w - 170, R.h - 230), (5, 30), (50, 100))
        cp.grid_y(surf, [50, 60, 70, 80, 90, 100], lambda v: fmt(v, 0))
        cp.grid_x(surf, [5, 10, 15, 20, 25, 30], lambda v: f"{int(v)}M", lines=False)
        fams = [("HH", "공개 코드식", T.s("spo")), ("RL", "RLlib식", mix(T.s("spo"), T.card, 0.45))]
        labels = []
        for fk, fname, c in fams:
            for tag, series in (cv.get(fk) or {}).items():
                ps = [cp.xy(x, y) for x, y in series]
                gfx.polyline(surf, c, ps, 2)
                for (x, y), (sx, sy) in zip(ps, series):
                    self.hits.circle((x, y), 3, tip(f"{tag} ({fname})", [(f"{fmt(sy, 1)}%", f"{sx}M 스텝", c)]),
                                     hl=("line", ps), hit_r=8)
                if tag.endswith("_s7") and fk == "HH":
                    labels.append((ps[-1][0], ps[-1][1], f"공개 s7 {fmt(series[-1][1], 1)}", "semibold", T.ink2))
        end_labels(surf, labels, 20, 14, 10)
        legend(surf, R.x + 28, R.bottom - 40, [("공개 코드식 (s2–s8)", fams[0][2], "line"),
                                                ("RLlib식 (s1–s10)", fams[1][2], "line")], 14)
        text.draw(surf, "마지막 지점(30M)이 최고점이 아닌 시드가 많다", (R.x + 28, R.bottom - 70), 14, T.muted)

    # ================================================================== update style vs number of seeds
    def v_style(self, surf, area):
        sim = self.sim.value
        st = [s for s in self.d["style"] if s["sim"] == sim]
        lw = 940
        L = pygame.Rect(area.x, area.y, lw, area.h)
        gfx.card(surf, L, 18)
        self.chart_title(surf, L.x + 32, L.y + 26, f"RLlib식 − 공개 코드식 업데이트 · MA-SPO 3대3 승률 차 ({self.simname()})",
                         "비교에 쓴 시드 수를 늘릴수록 효과가 작아진다 · 막대 = 평균 차, 선 = 95% CI (있는 경우)")
        plot = Plot((L.x + 90, L.y + 120, lw - 150, L.h - 250), (-0.5, len(st) - 0.5), (-5, 20))
        plot.grid_y(surf, [-5, 0, 5, 10, 15, 20], lambda v: fmt(v, 0, True) if v else "0")
        plot.baseline(surf, 0)
        plot.ylabel(surf, "%p", dx=-60)
        col = T.s("spo")
        for i, s in enumerate(st):
            cx = plot.x(i)
            c = mix(T.card, col, 0.45 + 0.55 * (i / max(1, len(st) - 1)))
            gfx.vbar(surf, c, cx - 40, cx + 40, plot.y(0), plot.y(s["diff"]), 4)
            if s.get("ci95"):
                a, b = s["ci95"]
                pygame.draw.line(surf, T.ink, (cx, plot.y(a)), (cx, plot.y(b)), 2)
                for v in (a, b):
                    pygame.draw.line(surf, T.ink, (cx - 8, plot.y(v)), (cx + 8, plot.y(v)), 2)
            ty = plot.y(max(s["diff"], s.get("ci95", [0, s["diff"]])[1]))
            text.draw(surf, pp(s["diff"]), (cx, ty - 10), 19, T.ink, "bold", anchor="midbottom")
            text.draw(surf, s["label"], (cx, plot.rect.bottom + 14), 16, T.ink, "semibold", anchor="midtop")
            uncertainty = "Welch 95% CI" if s.get("ci95") else "검정 불가 (시드 1개)"
            text.draw(surf, pfmt(s["p"]) if s["p"] is not None else uncertainty, (cx, plot.rect.bottom + 40), 14,
                      T.muted, anchor="midtop")
            self.hits.rect(pygame.Rect(cx - 44, plot.y(max(s["diff"], 0)) - 4, 88, abs(plot.y(0) - plot.y(s["diff"])) + 8),
                           tip(f"{s['label']} ({self.simname()} 3대3)", [(pp(s["diff"]), "RLlib식 − 공개 코드식", c, "rect"),
                                                                       (pfmt(s["p"]) if s["p"] is not None else "–", "순열 검정", None)],
                               s["src"]))
        R = pygame.Rect(area.x + lw + 24, area.y, CW - lw - 24, area.h)
        gfx.card(surf, R, 18)
        self.chart_title(surf, R.x + 28, R.y + 26, "20개 대 8개, 크기별", f"{self.simname()} · Welch 95% 신뢰구간")
        ss = (self.d.get("style_sizes") or {}).get(sim, {})
        y = R.y + 110
        for n in (3, 5, 10):
            v = ss.get(n) or {}
            text.draw(surf, f"{n}대{n}", (R.x + 28, y), 18, T.ink, "semibold")
            text.draw(surf, pp(v.get("diff")), (R.x + 140, y - 2), 22, T.ink, "bold", tabular=True)
            ci = v.get("ci95") or [None, None]
            text.draw(surf, f"95% CI {fmt(ci[0], 1)} … {fmt(ci[1], 1)}", (R.x + 28, y + 32), 14, T.muted,
                      tabular=True)
            y += 84
        one = st[0]["diff"] if st else None
        note(surf, (R.x + 28, y + 6, R.w - 56, R.bottom - y - 30), "교훈",
             f"그럴듯한 원인이 있어 보이던 {pp(one)} 효과({self.simname()})는 시드 1개씩 비교한 결과였다. 방법 비교에는 방법마다 "
             "여러 시드가 필요하다. 공개 코드식과 RLlib식은 두 지휘관이 미니배치와 critic을 나눠 쓰는 방식(N3·N4)이 다르다.",
             T.s("spo"))

    # ================================================================== ammunition rule
    def v_ammo(self, surf, area):
        n = self.size.value
        rows = self.d["ammo_rows"]
        L = pygame.Rect(area.x, area.y, CW, area.h)
        gfx.card(surf, L, 18)
        self.chart_title(surf, L.x + 32, L.y + 26, f"같은 지휘관을 '연사 10회'와 '탄약 무제한'으로 평가 · {n}대{n} · JAX 1,000판",
                         "점 하나 = 지휘관 하나 · 회색 점 = 연사 10회 (공개 코드 규칙), 색 점 = 탄약 무제한 · 점선 = 논문")
        half = (CW - 120) // 2
        for k, (algo, col) in enumerate((("MA-SPO", T.s("spo")), ("MA-PPO", T.s("ppo")))):
            rs = [r for r in rows if r["algo"] == algo and r[n][1] is not None]
            rs.sort(key=lambda r: r[n][1])
            px = L.x + 60 + k * (half + 40)
            plot = Plot((px + 150, L.y + 130, half - 210, L.h - 260), (0, 100), (-0.5, len(rs) - 0.5))
            plot.grid_x(surf, [0, 20, 40, 60, 80, 100], lambda v: fmt(v, 0))
            text.draw(surf, f"{algo} · 지휘관 {len(rs)}개", (px, L.y + 106), 18, T.ink, "bold")
            pv = self.D.num(f"A.paper.{'spo' if algo == 'MA-SPO' else 'ppo'}.win.{n}v{n}")
            if pv is not None:
                xx = plot.x(pv)
                gfx.dashed(surf, T.s("paper"), [(xx, plot.rect.top - 8), (xx, plot.rect.bottom + 4)], 2, 6, 5)
                text.draw(surf, f"논문 {pv}", (xx, plot.rect.top - 10), 13, T.ink2, "semibold", anchor="midbottom")
            rh = plot.rect.h / max(1, len(rs))
            for i, r in enumerate(rs):
                ten, un = r[n]
                y = plot.rect.y + (i + 0.5) * rh
                fam = "RLlib식" if r["family"] == "RLlib" else "공개 코드식"
                text.draw(surf, f"{fam} s{r['seed']}", (plot.rect.x - 14, y), 13, T.muted, anchor="midright")
                xa, xb = plot.x(ten), plot.x(un)
                pygame.draw.line(surf, mix(T.card, col, 0.5), (xa, y), (xb, y), 3)
                gfx.dot(surf, T.faint, (xa, y), 5, T.card)
                gfx.dot(surf, col, (xb, y), 6, T.card)
                self.hits.rect(pygame.Rect(plot.rect.x, y - rh / 2, plot.rect.w, rh),
                               tip(f"{algo} · {fam} 시드 {r['seed']} · {n}대{n}",
                                   [(f"{fmt(ten, 1)}%", "연사 10회", T.faint, "dot"), (f"{fmt(un, 1)}%", "탄약 무제한", col, "dot"),
                                    (pp(un - ten), "차이", None)], f"final.json › ammo.{r['tag']} · fam (JAX Table I)"),
                               hl=("line", [(xa, y), (xb, y)]))
            sm = self.d["ammo_summary"].get((algo, n)) or {}
            text.draw(surf, f"평균 {fmt(sm.get('ten_bursts'), 1)}% → {fmt(sm.get('unlimited'), 1)}%",
                      (px, L.bottom - 70), 22, T.ink, "bold")
            text.draw(surf, f"무제한 범위 {fmt(sm.get('min'), 1)}–{fmt(sm.get('max'), 1)}% · numbers.json H.ammo.unlimited",
                      (px, L.bottom - 38), 14, T.muted)

    # ================================================================== crash causes
    def v_cause(self, surf, area):
        lw = 980
        L = pygame.Rect(area.x, area.y, lw, area.h)
        gfx.card(surf, L, 18)
        self.chart_title(surf, L.x + 32, L.y + 26, "판당 잃은 기체, 원인별 (MA-SPO 3대3, JAX, 추락 원인을 진단한 지휘관 5개)",
                         "추락한 기체의 마지막 상태로 분류: 고도 하한 < 2.5 km, 고도 상한 > 10 km, 맵 경계, 하중 한계")
        causes = self.d["causes"]
        parts = [("cause_floor_per_battle", "고도 하한 (< 2.5 km)", T.s("geo")),
                 ("cause_ceiling_per_battle", "고도 상한 (> 10 km)", mix(T.s("geo"), T.ink, 0.45)),
                 ("cause_boundary_per_battle", "맵 경계", T.s("d1b")),
                 ("cause_overload_per_battle", "하중 한계 (9 g)", T.s("fc")),
                 ("shot_down_per_battle", "적에게 격추", T.s("red"))]
        plot = Plot((L.x + 250, L.y + 150, lw - 330, len(causes) * 72), (0, 2.0), (0, len(causes)))
        plot.grid_x(surf, [0, 0.5, 1.0, 1.5, 2.0], lambda v: fmt(v, 1))
        names = {"diag public s1 (maspo)": "공개 코드식 s1", "diag RLlib s3": "RLlib식 s3", "diag RLlib s4": "RLlib식 s4",
                 "diag public s4": "공개 코드식 s4", "diag public s7": "공개 코드식 s7", "diag pooled (5 commanders)": "5개 합계"}
        for i, r in enumerate(causes):
            y = plot.rect.y + i * 72 + 14
            nm = names.get(r["scope"], r["scope"])
            pooled = "pooled" in r["scope"]
            text.draw(surf, nm, (L.x + 32, y + 6), 17, T.ink, "bold" if pooled else "semibold")
            text.draw(surf, f"{r['battles']}판", (L.x + 32, y + 30), 13, T.muted)
            x = plot.rect.x
            for key, lab, c in parts:
                v = float(r[key] or 0)
                w = plot.x(v) - plot.rect.x
                if w > 0:
                    gfx.rrect(surf, c, pygame.Rect(x, y, max(1, w - 2), 34), 4)
                    self.hits.rect(pygame.Rect(x, y, max(1, w - 2), 34),
                                   tip(f"{nm} · {lab}", [(f"{fmt(v, 3)}대", "판당", c, "rect"),
                                                         (f"{fmt(float(r['own_losses']) / float(r['battles']), 2)}대", "판당 전체 손실", None)],
                                       "loss_causes.csv (crash diagnosis)"))
                x += w
            text.draw(surf, f"{fmt(float(r['own_losses']) / float(r['battles']), 2)}대", (x + 10, y + 17), 15, T.ink, "bold",
                      anchor="midleft", tabular=True)
        legend(surf, L.x + 32, L.bottom - 40, [(lab, c, "rect") for _, lab, c in parts], 14, 18)
        R = pygame.Rect(area.x + lw + 24, area.y, CW - lw - 24, area.h)
        gfx.card(surf, R, 18)
        x, y = R.x + 28, R.y + 28
        e = self.D.num("E.spo.all.jsbsim.3v3.self_crash_share")
        text.draw(surf, "손실 중 자기 추락 (JSBSim 3대3, MA-SPO 28개)", (x, y), 15, T.muted, "semibold")
        rr = text.draw(surf, f"{fmt(e, 1)}%", (x, y + 28), 52, T.ink, "bold")
        pb = self.D.num("E.spo.all.jsbsim.3v3.per_battle") or {}
        text.draw(surf, f"판당 자기 추락 {fmt(pb.get('self_crash'), 2)}대 · 격추당함 {fmt(pb.get('shot_down'), 2)}대", (x, rr.bottom + 6),
                  15, T.ink2)
        y = rr.bottom + 60
        sh = self.d.get("diag5") or {}
        text.draw(surf, "자기 추락 중 고도 한계 이탈 (진단 5개)", (x, y), 15, T.muted, "semibold")
        rr = text.draw(surf, f"{fmt(sh.get('altitude(floor+ceiling)'), 1)}%", (x, y + 28), 52, T.ink, "bold")
        text.draw(surf, f"하한 {fmt(sh.get('floor_<2.5km'), 1)}% · 상한 {fmt(sh.get('ceiling_>10km'), 1)}% · 경계 "
                        f"{fmt(sh.get('boundary'), 1)}% · 하중 {fmt(sh.get('overload'), 1)}%", (x, rr.bottom + 6), 14, T.ink2)
        y = rr.bottom + 52
        lb = self.D.num("E.spo.all.jsbsim.3v3.lost_battles") or {}
        note(surf, (x, y, R.w - 56, R.bottom - y - 28), "진 전투만 보면",
             f"진 {lb.get('lost', '–')}판 중 {fmt(lb.get('with_any_self_crash_pct'), 1)}%에서 우리 기체가 1대 이상 스스로 추락했다. "
             "스킬은 100초 전투로 학습했지만 지휘관 아래에서는 수백 초 쓰이고, 전투는 고도 상한 1.5–3 km 아래에서 시작한다.",
             T.s("red"))

    # ================================================================== crash vs win
    def v_crash(self, surf, area):
        sim = self.sim.value
        lw = 1000
        L = pygame.Rect(area.x, area.y, lw, area.h)
        gfx.card(surf, L, 18)
        self.chart_title(surf, L.x + 32, L.y + 26, f"지휘관별 판당 자기 추락 대 3대3 승률 ({self.simname()})",
                         "점 하나 = 지휘관 하나 · 선 = MA-SPO 28개의 최소제곱 직선")
        pts = [p for p in self.d["points"] if p["size"] == 3 and p["sim"] == sim and p["algo"] in ("MA-SPO", "MA-PPO")]
        plot = Plot((L.x + 90, L.y + 110, lw - 150, L.h - 200), (0.2, 1.8), (40, 100))
        plot.grid_y(surf, [40, 50, 60, 70, 80, 90, 100], lambda v: fmt(v, 0))
        plot.grid_x(surf, [0.2, 0.6, 1.0, 1.4, 1.8], lambda v: fmt(v, 1))
        plot.xlabel(surf, "판당 우리 기체의 자기 추락 (대)", dy=36)
        plot.ylabel(surf, "승률 (%)", dx=-70)
        spo = [p for p in pts if p["algo"] == "MA-SPO"]
        if spo:
            xs = [p["self_crash"] for p in spo]
            ys = [p["win"] for p in spo]
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            sxx = sum((x - mx) ** 2 for x in xs)
            b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
            a = my - b * mx
            x0, x1 = min(xs) - 0.05, max(xs) + 0.05
            gfx.line(surf, T.s("spo"), plot.xy(x0, a + b * x0), plot.xy(x1, a + b * x1), 2)
        for p in pts:
            col = T.s("spo") if p["algo"] == "MA-SPO" else T.s("ppo")
            kind = "diamond" if p["family"] == "RLlib" else "dot"
            xy = plot.xy(p["self_crash"], p["win"])
            gfx.marker(surf, kind, col, xy, 6, T.card)
            fam = "RLlib식" if p["family"] == "RLlib" else "공개 코드식"
            self.hits.circle(xy, 6, tip(f"{p['algo']} · {fam} 시드 {p['seed']}",
                                        [(f"{fmt(p['win'], 1)}%", "3대3 승률", col, kind),
                                         (f"{fmt(p['self_crash'], 3)}대", "판당 자기 추락", None),
                                         (f"{fmt(p['shot_down'], 3)}대", "판당 격추당함", None)]))
        legend(surf, L.right - 32, L.y + 34, [("MA-SPO", T.s("spo"), "dot"), ("MA-PPO", T.s("ppo"), "dot"),
                                               ("RLlib식", T.ink2, "diamond")], 14, anchor="right")
        R = pygame.Rect(area.x + lw + 24, area.y, CW - lw - 24, area.h)
        gfx.card(surf, R, 18)
        x, y = R.x + 28, R.y + 28
        c = self.d["corr"].get(("spo", "all", sim)) or {}
        text.draw(surf, f"MA-SPO {c.get('commanders', '–')}개 · {self.simname()} 3대3", (x, y), 15, T.muted, "semibold")
        rr = text.draw(surf, f"{fmt(c.get('slope_pp_per_crash'), 1)}%p", (x, y + 28), 50, T.ink, "bold")
        text.draw(surf, "자기 추락 1대당 승률 변화", (x, rr.bottom + 6), 15, T.ink2)
        text.draw(surf, f"Pearson r = {fmt(c.get('r'), 2)}", (x, rr.bottom + 32), 17, T.ink, "semibold")
        y = rr.bottom + 86
        cb = self.d["corr"].get(("both", "all", sim)) or {}
        text.draw(surf, f"MA-SPO + MA-PPO {cb.get('commanders', '–')}개", (x, y), 15, T.muted, "semibold")
        text.draw(surf, f"r = {fmt(cb.get('r'), 2)} · 기울기 {fmt(cb.get('slope_pp_per_crash'), 1)}%p", (x, y + 26), 17, T.ink,
                  "semibold")
        y += 80
        cs = self.d.get("crash_corr_sizes") or {}
        text.draw(surf, "크기별 (JAX, 논문 방식 지휘관 27개)", (x, y), 15, T.muted, "semibold")
        y += 28
        for n in ("3", "5", "10"):
            v = cs.get(n) or {}
            text.draw(surf, f"{n}대{n}", (x, y), 16, T.ink2, "semibold")
            text.draw(surf, f"r = {fmt(v.get('r'), 2)}", (x + 90, y), 16, T.ink, tabular=True)
            text.draw(surf, f"{fmt(v.get('slope'), 1)}%p/대", (x + 210, y), 16, T.ink2, tabular=True)
            y += 30
        note(surf, (x, y + 16, R.w - 56, R.bottom - y - 44), "시드 편차의 대부분",
             "시드 사이의 승률 차이 대부분이 '얼마나 자주 스스로 추락하는가'로 설명된다.", T.s("spo"))

    # ================================================================== team-size attrition model
    def v_size(self, surf, area):
        ts = self.d.get("teamsize") or {}
        lw = 940
        L = pygame.Rect(area.x, area.y, lw, area.h)
        gfx.card(surf, L, 18)
        self.chart_title(surf, L.x + 32, L.y + 26, "소모 모형: 손실을 주고받다가 한쪽이 전멸하면 끝",
                         "q = 양 팀 손실 가운데 상대 손실의 비율 · 곡선 = 모형의 승률 (무승부 없음)")
        plot = Plot((L.x + 90, L.y + 120, lw - 150, L.h - 220), (0.45, 0.85), (30, 100))
        plot.grid_y(surf, [30, 40, 50, 60, 70, 80, 90, 100], lambda v: fmt(v, 0))
        plot.grid_x(surf, [0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85], lambda v: fmt(v, 2))
        plot.xlabel(surf, "상대 손실 비율 q", dy=36)
        plot.ylabel(surf, "승률 (%)", dx=-70)
        shades = {3: mix(T.card, T.s("spo"), 0.5 if not T.dark else 0.62), 5: mix(T.card, T.s("spo"), 0.75), 10: T.s("spo")}
        for n in (3, 5, 10):
            ps = [plot.xy(q, 100 * self.D.attrition_win(q, n)) for q in [0.45 + i * 0.004 for i in range(101)]]
            plot.clip(surf)
            gfx.polyline(surf, shades[n], ps, 3)
            plot.unclip(surf)
        qm, qp = ts.get("q_mean") or {}, ts.get("q_paper") or {}
        mw = ts.get("model_win_at_mean_q") or {}
        paper = self.d["paper_spo"]
        for n, pv in zip((3, 5, 10), paper):
            q = qm.get(str(n))
            if q is not None:
                xy = plot.xy(q, mw.get(str(n), 100 * self.D.attrition_win(q, n)))
                gfx.dot(surf, shades[n], xy, 8, T.card)
                self.hits.circle(xy, 8, tip(f"우리 지휘관 · {n}대{n}", [(fmt(q, 3), "평균 q (JAX)", shades[n], "dot"),
                                                                     (f"{fmt(mw.get(str(n)), 1)}%", "모형 승률", None)],
                                            "final.json › teamsize.q_mean, model_win_at_mean_q"))
            qq = qp.get(str(n))
            if qq is not None:
                xy = plot.xy(qq, pv)
                gfx.marker(surf, "hollow", shades[n], xy, 8, T.card)
                self.hits.circle(xy, 8, tip(f"논문 값이 나오려면 · {n}대{n}", [(fmt(qq, 3), "필요한 q", shades[n], "hollow"),
                                                                           (f"{pv}%", "논문 승률", None)],
                                            "final.json › teamsize.q_paper"))
        for n in (3, 5, 10):
            ps = plot.xy(0.565, 100 * self.D.attrition_win(0.565, n))
            halo_label(surf, f"{n}대{n}", ps, 14, T.ink2)
        legend(surf, L.right - 32, L.y + 34, [("우리 지휘관 (평균 q)", T.ink2, "dot"), ("논문 승률이 요구하는 q", T.ink2, "hollow")], 14,
               anchor="right")
        R = pygame.Rect(area.x + lw + 24, area.y, CW - lw - 24, area.h)
        gfx.card(surf, R, 18)
        x, y = R.x + 28, R.y + 28
        text.draw(surf, "q (상대 손실 비율)", (x, y), 15, T.muted, "semibold")
        y += 36
        text.draw(surf, "크기", (x, y), 14, T.muted, "semibold")
        text.draw(surf, "우리 (JAX)", (x + 110, y), 14, T.muted, "semibold")
        text.draw(surf, "논문이 요구", (x + 250, y), 14, T.muted, "semibold")
        y += 30
        for n in (3, 5, 10):
            text.draw(surf, f"{n}대{n}", (x, y), 17, T.ink, "semibold")
            text.draw(surf, fmt(qm.get(str(n)), 3), (x + 110, y), 17, T.ink, "bold", tabular=True)
            text.draw(surf, fmt(qp.get(str(n)), 3), (x + 250, y), 17, T.ink2, tabular=True)
            y += 34
        y += 10
        text.draw(surf, "모형 승률 (우리 q)", (x, y), 15, T.muted, "semibold")
        text.draw(surf, " → ".join(fmt(mw.get(str(n)), 1) for n in (3, 5, 10)) + "%", (x, y + 26), 24, T.ink, "bold")
        y += 80
        jt = ts.get("jsbsim") or {}
        note(surf, (x, y, R.w - 56, R.bottom - y - 28), "추세의 반전은 시드 탓이 아니다",
             f"JSBSim에서 시드 {jt.get('n', '–')}개 모두 10대10 > 3대3 (+{fmt(jt.get('d_min'), 1)} ~ +{fmt(jt.get('d_max'), 1)}%p). "
             "논문의 90 → 87 → 83%가 나오려면 q가 0.75 → 0.61로 크게 떨어져야 한다. 전투 규칙(탄약, 추락)이 논문의 환경과 다르다는 "
             "신호로 해석한다.", T.s("spo"))

    def variants(self):
        def s(v, sim="jsbsim", n=3):
            def f():
                self.view.set(v, notify=False)
                self.sim.set(sim, notify=False)
                self.size.set(n, notify=False)
            return f
        return [(v, s(v)) for v, _ in VIEWS]

    def table(self):
        v, sim = self.view.value, self.sim.value
        if v in ("seed", "crash"):
            pts = sorted([p for p in self.d["points"] if p["size"] == 3 and p["sim"] == sim and p["algo"] in ("MA-SPO", "MA-PPO")],
                         key=lambda p: (p["algo"], -p["win"]))
            rows = [[p["algo"], "RLlib식" if p["family"] == "RLlib" else "공개 코드식", p["seed"], fmt(p["win"], 1),
                     fmt(p["self_crash"], 3), fmt(p["shot_down"], 3)] for p in pts]
            return (f"3대3 · {self.simname()}", ["알고리즘", "방식", "시드", "승률 %", "판당 자기 추락", "판당 격추당함"], rows)
        if v == "style":
            rows = [[s_["label"], fmt(s_["diff"], 1, True), "–" if s_["p"] is None else fmt(s_["p"], 3), s_["src"]]
                    for s_ in self.d["style"] if s_["sim"] == sim]
            return (f"업데이트 방식 · {self.simname()} 3대3", ["비교", "RLlib − 공개 (%p)", "p", "출처"], rows)
        if v == "ammo":
            n = self.size.value
            rows = [[r["algo"], "RLlib식" if r["family"] == "RLlib" else "공개 코드식", r["seed"], fmt(r[n][0], 1),
                     fmt(r[n][1], 1) if r[n][1] is not None else "–"] for r in self.d["ammo_rows"]]
            return (f"탄약 규칙 · {n}대{n} · JAX", ["알고리즘", "방식", "시드", "연사 10회 %", "무제한 %"], rows)
        if v == "cause":
            rows = [[r["scope"], r["battles"], r["cause_floor_per_battle"], r["cause_ceiling_per_battle"], r["cause_boundary_per_battle"],
                     r["cause_overload_per_battle"], r["shot_down_per_battle"]] for r in self.d["causes"]]
            return ("추락 원인 (판당)", ["지휘관", "판", "하한", "상한", "경계", "하중", "격추당함"], rows)
        ts = self.d.get("teamsize") or {}
        rows = [[f"{n}대{n}", fmt((ts.get("q_mean") or {}).get(str(n)), 3), fmt((ts.get("q_paper") or {}).get(str(n)), 3),
                 fmt((ts.get("model_win_at_mean_q") or {}).get(str(n)), 1)] for n in (3, 5, 10)]
        return ("편대 크기 소모 모형", ["크기", "우리 q", "논문이 요구하는 q", "모형 승률 %"], rows)
