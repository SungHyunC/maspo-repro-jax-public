"""11 Model-based rollout planner (test time, no retraining): per commander, per-battle aircraft accounting, McNemar."""
from __future__ import annotations

import pygame

from .. import gfx, text
from ..chart import Plot, fmt, legend, pfmt, sci, tip
from ..layout import CW, X0
from ..theme import T, mix
from ..widgets import Segmented
from .base import Page
from .common import note

OUT = ["win", "draw", "loss"]
OUTK = {"win": "승", "draw": "무", "loss": "패"}


class Planner(Page):
    key = "planner"
    nav = "미리 보기 플래너"
    nav_en = "Rollout planner"
    title = "15초 앞을 미리 굴려 보고 결정 바꾸기"
    title_en = "Rollout planner"
    @property
    def takeaway(self):
        jsb = self.sim.value == "jsbsim"
        win = (self.p["win_jsb"] if jsb else self.p["win_jax"]) or {}
        ch = self.p.get("changed") if jsb else (self.p.get("main_jax") or {}).get("changed")
        return (f"결정의 {fmt(ch, 1)}%만 바꿔도 {'JSBSim' if jsb else 'JAX'} 3대3 승률이 {fmt(win.get('off'), 1)} → "
                f"{fmt(win.get('on'), 1)}%: 격추가 두 배로 늘고 우리 추락은 거의 사라진다")
    subtitle = ("Test-time comparison with full state and access to the simulator. Settings were selected on one "
                "commander's JAX Table I battles; the JSBSim evaluation uses separate battles.")

    def build(self):
        self.p = self.D.planner()
        self.sources = self.p["src"]
        self.sim = Segmented([("jsbsim", "JSBSim"), ("jax", "JAX")], "jsbsim", self._chg, "시뮬레이터")
        self.controls = [self.sim]

    def _chg(self, v):
        self.app.layer_key = None

    def draw_static(self, surf, area):
        sim = self.sim.value
        rows = sorted([r for r in self.p["rows"] if r["sim"] == sim], key=lambda r: r["off"])
        lw = 720
        L = pygame.Rect(area.x, area.y, lw, area.h)
        gfx.card(surf, L, 18)
        self.chart_title(surf, L.x + 32, L.y + 26, f"지휘관별 3대3 승률 ({'JSBSim' if sim == 'jsbsim' else 'JAX'}, 100판씩)",
                         "회색 = 미리 보기 없음 · 색 = 미리 보기 · 같은 100판" + (" (판 단위 짝)" if sim == "jsbsim" else ""))
        col = T.s("planner")
        plot = Plot((L.x + 170, L.y + 118, lw - 330, L.h - 222), (55, 100), (-0.5, max(1, len(rows)) - 0.5))
        plot.grid_x(surf, [60, 70, 80, 90, 100], lambda v: fmt(v, 0))
        rh = plot.rect.h / max(1, len(rows))
        if sim == "jsbsim":
            text.draw(surf, "새로 이김 / 잃음", (L.right - 128, L.y + 98), 12, T.muted, "semibold", anchor="midtop")
            text.draw(surf, "McNemar p", (L.right - 40, L.y + 98), 12, T.muted, "semibold", anchor="midtop")
        for i, r in enumerate(rows):
            y = plot.rect.y + (i + 0.5) * rh
            name = r["commander"].replace("RLlib", "RLlib식").replace("public", "공개 코드식")
            text.draw(surf, name, (plot.rect.x - 14, y), 14, T.ink2, anchor="midright")
            xa, xb = plot.x(r["off"]), plot.x(r["on"])
            pygame.draw.line(surf, mix(T.card, col, 0.5), (xa, y), (xb, y), 3)
            gfx.dot(surf, T.faint, (xa, y), 6, T.card)
            gfx.dot(surf, col, (xb, y), 7, T.card)
            rows_t = [(f"{fmt(r['off'], 0)}%", "미리 보기 없음", T.faint, "dot"), (f"{fmt(r['on'], 0)}%", "미리 보기", col, "dot"),
                      (f"{fmt(r['crash_off'], 2)} → {fmt(r['crash_on'], 2)}대", "판당 우리 추락", None),
                      (f"{fmt(r['changed'], 1)}%", "바뀐 결정", None)]
            if sim == "jsbsim" and r["gained"] is not None:
                text.draw(surf, f"{int(r['gained'])} / {int(r['lost'])}", (L.right - 128, y), 13, T.ink2, anchor="center", tabular=True)
                text.draw(surf, sci(r["mcnemar"], 1) if r["mcnemar"] and r["mcnemar"] < 0.001 else fmt(r["mcnemar"], 3),
                          (L.right - 40, y), 13, T.ink2, anchor="center", tabular=True)
                rows_t += [(f"{int(r['gained'])} / {int(r['lost'])}", "새로 이긴 판 / 잃은 판", None), (pfmt(r["mcnemar"]), "McNemar", None)]
            self.hits.rect(pygame.Rect(L.x + 20, y - rh / 2, lw - 40, rh), tip(f"{name} ({r['battles']}판)", rows_t, "planner_pairs.csv"),
                           hl=("line", [(xa, y), (xb, y)]))
        win = self.p["win_jsb"] if sim == "jsbsim" else self.p["win_jax"]
        if win:
            text.draw(surf, f"평균 {fmt(win.get('off'), 1)} → {fmt(win.get('on'), 1)}%", (L.x + 32, L.bottom - 44), 18, T.ink, "bold")
            text.draw(surf, f"16/16 상승 · 부호 검정 {pfmt(self.p.get('p_sign'))}", (L.right - 32, L.bottom - 40), 14, T.muted,
                      anchor="topright")
        # ---------------------------------------------------------------- accounting
        rx = L.right + 24
        rw = CW - lw - 24
        A = pygame.Rect(rx, area.y, rw, 330)
        gfx.card(surf, A, 18)
        self.chart_title(surf, A.x + 28, A.y + 26, "판당 잃은 기체 회계 (3대3, 지휘관 16개 평균)",
                         "왼쪽 = 우리가 잃은 기체 · 오른쪽 = 상대가 잃은 기체")
        pb = self.p["per_battle_jsb"] if sim == "jsbsim" else self.p["per_battle_jax"]
        if pb:
            mid = A.x + 150 + (rw - 200) // 2
            sc = (rw - 260) / 2 / 3.0
            parts_l = [("own_self_crash", "우리 자기 추락", T.s("geo")), ("own_shot_down", "우리가 격추당함", T.s("red"))]
            parts_r = [("shoot_downs", "우리가 격추", T.s("blue")), ("opp_self_crash", "상대 자기 추락", mix(T.card, T.s("blue"), 0.4))]
            for j, (lab, k) in enumerate((("미리 보기 없음", 0), ("미리 보기", 1))):
                y = A.y + 120 + j * 74
                text.draw(surf, lab, (A.x + 28, y + 15), 15, T.ink, "semibold", anchor="midleft")
                x = mid
                for key, nm, c in parts_l:
                    v = pb[key][k]
                    w = v * sc
                    r = pygame.Rect(int(x - w), y, max(1, int(w) - 2), 30)
                    gfx.rrect(surf, c, r, 4)
                    self.hits.rect(r, tip(f"{lab} · {nm}", [(f"{fmt(v, 2)}대", "판당", c, "rect")], "numbers.json › F.*.per_battle"))
                    x -= w
                text.draw(surf, fmt(pb["own_self_crash"][k] + pb["own_shot_down"][k], 2), (x - 8, y + 15), 14, T.ink, "bold",
                          anchor="midright", tabular=True)
                x = mid + 2
                for key, nm, c in parts_r:
                    v = pb[key][k]
                    w = v * sc
                    r = pygame.Rect(int(x), y, max(1, int(w) - 2), 30)
                    gfx.rrect(surf, c, r, 4)
                    self.hits.rect(r, tip(f"{lab} · {nm}", [(f"{fmt(v, 2)}대", "판당", c, "rect")], "numbers.json › F.*.per_battle"))
                    x += w
                text.draw(surf, fmt(pb["shoot_downs"][k] + pb["opp_self_crash"][k], 2), (x + 8, y + 15), 14, T.ink, "bold",
                          anchor="midleft", tabular=True)
            pygame.draw.line(surf, T.axis, (mid, A.y + 108), (mid, A.y + 232), 2)
            legend(surf, A.x + 28, A.bottom - 34, [(nm, c, "rect") for _, nm, c in parts_l + parts_r], 13, 16)
            if "battle_length_steps" in pb:
                bl = pb["battle_length_steps"]
                text.draw(surf, f"전투 길이 {bl[0]} → {bl[1]} 지휘 스텝", (A.right - 28, A.y + 30), 14, T.ink2, "semibold",
                          anchor="topright")
        else:
            self.missing(surf, A.inflate(-60, -100), "numbers.json › F.*.per_battle")
        # ---------------------------------------------------------------- McNemar / pairing
        M = pygame.Rect(rx, A.bottom + 24, rw, area.bottom - A.bottom - 24)
        gfx.card(surf, M, 18)
        if sim == "jsbsim":
            tr = self.p["trans"] or {}
            self.chart_title(surf, M.x + 28, M.y + 26, "같은 전투 1,600판에서 결과가 어떻게 바뀌었나", "행 = 미리 보기 없음, 열 = 미리 보기 (판 수)")
            cs, ch = 104, 54
            gx, gy = M.x + 150, M.y + 132
            for j, o in enumerate(OUT):
                text.draw(surf, OUTK[o], (gx + j * cs + cs // 2, gy - 12), 15, T.ink2, "semibold", anchor="midbottom")
            tot = sum(tr.values()) or 1
            for i, a in enumerate(OUT):
                text.draw(surf, OUTK[a], (gx - 16, gy + i * ch + ch // 2), 15, T.ink2, "semibold", anchor="midright")
                for j, b in enumerate(OUT):
                    v = tr.get(f"{a}->{b}", 0)
                    r = pygame.Rect(gx + j * cs, gy + i * ch, cs - 4, ch - 4)
                    if a != "win" and b == "win":
                        fill = mix(T.card, T.s("planner"), 0.25 + 0.6 * min(1, v / 250))
                    elif a == "win" and b != "win":
                        fill = mix(T.card, T.muted, 0.35)
                    else:
                        fill = T.card2 if a != b else mix(T.card2, T.muted, 0.12)
                    gfx.rrect(surf, fill, r, 8)
                    text.draw(surf, f"{v:,}", r.center, 17, T.on(fill), "bold", anchor="center", tabular=True)
                    self.hits.rect(r, tip(f"{OUTK[a]} → {OUTK[b]}", [(f"{v:,}판", f"전체 {tot:,}판 중", fill, "rect")],
                                          "plan_summary.json › jsbsim.per_commander[*].outcomes"))
            gl = self.p.get("gained_lost") or {}
            x = gx + 3 * cs + 36
            y = gy - 6
            rr = text.draw(surf, f"+{gl.get('gained', '–')}", (x, y), 40, T.ink, "bold")
            text.draw(surf, "판 새로 이김", (rr.right + 8, rr.bottom - 10), 14, T.ink2, anchor="bottomleft")
            rr = text.draw(surf, f"−{gl.get('lost', '–')}", (x, y + 56), 40, T.muted, "bold")
            text.draw(surf, "판 잃음", (rr.right + 8, rr.bottom - 10), 14, T.ink2, anchor="bottomleft")
            text.draw(surf, f"지휘관별 McNemar p 최댓값 {fmt(self.p.get('mcnemar_max'), 2)}", (x, y + 120), 14, T.muted)
            text.draw(surf, f"미리 보기를 끈 실행 = 저장된 Table I 전투 {self.p.get('identical', '–')}", (M.x + 28, M.bottom - 40), 14,
                      T.muted)
        else:
            pn = self.p.get("pairing_note") or {}
            self.chart_title(surf, M.x + 28, M.y + 26, "JAX는 지휘관 단위로만 비교한다", "판 단위 짝 비교는 JSBSim에서만")
            sw = pn.get("same_commander_wins") or ["–", "–"]
            note(surf, (M.x + 28, M.y + 110, rw - 56, 160), "같은 지휘관, 같은 100판인데",
                 f"배치 배열만 바꿔도 부동소수점 차이가 혼돈으로 커져 {pn.get('battles_flipped', '–')}판의 승패가 바뀐다 "
                 f"(승 {sw[0]} → {sw[1]}판, 승률은 거의 같음). 그래서 JAX에서는 '새로 이긴 판' 같은 판 단위 짝 비교를 하지 않는다.",
                 T.s("jax"))
            mj = self.p.get("main_jax") or {}
            text.draw(surf, f"결정 바꾼 비율 {fmt(mj.get('changed'), 1)}% · 지휘관당 {fmt(mj.get('wall_h'), 1)} h (1g 조각, 100판)",
                      (M.x + 28, M.bottom - 40), 14, T.muted)

    def variants(self):
        def s(v):
            def f():
                self.sim.set(v, notify=False)
            return f
        return [("", s("jsbsim")), ("jax", s("jax"))]

    def table(self):
        sim = self.sim.value
        rows = [[r["commander"], fmt(r["off"], 0), fmt(r["on"], 0), fmt(r["crash_off"], 2), fmt(r["crash_on"], 2),
                 fmt(r["changed"], 1), "–" if r["gained"] is None else int(r["gained"]), "–" if r["lost"] is None else int(r["lost"])]
                for r in self.p["rows"] if r["sim"] == sim]
        return (f"미리 보기 ({sim})", ["지휘관", "없음 %", "있음 %", "추락 없음", "추락 있음", "바뀐 결정 %", "새 승", "잃은 승"], rows)
