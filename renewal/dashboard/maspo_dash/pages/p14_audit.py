"""14 Audit: 13 undocumented differences (N1–N13) between the paper and the public code/configuration."""
from __future__ import annotations

import pygame

from .. import gfx, text
from ..chart import tip
from ..layout import CW, X0
from ..theme import T, mix
from .base import Page
from .common import note, pill

LINKS = {"N1": ("drivers", "차이를 만드는 요인"), "N2": ("drivers", "탄약 규칙"), "N3": ("drivers", "업데이트 방식"),
         "N4": ("drivers", "업데이트 방식"), "N5": ("table1", "Table I 시드별"), "N8": ("drivers", "추락 원인"),
         "N10": ("duel", "1대1 결투"), "N12": ("options", "옵션 선택"), "N13": ("duel", "1대1 결투")}
VIEW = {"N2": "ammo", "N3": "style", "N4": "style", "N8": "cause", "N1": "seed"}
KEY5 = {"N1", "N2", "N3", "N4", "N5"}


def severity(effect: str):
    e = effect
    if e.startswith("큼"):
        return "큼", T.bad
    if "주원인" in e:
        return "주원인", T.warn
    if "재현 안 됨" in e:
        return "재현 안 됨", T.warn
    if e.startswith("작음") or "작은" in e or "작음" in e:
        return "작음", mix(T.muted, T.card, 0.1)
    if "해소" in e:
        return "해소", T.good
    return "기록", mix(T.muted, T.card, 0.3)


class Audit(Page):
    key = "audit"
    nav = "감사 N1–N13"
    nav_en = "Audit N1–N13"
    title = "논문과 공개 코드를 한 줄씩 대조했다"
    title_en = "Audit of undocumented differences"
    takeaway = "논문에 적힌 사양은 모두 일치했다. 대신 논문에 없는 차이 13개를 찾았고, 결과에 영향을 줄 수 있는 5개는 직접 측정했다"
    subtitle = ("Line-by-line audit of paper, public code (commit b300fab) and configuration. Click a row to open the page where "
                "the difference is measured.")

    def build(self):
        self.a = self.D.audit()
        self.sources = self.a["src"]
        self.row_links = []

    def draw_static(self, surf, area):
        rows = self.a["rows"]
        lw = 1110
        L = pygame.Rect(area.x, area.y, lw, area.h)
        gfx.card(surf, L, 18)
        if not rows:
            self.missing(surf, L.inflate(-60, -120), "학위논문 부록 tab:audit")
            return
        text.draw(surf, "#", (L.x + 32, L.y + 26), 14, T.muted, "semibold")
        text.draw(surf, "논문에 없는 차이", (L.x + 104, L.y + 26), 14, T.muted, "semibold")
        text.draw(surf, "측정한 영향", (L.x + 760, L.y + 26), 14, T.muted, "semibold")
        top = L.y + 58
        rh = (L.h - 80) / len(rows)
        self.row_links = []
        for i, r in enumerate(rows):
            y = int(top + i * rh)
            rect = pygame.Rect(L.x + 16, y, lw - 32, int(rh) - 4)
            if r["id"] in KEY5:
                gfx.rrect(surf, mix(T.card, T.accent, 0.07), rect, 10)
            sev, col = severity(r["effect"])
            idr = pill(surf, (L.x + 32, rect.centery), r["id"], T.accent if r["id"] in KEY5 else T.control,
                       T.accent_ink if r["id"] in KEY5 else T.ink2, 14, anchor="midleft", pad=10, h=28)
            lines = text.wrap(r["what"], 16, 620, "medium")
            ty = rect.centery - (len(lines) * 22) // 2
            for k, ln in enumerate(lines[:2]):
                text.draw(surf, ln, (L.x + 104, ty + k * 22), 16, T.ink, "medium")
            pill(surf, (L.x + 760, rect.centery), sev, col, None, 12, anchor="midleft", pad=9, h=24)
            eff = r["effect"]
            elines = text.wrap(eff, 14, 230)
            ey = rect.centery - (len(elines[:2]) * 19) // 2
            for k, ln in enumerate(elines[:2]):
                text.draw(surf, ln, (L.x + 858, ey + k * 19), 14, T.ink2)
            en = self.a["en"].get(r["id"], {})
            link = LINKS.get(r["id"])
            rows_t = [(r["id"], r["what"], None)]
            if en:
                rows_t.append((en.get("effect", ""), en.get("what", ""), None))
            if link:
                rows_t.append(("→ " + link[1], "클릭하면 이동", T.accent))
            self.hits.rect(rect, tip(f"{r['id']} · {sev}", rows_t[1:] if en else rows_t, f"측정한 영향: {r['effect']}"))
            if link:
                self.row_links.append((rect, link[0], VIEW.get(r["id"])))
        # ---------------------------------------------------------------- right summary
        R = pygame.Rect(L.right + 24, area.y, CW - lw - 24, area.h)
        gfx.card(surf, R, 18)
        x, y = R.x + 28, R.y + 28
        text.draw(surf, "대조 결과", (x, y), 15, T.muted, "semibold")
        y += 34
        for lab, val, ok in (("논문에 적힌 사양", "모두 일치", True), ("논문에 없는 차이", f"{len(rows)}개", None),
                             ("결과에 영향 가능 (N1–N5)", "5개 · 모두 측정", None)):
            text.draw(surf, lab, (x, y), 15, T.ink2)
            text.draw(surf, val, (R.right - 28, y), 17, T.ink, "bold", anchor="topright")
            y += 36
        y += 10
        pygame.draw.line(surf, T.grid, (x, y), (R.right - 28, y), 1)
        y += 18
        text.draw(surf, "가장 큰 두 가지", (x, y), 15, T.muted, "semibold")
        y += 30
        note(surf, (x, y, R.w - 56, 200), "N2 · 탄약 규칙",
             f"{self.a.get('ammo_rule') or ''}. 무제한으로 평가하면 MA-SPO 3대3이 논문 수준으로 오른다.", T.bad)
        y += 150
        note(surf, (x, y, R.w - 56, 200), "N8 · 추락 규칙",
             "고도 상한 10 km와 9 g 추락 규칙도 논문에 없다. 우리 기체 손실의 약 62%가 자기 추락이다.", T.warn)
        y += 150
        note(surf, (x, y, R.w - 56, R.bottom - y - 24), "어떻게 찾았나",
             "논문 PDF, 저자 공개 코드(commit b300fab), 설정 파일을 한 줄씩 대조하고, 1저자에게 기술적 사실(결정 단위, 전투 길이, "
             "출발 배치, 기관포 원뿔, 배치 단위, 행동 공간)을 확인했다.", T.accent)

    def on_event(self, e, mouse):
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and mouse is not None:
            for rect, key, view in self.row_links:
                if rect.collidepoint(mouse):
                    for i, p in enumerate(self.app.pages):
                        if p.key == key:
                            if view and hasattr(p, "view"):
                                p.view.set(view, notify=False)
                                p.layout_controls()
                            self.app.go(i)
                            return True
        return False

    def table(self):
        return ("감사 N1–N13", ["#", "차이", "측정한 영향"], [[r["id"], r["what"], r["effect"]] for r in self.a["rows"]])
