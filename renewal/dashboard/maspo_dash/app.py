"""Window, sidebar navigation, page switching with transitions, tooltips, screenshots and headless export."""
from __future__ import annotations

import datetime
import os
import sys

import pygame

from . import anim, gfx, text
from .anim import Tween, ease_out_cubic
from .chart import draw_highlight, draw_tooltip
from .layout import CONTENT, H, SIDEBAR_W, W, X0
from .theme import T

HERE = os.path.dirname(os.path.abspath(__file__))
DASH = os.path.dirname(HERE)
SCREENS = os.path.join(DASH, "screens")

NAV_Y = 132
NAV_H = 50


def shortcut_label(i):
    if i < 9:
        return str(i + 1)
    if i == 9:
        return "0"
    return "⇧" + str(i - 9)


class App:
    def __init__(self, data, headless=False, theme="light", start_page=0):
        self.data = data
        self.headless = headless
        T.set(theme)
        self.canvas = pygame.Surface((W, H))
        self.layer = pygame.Surface((W, H))
        self.layer_key = None
        self.mouse = None
        self.toast = None
        self.help = False
        self.show_table = False
        self.table_off = 0
        self.fullscreen = False
        self.window_size = (1600, 900)
        self.screen = None
        self.trans = None
        self.fade = None
        self.nav_hover = None
        from .pages import PAGES
        self.pages = []
        for cls in PAGES:
            try:
                self.pages.append(cls(self, len(self.pages) + 1, len(PAGES)))
            except Exception:  # noqa: BLE001 — a page that fails to build is skipped, the rest of the app still runs
                import traceback
                print(f"[dashboard] page {cls.__name__} failed to build:", file=sys.stderr)
                traceback.print_exc()
        for p in self.pages:
            p.total = len(self.pages)
        self.idx = max(0, min(start_page, len(self.pages) - 1))
        self.nav_y = Tween(float(NAV_Y + self.idx * NAV_H), 0.32, ease_out_cubic)
        for p in self.pages:
            p.layout_controls()
        self.theme_btn = pygame.Rect(24, H - 140, SIDEBAR_W - 48, 44)
        self.help_btn = pygame.Rect(24, H - 86, SIDEBAR_W - 48, 40)

    @property
    def page(self):
        return self.pages[self.idx]

    # ------------------------------------------------------------------ window
    def open_window(self):
        if sys.platform == "win32":
            try:
                import ctypes
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:  # noqa: BLE001
                try:
                    ctypes.windll.user32.SetProcessDPIAware()
                except Exception:  # noqa: BLE001
                    pass
        pygame.display.init()
        info = pygame.display.Info()
        dw, dh = info.current_w or 1920, info.current_h or 1080
        w, h = 1600, 900
        if w > dw * 0.92 or h > dh * 0.88:
            s = min(dw * 0.92 / w, dh * 0.88 / h)
            w, h = int(w * s), int(h * s)
        self.window_size = (w, h)
        self.desktop = (dw, dh)
        self.screen = pygame.display.set_mode((w, h), pygame.RESIZABLE)
        pygame.display.set_caption("MA-SPO 재현 연구 대시보드")
        try:
            icon = pygame.Surface((64, 64), pygame.SRCALPHA)
            gfx.jet_glyph(icon, T.s("spo"), (32, 32), 26, -1.5708)
            pygame.display.set_icon(icon)
        except Exception:  # noqa: BLE001
            pass

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        if self.fullscreen:
            self.window_size = self.screen.get_size()
            self.screen = pygame.display.set_mode(self.desktop, pygame.FULLSCREEN)
        else:
            self.screen = pygame.display.set_mode(self.window_size, pygame.RESIZABLE)

    def view(self):
        sw, sh = self.screen.get_size()
        s = min(sw / W, sh / H)
        vw, vh = int(W * s), int(H * s)
        return s, (sw - vw) // 2, (sh - vh) // 2, vw, vh

    def to_logical(self, pos):
        s, ox, oy, vw, vh = self.view()
        x, y = (pos[0] - ox) / s, (pos[1] - oy) / s
        if 0 <= x < W and 0 <= y < H:
            return (x, y)
        return None

    # ------------------------------------------------------------------ navigation
    def go(self, i):
        i = max(0, min(len(self.pages) - 1, i))
        if i == self.idx:
            return
        old = self.canvas.subsurface(CONTENT).copy()
        direction = 1 if i > self.idx else -1
        self.idx = i
        self.layer_key = None
        self.nav_y.set(float(NAV_Y + i * NAV_H))
        if not anim.INSTANT:
            self.trans = (old, anim.now(), direction)
        self.show_table = False

    def set_theme(self, name):
        T.set(name)
        self.layer_key = None

    def say(self, msg, sec=2.6):
        self.toast = (msg, anim.now() + sec)

    def screenshot(self):
        os.makedirs(SCREENS, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        name = f"shot_{self.page.num:02d}_{self.page.key}_{T.name}_{stamp}.png"
        path = os.path.join(SCREENS, name)
        pygame.image.save(self.canvas, path)
        self.say(f"스크린샷 저장: screens/{name}")

    # ------------------------------------------------------------------ events
    def handle(self, e):
        if e.type == pygame.QUIT:
            return False
        if e.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP, pygame.MOUSEWHEEL):
            if hasattr(e, "pos"):
                self.mouse = self.to_logical(e.pos)
        if e.type == pygame.WINDOWLEAVE:
            self.mouse = None
        if self.show_table and e.type == pygame.MOUSEWHEEL:
            self.table_off = max(0, self.table_off - 3 * e.y)
            return True
        if e.type == pygame.KEYDOWN:
            mods = pygame.key.get_mods()
            if self.show_table and e.key in (pygame.K_DOWN, pygame.K_UP, pygame.K_PAGEDOWN, pygame.K_PAGEUP):
                step = {pygame.K_DOWN: 1, pygame.K_UP: -1, pygame.K_PAGEDOWN: 20, pygame.K_PAGEUP: -20}[e.key]
                self.table_off = max(0, self.table_off + step)
                return True
            if self.page.on_event(e, self.mouse):
                return True
            if e.key in (pygame.K_RIGHT, pygame.K_PAGEDOWN):
                self.go(self.idx + 1)
            elif e.key in (pygame.K_LEFT, pygame.K_PAGEUP):
                self.go(self.idx - 1)
            elif e.key == pygame.K_HOME:
                self.go(0)
            elif e.key == pygame.K_END:
                self.go(len(self.pages) - 1)
            elif pygame.K_0 <= e.key <= pygame.K_9 or pygame.K_KP0 <= e.key <= pygame.K_KP9:
                d = (e.key - pygame.K_0) if e.key <= pygame.K_9 else (e.key - pygame.K_KP0)
                i = 9 if d == 0 else d - 1
                if mods & pygame.KMOD_SHIFT:
                    i = 9 + d if d > 0 else 19
                if i < len(self.pages):
                    self.go(i)
            elif e.key == pygame.K_t:
                self.set_theme("dark" if T.name == "light" else "light")
            elif e.key == pygame.K_s:
                self.screenshot()
            elif e.key == pygame.K_F11:
                self.toggle_fullscreen()
            elif e.key in (pygame.K_h, pygame.K_SLASH, pygame.K_F1):
                self.help = not self.help
            elif e.key == pygame.K_v:
                if self.page.table():
                    self.show_table = not self.show_table
                    self.table_off = 0
                else:
                    self.say("이 페이지에는 표 보기가 없습니다")
            elif e.key == pygame.K_ESCAPE:
                if self.help or self.show_table:
                    self.help = self.show_table = False
                elif self.fullscreen:
                    self.toggle_fullscreen()
            elif e.key == pygame.K_q and (mods & pygame.KMOD_CTRL):
                return False
            return True
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and self.mouse:
            if self.help or self.show_table:
                self.help = self.show_table = False
                return True
            mx, my = self.mouse
            if mx < SIDEBAR_W:
                if self.theme_btn.collidepoint(self.mouse):
                    self.set_theme("dark" if T.name == "light" else "light")
                    return True
                if self.help_btn.collidepoint(self.mouse):
                    self.help = True
                    return True
                i = int((my - NAV_Y) // NAV_H)
                if 0 <= i < len(self.pages) and my >= NAV_Y:
                    self.go(i)
                return True
        if self.page.controls_event(e, self.mouse):
            self.layer_key = None
            return True
        self.page.on_event(e, self.mouse)
        return True

    # ------------------------------------------------------------------ drawing
    def draw_sidebar(self, surf):
        r = pygame.Rect(0, 0, SIDEBAR_W, H)
        pygame.draw.rect(surf, T.sidebar, r)
        pygame.draw.line(surf, T.border, (SIDEBAR_W - 1, 0), (SIDEBAR_W - 1, H), 1)
        gfx.rrect(surf, T.s("spo"), pygame.Rect(26, 34, 44, 44), 12)
        gfx.jet_glyph(surf, (255, 255, 255), (48, 56), 15, -1.5708)
        text.draw(surf, "MA-SPO 재현 연구", (84, 34), 21, T.ink, "bold")
        text.draw(surf, "계층형 강화학습 공중전 대시보드", (84, 62), 13, T.muted)
        hy = self.nav_y.get()
        hl = pygame.Rect(14, int(hy), SIDEBAR_W - 28, NAV_H - 4)
        gfx.rrect(surf, T.active, hl, 10)
        gfx.rrect(surf, T.accent, pygame.Rect(14, int(hy) + 12, 4, NAV_H - 28), 2)
        self.nav_hover = None
        for i, p in enumerate(self.pages):
            y = NAV_Y + i * NAV_H
            rr = pygame.Rect(14, y, SIDEBAR_W - 28, NAV_H - 4)
            act = i == self.idx
            if self.mouse and rr.collidepoint(self.mouse) and not act:
                gfx.rrect(surf, T.hover, rr, 10)
                self.nav_hover = i
            text.draw(surf, f"{i + 1:02d}", (34, y + 13), 14, T.accent if act else T.faint, "semibold", tabular=True)
            text.draw(surf, p.nav, (66, y + 6), 16, T.ink if act else T.ink2, "semibold" if act else "medium")
            text.draw(surf, p.nav_en, (66, y + 27), 12, T.muted if act else T.faint)
            sc = shortcut_label(i)
            text.draw(surf, sc, (SIDEBAR_W - 34, y + 13), 12, T.faint, "medium", anchor="topright")
        hov = self.mouse is not None and self.theme_btn.collidepoint(self.mouse)
        gfx.rrect(surf, T.hover if hov else T.control, self.theme_btn, 12)
        c = (self.theme_btn.x + 26, self.theme_btn.centery)
        if T.dark:
            gfx.icon_sun(surf, T.ink, c, 11)
            lab = "라이트 모드로 (T)"
        else:
            gfx.icon_moon(surf, T.ink, c, 11, bg=T.hover if hov else T.control)
            lab = "다크 모드로 (T)"
        text.draw(surf, lab, (self.theme_btn.x + 48, self.theme_btn.centery), 15, T.ink2, "medium", anchor="midleft")
        hov = self.mouse is not None and self.help_btn.collidepoint(self.mouse)
        if hov:
            gfx.rrect(surf, T.hover, self.help_btn, 10)
        text.draw(surf, "←/→ 이동 · S 저장 · V 표 · ? 도움말", (self.help_btn.x + 4, self.help_btn.centery), 13,
                  T.muted, anchor="midleft")

    def render_layer(self):
        p = self.page
        key = (T.name, p.num, p.static_key())
        if key == self.layer_key and not p.animating() and not p.live():
            return
        # cross-fade the chart area when a toggle changes the view of the same page (pages with their own data tweens
        # or continuous animation animate themselves)
        if (self.layer_key is not None and self.layer_key[1] == p.num and key != self.layer_key and not p.tweens
                and not p.live() and not anim.INSTANT and not self.trans):
            self.fade = (self.layer.subsurface(CONTENT).copy(), anim.now())
        self.layer.fill(T.bg)
        p.hits.clear()
        p.draw_header(self.layer)
        p.draw_static(self.layer, p.area)
        p.draw_footnote(self.layer)
        self.layer_key = key

    def frame(self):
        now = anim.now()
        self.render_layer()
        c = self.canvas
        c.fill(T.bg)
        p = self.page
        if self.trans:
            old, t0, d = self.trans
            t = (now - t0) / 0.34
            if t >= 1:
                self.trans = None
            else:
                e = ease_out_cubic(t)
                full = self.layer.copy()
                p.draw_controls(full, None)
                fr = full.subsurface(CONTENT).copy()
                old.set_alpha(int(255 * (1 - e)))
                c.blit(old, (SIDEBAR_W - d * 40 * e, 0))
                fr.set_alpha(int(255 * e))
                c.blit(fr, (SIDEBAR_W + d * 40 * (1 - e), 0))
                pygame.draw.rect(c, T.sidebar, (0, 0, SIDEBAR_W, H))
        if not self.trans:
            c.blit(self.layer, CONTENT.topleft, CONTENT)
            if self.fade:
                old, t0 = self.fade
                t = (now - t0) / 0.22
                if t >= 1:
                    self.fade = None
                else:
                    old.set_alpha(int(255 * (1 - ease_out_cubic(t))))
                    c.blit(old, CONTENT.topleft)
            p.draw_controls(c, self.mouse)
            hover = None if (self.help or self.show_table) else p.hits.find(self.mouse)
            p.draw_dynamic(c, self.mouse, hover)
            if hover:
                draw_highlight(c, hover[3])
                draw_tooltip(c, self.mouse, hover[2], CONTENT)
        self.draw_sidebar(c)
        if self.show_table:
            self.draw_table(c)
        if self.help:
            self.draw_help(c)
        if self.toast:
            msg, until = self.toast
            if now > until:
                self.toast = None
            else:
                w = text.width(msg, 16, "medium") + 48
                r = pygame.Rect(0, 0, w, 48)
                r.midbottom = (CONTENT.centerx, H - 34)
                gfx.shadow(c, r, 24, 14, 60, 4)
                gfx.rrect(c, T.tip_bg, r, 24)
                text.draw(c, msg, r.center, 16, T.tip_ink, "medium", anchor="center")

    def draw_help(self, c):
        veil = pygame.Surface((W, H), pygame.SRCALPHA)
        veil.fill((0, 0, 0, 110))
        c.blit(veil, (0, 0))
        r = pygame.Rect(0, 0, 760, 560)
        r.center = (W // 2, H // 2)
        gfx.card(c, r, 20)
        text.draw(c, "단축키", (r.x + 44, r.y + 40), 28, T.ink, "bold")
        text.draw(c, "Keyboard shortcuts", (r.x + 44, r.y + 80), 16, T.muted)
        rows = [("← / →, PgUp / PgDn", "이전 / 다음 페이지"), ("1 – 9, 0", "페이지 1 – 10으로 이동"),
                ("Shift + 1 – 5", "페이지 11 – 15로 이동"), ("T", "라이트 / 다크 테마 바꾸기"),
                ("S", "지금 화면을 PNG로 저장 (screens/)"), ("V", "이 페이지의 데이터 표 보기"),
                ("F11 / Esc", "전체 화면 켜기 / 끄기"), ("마우스", "점·막대 위에 올리면 정확한 값"),
                ("3D 리플레이", "끌기 회전 · 오른쪽 끌기 이동 · 휠 확대 · Space 재생")]
        y = r.y + 130
        for k, v in rows:
            kr = text.draw(c, k, (r.x + 44, y), 17, T.ink, "semibold")
            text.draw(c, v, (r.x + 300, y), 17, T.ink2)
            y += 42
        text.draw(c, "아무 곳이나 클릭하거나 Esc로 닫기", (r.centerx, r.bottom - 34), 14, T.muted, anchor="center")

    def draw_table(self, c):
        tb = self.page.table()
        if not tb:
            return
        title, headers, rows = tb
        veil = pygame.Surface((W, H), pygame.SRCALPHA)
        veil.fill((0, 0, 0, 110))
        c.blit(veil, (0, 0))
        ncol = len(headers)
        colw = [max([text.width(str(h), 15, "semibold")] + [text.width(str(rw[i]), 15, tabular=True) for rw in rows]) + 36
                for i, h in enumerate(headers)]
        w = min(W - SIDEBAR_W - 120, sum(colw) + 80)
        maxrows = min(len(rows), 25)
        self.table_off = max(0, min(self.table_off, len(rows) - maxrows))
        h = 160 + 32 * maxrows
        r = pygame.Rect(0, 0, w, h)
        r.center = (CONTENT.centerx, H // 2)
        gfx.card(c, r, 20)
        text.draw(c, "표 보기 · " + title, (r.x + 40, r.y + 32), 22, T.ink, "bold")
        x = r.x + 40
        y = r.y + 84
        for i, hd in enumerate(headers):
            text.draw(c, str(hd), (x, y), 15, T.muted, "semibold")
            x += colw[i]
        pygame.draw.line(c, T.grid, (r.x + 40, y + 28), (r.right - 40, y + 28), 1)
        y += 40
        for rw in rows[self.table_off:self.table_off + maxrows]:
            x = r.x + 40
            for i, v in enumerate(rw):
                text.draw(c, str(v), (x, y), 15, T.ink2, tabular=True)
                x += colw[i]
            y += 32
        if len(rows) > maxrows:
            text.draw(c, f"{self.table_off + 1}–{self.table_off + maxrows} / {len(rows)}행 · 휠 또는 ↑/↓로 스크롤 · Esc 닫기",
                      (r.x + 40, r.bottom - 40), 14, T.muted, tabular=True)
        else:
            text.draw(c, "Esc 또는 V로 닫기", (r.x + 40, r.bottom - 40), 14, T.muted)

    def present(self):
        sw, sh = self.screen.get_size()
        if (sw, sh) == (W, H):
            self.screen.blit(self.canvas, (0, 0))
        else:
            s, ox, oy, vw, vh = self.view()
            self.screen.fill(T.bg)
            self.screen.blit(pygame.transform.smoothscale(self.canvas, (vw, vh)), (ox, oy))
        pygame.display.flip()

    # ------------------------------------------------------------------ loops
    def run(self):
        self.open_window()
        clock = pygame.time.Clock()
        running = True
        last = anim.now()
        while running:
            for e in pygame.event.get():
                if self.handle(e) is False:
                    running = False
            t = anim.now()
            dt, last = t - last, t
            self.page.update(dt)
            self.frame()
            self.present()
            busy = (self.trans or self.fade or self.page.animating() or self.page.live() or self.nav_y.active
                    or self.page.controls_animating())
            clock.tick(60 if busy else 40)
        pygame.quit()

    def export(self, out_dir=SCREENS, themes=("light", "dark"), only=None):
        anim.INSTANT = True
        os.makedirs(out_dir, exist_ok=True)
        saved = []
        for th in themes:
            self.set_theme(th)
            for i, p in enumerate(self.pages):
                if only and p.key not in only and str(p.num) not in only:
                    continue
                self.idx = i
                self.nav_y.set(float(NAV_Y + i * NAV_H), instant=True)
                for suffix, setup in p.variants():
                    if setup:
                        setup()
                    self.layer_key = None
                    p.layout_controls()
                    for c in p.controls:
                        if hasattr(c, "pill_x") and c.rects:
                            k = c._index()
                            c.pill_x.set(float(c.rects[k].x), instant=True)
                            c.pill_w.set(float(c.rects[k].w), instant=True)
                    mm = os.environ.get("MASPO_MOUSE")
                    self.mouse = tuple(float(v) for v in mm.split(",")) if mm else None
                    self.frame()
                    name = f"{p.num:02d}_{p.key}{('_' + suffix) if suffix else ''}_{th}.png"
                    pygame.image.save(self.canvas, os.path.join(out_dir, name))
                    saved.append(name)
                if p.variants() and p.variants()[0][1]:
                    p.variants()[0][1]()
        anim.INSTANT = False
        return saved
