"""MA-SPO reproduction dashboard (pygame-ce).

    .venv\\Scripts\\python run.py                    # window 1600x900 (resizable, F11 fullscreen)
    .venv\\Scripts\\python run.py --page 15          # open a given page (1-15)
    .venv\\Scripts\\python run.py --theme dark
    .venv\\Scripts\\python run.py --export-screens   # headless PNG export of every page, both themes -> screens/
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser(description="MA-SPO 재현 연구 대시보드")
    ap.add_argument("--export-screens", action="store_true", help="모든 페이지를 PNG로 저장 (화면 없이)")
    ap.add_argument("--out", default=os.path.join(HERE, "screens"), help="PNG 저장 폴더")
    ap.add_argument("--only", nargs="*", help="내보낼 페이지 key 또는 번호")
    ap.add_argument("--themes", nargs="*", default=["light", "dark"])
    ap.add_argument("--page", type=int, default=1)
    ap.add_argument("--theme", choices=["light", "dark"], default="light")
    args = ap.parse_args()

    if args.export_screens:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        os.environ["SDL_AUDIODRIVER"] = "dummy"
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

    import pygame
    pygame.font.init()
    if args.export_screens:
        pygame.display.init()
        pygame.display.set_mode((1, 1))

    from data_loader import load
    from maspo_dash.app import App

    data = load()
    app = App(data, headless=args.export_screens, theme=args.theme, start_page=args.page - 1)
    if args.export_screens:
        saved = app.export(args.out, themes=tuple(args.themes), only=args.only)
        data.write_missing(os.path.join(args.out, "MISSING.md"))
        print(f"saved {len(saved)} PNGs to {args.out}")
        for s in saved:
            print("  ", s)
        return
    app.run()


if __name__ == "__main__":
    main()
