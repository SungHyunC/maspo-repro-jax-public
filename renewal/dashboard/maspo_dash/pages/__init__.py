"""Page registry (order = sidebar order = number keys 1–9, 0, Shift+1–5)."""
import sys
import traceback
from importlib import import_module

_ORDER = [
    ("p01_overview", "Overview"),
    ("p02_table1", "Table1"),
    ("p03_simequiv", "SimEquiv"),
    ("p04_speed", "Speed"),
    ("p05_drivers", "Drivers"),
    ("p06_gaming", "Gaming"),
    ("p07_crossplay", "CrossPlay"),
    ("p08_options", "Options"),
    ("p09_duel", "Duel"),
    ("p10_devices", "Devices"),
    ("p11_planner", "Planner"),
    ("p12_training", "Training"),
    ("p13_curves", "Curves"),
    ("p14_audit", "Audit"),
    ("p15_replay", "Replay"),
]

PAGES = []
BROKEN = []
for mod, cls in _ORDER:
    try:
        PAGES.append(getattr(import_module(f"{__name__}.{mod}"), cls))
    except ModuleNotFoundError as exc:  # page not written yet
        if mod not in str(exc):
            raise
    except Exception:  # noqa: BLE001 — keep the app usable while a page is being edited
        BROKEN.append(mod)
        print(f"[dashboard] page {mod} failed to load:", file=sys.stderr)
        traceback.print_exc()
