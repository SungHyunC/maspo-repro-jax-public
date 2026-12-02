# MA-SPO results dashboard

Run from the repository root with Python 3.12. The viewer reads the summary files in `dashboard/data/` and the adjacent `replays/data/` directory. It opens offline.

```sh
python -m pip install -r renewal/dashboard/requirements.txt
python renewal/dashboard/run.py
python renewal/dashboard/run.py --theme dark --page 15
python renewal/dashboard/run.py --export-screens --out dashboard-screens
```

Pages 1–5 cover the reproduction, training seeds, simulator equivalence, speed and sources of variation. Pages 6–9 cover rule sensitivity, cross-play, skill selection and pairwise comparisons. Pages 10–14 cover test-time interventions, training changes, learning curves and the implementation audit. Page 15 replays the ten recorded simulations.

Use the sidebar or the left and right arrows to change pages. Press **T** for the theme, **V** for the current data table and **H** for help. On page 15, drag to orbit, right-drag to pan, scroll to zoom, and press **Space** to play or pause. Select an event to jump to its time. The playback export omits per-frame control and weapon channels. If all recordings are unavailable, the viewer displays a labelled circular animation.

Screenshot export saves both themes and the supported page variants. It also writes a missing-data report to the output directory. The evidence subfolder holds the measurements used on the equivalence page. The audit rows come from the original Korean and English audit tables. Historical source captions identify their provenance. Only the four Pretendard weights used by the interface are bundled. [Font license](fonts/OFL.txt)
