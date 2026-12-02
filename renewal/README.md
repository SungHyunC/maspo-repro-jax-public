# Reproduction results and recorded simulations

[한국어](README.ko.md)

The dashboard shows how the reported win rates vary across training seeds. In the JSBSim evaluation, the paper’s 3v3 and 5v5 MA-SPO rates fall within the observed seed ranges. Its 10v10 rate and team-size trend did not reproduce. Each dot below is one trained commander.

![JSBSim win rates by seed and team size](images/seed-results.webp)

| Directory | Contents |
|---|---|
| [dashboard](dashboard/) | A 15-page pygame viewer with per-seed results, simulator comparisons and a 3D replay page. The loader reads the bundled summaries and parity evidence. |
| [replays](replays/) | Ten recorded JSBSim episodes, a file index, preview plots and an offline exporter. The recordings illustrate individual cases. Use the evaluation tables for population statistics. |
| [blender](blender/) | F-16 and A-4 display models, plus scripts for rebuilding the models and rendering recorded trajectories. |
| [data](data/DATA_DICTIONARY.md) | Tidy CSV and JSON tables with units, denominators and provenance. The raw-data extraction scripts are in [data/src](data/src/). |
| [figures_src](figures_src/) | Python plotting code for English and Korean figures. Generated PNGs and PDFs go to `renewal/figures/`. |

## Open the dashboard

Run these commands from the repository root with Python 3.12. Page 15 opens the replay viewer. Use Space to pause and the timeline to seek.

```sh
python -m pip install -r renewal/dashboard/requirements.txt
python renewal/dashboard/run.py --page 15
```

![Recorded flight paths in the dashboard](images/replay.webp)

## Rebuild the figures

Install Times New Roman for the original English typography. The Korean font weights and their OFL are bundled. The font preparation step creates local TrueType copies for the Pretendard slide variants.

```sh
python -m pip install numpy pandas scipy matplotlib pillow fonttools
python renewal/figures_src/otf2ttf.py
python renewal/figures_src/make_all.py --only seeds --lang en,ko --width double
```

Run `python renewal/figures_src/make_all.py` for all registered figures, languages and widths. To rebuild the data dictionary and experiment index from the bundled tables, run `python renewal/data/src/build_docs.py`. Extracting the tables from scratch also requires the original experiment archive. Set `MASPO_ARCHIVE` to its root and run `python renewal/data/src/build_data.py`. Set `MASPO_DATA_OUT` to a separate directory to compare a fresh extraction with the published tables.
