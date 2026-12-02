# Recorded JSBSim simulations

Open page 15 of the [dashboard](../dashboard/) to play a recording. [The index](data/index.json) lists all ten episodes, their outcomes and their preview files. File and preview paths in the index are relative to this directory.

Each JSON contains the scenario, time step, aircraft, tracks, outcome events and end-of-episode counts. Positions use local east, north and altitude in metres. Angles are in degrees. Fields and axes are described in each file. The recordings retain flight motion and outcome markers for playback. Per-frame policy decisions and weapon telemetry are omitted.

## Export a recording

The offline exporter takes an existing `maspo-replay/1` JSON and writes a new playback JSON. Choose a new output filename. From the repository root:

```sh
python renewal/replays/export_replay.py renewal/replays/data/a_maspo_best.json example-playback.json
```

## Fidelity

The original episodes were re-simulated in HHMARL/JSBSim on Windows. The evaluation summaries were collected on Linux. Outcomes and loss counts can agree even when individual paths or episode lengths diverge. The `validation` field records which comparisons were available for each episode.

Re-running the original simulations requires the authors’ HHMARL code, the original execution environment and the trained checkpoints. This folder contains the recorded playback data and offline exporter. HHMARL and the trained checkpoints are not included.
