# Aircraft display models and replay rendering

The [models](models/) directory contains F-16 and A-4 GLBs with blue and red accents. Open a GLB directly in a glTF viewer or import it into Blender. The [scripts](scripts/) build the models from geometry and animate aircraft along the [recorded tracks](../replays/). Positions are in metres. Blender uses +Y for the nose and +Z for up.

Run these examples from the repository root with Blender 5.2 on PATH. The first command creates local editable models and GLBs in a separate directory. The second renders one frame from a recorded flight. For MP4 output, install FFmpeg on PATH and omit `--frames`.

```sh
blender -b --factory-startup -P renewal/blender/scripts/build_models.py -- --out model-build
blender -b --factory-startup -P renewal/blender/scripts/render_replay.py -- --replay renewal/replays/data/a_maspo_best.json --start 0 --end 2 --res 640x360 --frames 1 --out renders/replay-preview.mp4
```

Use `render_turntable.py` for model turntables or `render_stills.py` for display stills. Use `render_replay.py -- --help` through Blender for camera and playback controls. The renderer builds mesh geometry at runtime when no local .blend model is present.
