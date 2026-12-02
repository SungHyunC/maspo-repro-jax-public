"""Render a 2x2 preview sheet (side / top / front / 3-quarter) of a procedural model.

blender -b -P preview_model.py -- --model f16|a4 [--out DIR] [--team blue|red] [--samples 32]
"""
import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

import aircraft  # noqa: E402
import scene_utils as su  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="f16")
ap.add_argument("--team", default="blue")
ap.add_argument("--out", default=os.path.join(su.RENDERS_DIR, "_preview"))
ap.add_argument("--samples", type=int, default=32)
ap.add_argument("--blend", default=None, help="load model from this .blend instead of building it")
a = ap.parse_args(su.script_args())

su.reset_scene()
su.setup_render("EEVEE", res=(960, 540), samples=a.samples)
su.studio_world()
su.studio_lights(scale=1.0)
ob = aircraft.BUILDERS[a.model](name=a.model.upper(), team=a.team)
me = ob.data
print(f"[preview] {a.model}: {len(me.vertices)} verts, {len(me.polygons)} faces, dims {tuple(round(d, 2) for d in ob.dimensions)}")

os.makedirs(a.out, exist_ok=True)
views = {
    "side": dict(loc=(60, 0, 1.2), lens=None, ortho=17.0),
    "top": dict(loc=(0, 0, 60), lens=None, ortho=17.0),
    "front": dict(loc=(0, 60, 0.4), lens=None, ortho=11.0),
    "q34": dict(loc=(13, 15, 7), lens=40, ortho=None),
}
paths = []
for k, v in views.items():
    for o in [o for o in bpy.data.objects if o.type == "CAMERA"]:
        bpy.data.objects.remove(o)
    tgt = (0, 0, 0.3) if k != "top" else (0, 0.001, 0)
    cam = su.add_camera(k, loc=v["loc"], target=tgt, lens=v["lens"] or 50, ortho=v["ortho"], clip=(0.1, 500))
    if k == "top":
        cam.rotation_mode = "XYZ"
        cam.rotation_euler = (0, 0, 1.5707963)
    p = os.path.join(a.out, f"{a.model}_{k}.png")
    su.render_still(p)
    paths.append(p)

sheet = os.path.join(a.out, f"{a.model}_sheet.png")
cmd = [su.ffmpeg(), "-y", "-loglevel", "error"]
for p in paths:
    cmd += ["-i", p]
cmd += ["-filter_complex", "[0][1]hstack[t];[2][3]hstack[b];[t][b]vstack", sheet]
subprocess.run(cmd, check=True)
print("[preview] sheet", sheet)
