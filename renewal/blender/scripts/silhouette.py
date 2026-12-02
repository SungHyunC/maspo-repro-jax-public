"""Render orthographic black silhouettes (side/top/front) of a model at 100 px/m for comparison with 3-view
reference drawings. Writes <out>/<model>_sil_{side,top,front}.png and a JSON with the pixel mapping.

blender -b -P silhouette.py -- --model f16 --out DIR
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402

import aircraft  # noqa: E402
import scene_utils as su  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="f16")
ap.add_argument("--out", default=os.path.join(su.RENDERS_DIR, "_preview"))
a = ap.parse_args(su.script_args())

su.reset_scene()
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sh = sc.display.shading
sh.light = "FLAT"
sh.color_type = "SINGLE"
sh.single_color = (0, 0, 0)
sh.background_type = "VIEWPORT"
sc.display_settings.display_device = "sRGB"
sc.view_settings.view_transform = "Standard"
sc.render.film_transparent = False
sc.world = bpy.data.worlds.new("w")
sc.world.color = (1, 1, 1)
sh.background_type = "WORLD"
ob = aircraft.BUILDERS[a.model](name=a.model.upper())
S0 = 8.0 if a.model == "f16" else 6.2
PPM = 100
W, H = 1800, 800
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.resolution_percentage = 100
os.makedirs(a.out, exist_ok=True)
info = {"ppm": PPM, "W": W, "H": H, "S0": S0}
# camera centres in model coords
views = {
    "side": dict(loc=(100, S0 - 7.5, 1.0), rot=(1.5707963, 0, 1.5707963)),   # looking -X, image right = +Y
    "top": dict(loc=(0, S0 - 7.5, 100), rot=(0, 0, 1.5707963)),              # looking -Z, image right = +Y
    "front": dict(loc=(0, 100, 1.0), rot=(1.5707963, 0, 3.14159265)),        # looking -Y, image right = -X
}
for k, v in views.items():
    cam = bpy.data.cameras.new(k)
    cam.type = "ORTHO"
    cam.ortho_scale = W / PPM
    cam.clip_end = 1000
    co = bpy.data.objects.new(k, cam)
    sc.collection.objects.link(co)
    co.location = v["loc"]
    co.rotation_euler = v["rot"]
    sc.camera = co
    p = os.path.join(a.out, f"{a.model}_sil_{k}.png")
    sc.render.filepath = p
    bpy.ops.render.render(write_still=True)
    info[k] = {"center": list(v["loc"])}
json.dump(info, open(os.path.join(a.out, f"{a.model}_sil.json"), "w"), indent=1)
print("[sil] done")
