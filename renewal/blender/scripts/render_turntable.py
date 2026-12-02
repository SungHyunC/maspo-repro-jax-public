"""Turntable of each aircraft: transparent PNG sequence + MP4 (dark background) + WebM (VP9 with alpha).

blender -b -P render_turntable.py -- [--models f16,a4] [--frames 180] [--samples 64] [--team blue] [--res 1920x1080]
Outputs renders/turntables/<model>/f_####.png (RGBA), renders/turntables/<model>_turntable.mp4 and .webm.
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

import aircraft  # noqa: E402
import models_io  # noqa: E402
import scene_utils as su  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="f16,a4")
ap.add_argument("--frames", type=int, default=180)
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--samples", type=int, default=64)
ap.add_argument("--team", default="blue")
ap.add_argument("--res", default="1920x1080")
ap.add_argument("--bg", default="#0F1A2A", help="MP4 background colour")
ap.add_argument("--elev", type=float, default=16.0)
a = ap.parse_args(su.script_args())
W, H = (int(v) for v in a.res.split("x"))
OUT = os.path.join(su.RENDERS_DIR, "turntables")

for key in a.models.split(","):
    su.reset_scene()
    sc = bpy.context.scene
    su.setup_render("EEVEE", res=(W, H), samples=a.samples, transparent=True, view="AgX",
                    look="AgX - Medium High Contrast")
    sc.render.fps = a.fps
    sc.frame_start, sc.frame_end = 1, a.frames
    sc.eevee.shadow_pool_size = "512"
    su.studio_world(top=(0.55, 0.62, 0.72), bottom=(0.10, 0.11, 0.13), strength=0.9)
    master = models_io.load_master(key)
    ob = models_io.instance(master, key.upper(), a.team)
    # pivot: rotate an empty, aircraft parented, slight nose-down tilt toward the camera for a dynamic read
    piv = bpy.data.objects.new("Pivot", None)
    sc.collection.objects.link(piv)
    ob.parent = piv
    ob.location = (0, 0, 0)
    piv.rotation_mode = "XYZ"
    for f, ang in ((1, 0.0), (a.frames + 1, 2 * math.pi)):
        piv.rotation_euler = (0, 0, ang)
        piv.keyframe_insert("rotation_euler", index=2, frame=f)
    for fc in piv.animation_data.action.fcurve_ensure_for_datablock(piv, "rotation_euler", index=2).keyframe_points:
        fc.interpolation = "LINEAR"
    # lights (key warm from front-left-top, cool rim from behind, soft fill)
    su.add_area_light("Key", (9, 12, 11), (0, 0, 0), 4200, size=7, color=(1.0, 0.95, 0.88))
    su.add_area_light("Rim", (-6, -14, 7), (0, 0, 0), 5200, size=5, color=(0.80, 0.88, 1.0))
    su.add_area_light("Fill", (-13, 6, 2), (0, 0, 0), 1300, size=10, color=(0.85, 0.9, 1.0))
    su.add_area_light("Under", (0, 0, -9), (0, 0, 0), 450, size=12)
    L = max(ob.dimensions.x, ob.dimensions.y)
    dist = L * 1.55
    el = math.radians(a.elev)
    cam = su.add_camera("Cam", loc=(0.0, -dist * math.cos(el), dist * math.sin(el) + 0.4), target=(0, 0, 0.35),
                        lens=50, clip=(0.1, 500))
    # place the camera at a 3/4 azimuth so frame 1 shows the aircraft from front-right
    cam.location = Vector((dist * math.cos(el) * math.sin(math.radians(35)),
                           dist * math.cos(el) * math.cos(math.radians(35)), dist * math.sin(el) + 0.4))
    su.look_at(cam, (0, 0, 0.3))
    cam.data.dof.use_dof = False
    fdir = os.path.join(OUT, key)
    os.makedirs(fdir, exist_ok=True)
    for fn in os.listdir(fdir):
        if fn.endswith(".png"):
            os.remove(os.path.join(fdir, fn))
    sc.render.filepath = os.path.join(fdir, "f_")
    bpy.ops.render.render(animation=True)
    pat = os.path.join(fdir, "f_%04d.png")
    su.encode_mp4(pat, os.path.join(OUT, f"{key}_turntable.mp4"), fps=a.fps, crf=17, bg=a.bg)
    su.encode_webm_alpha(pat, os.path.join(OUT, f"{key}_turntable.webm"), fps=a.fps)
    print(f"[turntable] {key} done")
