"""Hero stills: blue F-16/A-4 formation vs red team, F-16 close-up, top-down tactical snapshot of a real battle.

blender -b -P render_stills.py -- [--only hero,closeup,topdown,a4] [--engine cycles|eevee] [--samples N]
                                 [--res 1920x1080] [--replay R/replays/data/a_maspo_best.json --t 99.0]
Outputs renders/stills/{hero_formation,closeup_f16,closeup_a4,topdown_tactical}.png (1920x1080).
Cycles uses the GPU (OptiX, falls back to CUDA, then CPU); EEVEE is the fast fallback.
The hero/close-up scenes are staged compositions (not data); topdown is a real battle state.
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Quaternion, Vector  # noqa: E402

import environment as env  # noqa: E402
import models_io  # noqa: E402
import replay_io  # noqa: E402
import scene_utils as su  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--only", default="hero,closeup,a4,topdown")
ap.add_argument("--engine", default="cycles")
ap.add_argument("--samples", type=int, default=None)
ap.add_argument("--res", default="1920x1080")
ap.add_argument("--replay", default=os.path.join(su.R_DIR, "replays", "data", "a_maspo_best.json"))
ap.add_argument("--t", type=float, default=97.5, help="battle time of the top-down snapshot")
ap.add_argument("--suffix", default="", help="appended to output file names, e.g. _4k")
a = ap.parse_args(su.script_args())
W, H = (int(v) for v in a.res.split("x"))
OUT = os.path.join(su.RENDERS_DIR, "stills")
os.makedirs(OUT, exist_ok=True)


def quat(heading, pitch, roll):
    q = replay_io._quat_from_euler_zxy(np.radians(heading), np.radians(pitch), np.radians(roll))
    return Quaternion(tuple(q))


def place(master, name, team, pos, heading, pitch=0.0, roll=0.0):
    ob = models_io.instance(master, name, team)
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = quat(heading, pitch, roll)
    ob.location = pos
    return ob


def contrail(name, pts, team, width=0.25, length_s=8.0):
    """Static trail through world points pts (oldest first) using the replay trail material."""
    import render_replay as rr
    me = bpy.data.meshes.new(name)
    n = len(pts)
    me.from_pydata([tuple(p) for p in pts], [(i, i + 1) for i in range(n - 1)], [])
    att = me.attributes.new("t", "FLOAT", "POINT")
    ts = np.linspace(0.0, length_s, n).astype(np.float32)
    att.data.foreach_set("value", ts)
    mat = bpy.data.materials.get(f"trail_{team}") or rr.trail_material(team, strength=1.8, alpha_max=0.85)
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ng = bpy.data.node_groups.get("TrailTube") or rr.trail_node_group()
    mod = ob.modifiers.new("TrailTube", "NODES")
    mod.node_group = ng
    rr.set_gn_input(mod, ng, "Camera", bpy.context.scene.camera)
    rr.set_gn_input(mod, ng, "RadiusMin", width)
    rr.set_gn_input(mod, ng, "RadiusK", 0.0)
    rr.set_gn_input(mod, ng, "Material", mat)
    ob["now"], ob["lag"], ob["trail_len"], ob["near0"], ob["near1"] = length_s, 0.15, length_s, 0.0, 0.0
    ob.visible_shadow = False
    return ob


def path_behind(pos, heading, pitch, turn_deg_per_s, speed=240.0, seconds=8.0, step=0.1, climb=0.0):
    """Points of the recent path of an aircraft now at pos (constant turn rate, oldest first)."""
    pts = []
    p = np.array(pos, dtype=float)
    hd = heading
    for k in range(int(seconds / step)):
        h = math.radians(hd)
        v = np.array([math.sin(h), math.cos(h), math.sin(math.radians(pitch))]) * speed
        p = p - v * step
        p[2] -= climb * step
        hd -= turn_deg_per_s * step
        pts.append(p.copy())
    return pts[::-1] + [np.array(pos, dtype=float)]


def setup(engine, samples, look="day", sun=(24.0, 240.0), sheets=(), grid=False):
    su.reset_scene()
    sc = bpy.context.scene
    if engine == "cycles":
        su.setup_render("CYCLES", res=(W, H), samples=samples or 384, view="Standard", look="None")
        sc.cycles.light_sampling_threshold = 0.01
    else:
        su.setup_render("EEVEE", res=(W, H), samples=samples or 96, view="Standard", look="None")
        sc.eevee.shadow_pool_size = "1024"
    env.build(sun_elev=sun[0], sun_az=sun[1], sheets=sheets, look=look, grid=grid)
    return sc


def cam_at(loc, target, lens, f_stop=None, focus=None):
    cam = su.add_camera("Cam", loc=loc, target=target, lens=lens, clip=(0.5, 9.0e5))
    if f_stop:
        cam.data.dof.use_dof = True
        cam.data.dof.aperture_fstop = f_stop
        cam.data.dof.focus_distance = (Vector(focus or target) - Vector(loc)).length
    return cam


def azimuth(v):
    return math.degrees(math.atan2(v.x, v.y)) % 360.0


def heading_of(v):
    return math.degrees(math.atan2(v.x, v.y)) % 360.0


# ----------------------------------------------------------------------------------------------------------
def report_frame(names):
    """Print where each object lands on screen (0..1) - a framing check for the staged compositions."""
    from bpy_extras.object_utils import world_to_camera_view
    sc = bpy.context.scene
    for n in names:
        ob = bpy.data.objects.get(n)
        if ob is not None:
            v = world_to_camera_view(sc, sc.camera, ob.matrix_world.translation)
            print(f"[stills] {n}: screen x={v.x:.2f} y={1 - v.y:.2f} depth={v.z:.0f} m")


def still_hero(engine):
    """Blue vic formation (F-16 lead, A-4 and F-16 wingmen) seen from behind-right, red pair inbound."""
    hd, pt, rl = 40.0, 2.0, 10.0
    Z = Vector((0, 0, 1))
    lead = Vector((0.0, 0.0, 7200.0))
    q = quat(hd, pt, rl)
    fwd = q @ Vector((0, 1, 0))
    flat_f = Vector((fwd.x, fwd.y, 0)).normalized()
    flat_r = Vector((flat_f.y, -flat_f.x, 0))
    wing = lead - flat_f * 22.0 - flat_r * 26.0 + Z * 2.0
    b3 = lead - flat_f * 30.0 + flat_r * 28.0 - Z * 3.0
    cen = (lead + wing + b3) / 3.0
    look_az, look_el = math.radians(hd - 30.0), math.radians(-5.0)
    v = Vector((math.sin(look_az) * math.cos(look_el), math.cos(look_az) * math.cos(look_el), math.sin(look_el)))
    cam_loc = cen - v * 84.0
    target = cen + Z * 3.0
    sun_az = (math.degrees(look_az) + 140.0) % 360.0
    setup(engine, a.samples, look="day", sun=(35.0, sun_az))
    f16 = models_io.load_master("f16")
    a4 = models_io.load_master("a4")
    cam_at(cam_loc, target, lens=45, f_stop=8.0, focus=lead)
    place(f16, "B1", "blue", lead, hd, pt, rl)
    place(a4, "B2", "blue", wing, hd - 1.0, pt, rl + 2.0)
    place(f16, "B3", "blue", b3, hd + 1.5, pt, rl - 3.0)
    side = v.cross(Z).normalized()
    r1 = cen + v * 950.0 - side * 260.0 + Z * 115.0
    r2 = r1 - side * 90.0 - v * 70.0 - Z * 35.0
    rh = heading_of(-v) - 35.0
    place(f16, "R1", "red", r1, rh, 3.0, -58.0)
    place(a4, "R2", "red", r2, rh - 6.0, 2.0, -52.0)
    for name, pos, h in (("R1", r1, rh), ("R2", r2, rh - 6.0)):
        contrail(f"trail_{name}", path_behind(pos, h, 3.0, -16.0, seconds=8.0), "red", width=1.1, length_s=8.0)
    bpy.context.view_layer.update()
    report_frame(["B1", "B2", "B3", "R1", "R2"])
    su.render_still(os.path.join(OUT, f"hero_formation{a.suffix}.png"))


def still_closeup(engine, key="f16", team="blue", fname="closeup_f16.png", view="low"):
    fname = fname.replace(".png", f"{a.suffix}.png")
    pos = Vector((0.0, 0.0, 6800.0))
    hd, pt, rl = 20.0, 5.0, -16.0
    if view == "profile":
        pt, rl = 3.0, 8.0
    q = quat(hd, pt, rl)
    fwd, right = q @ Vector((0, 1, 0)), q @ Vector((1, 0, 0))
    Z = Vector((0, 0, 1))
    L = 15.0 if key == "f16" else 12.5
    if view == "profile":   # left side, slightly ahead and above: hump, intake, tall fin, probe in profile
        cam_loc = pos + fwd * (0.40 * L) - right * (1.35 * L) + Z * (0.25 * L)
        target = pos + fwd * 1.2 + Z * 0.3
    else:                   # low front-left: dramatic, against the sky
        cam_loc = pos + fwd * (0.85 * L) - right * (0.55 * L) - Z * 1.6
        target = pos + fwd * 1.0 + Z * 0.4
    sun_az = (azimuth(cam_loc - pos) - 55.0) % 360.0
    setup(engine, a.samples, look="day", sun=(34.0, sun_az))
    m = models_io.load_master(key)
    place(m, key.upper(), team, pos, hd, pt, rl)
    cam_at(cam_loc, target, lens=(38 if view == "low" else 45), f_stop=4.0, focus=pos + fwd * 1.5)
    other = "red" if team == "blue" else "blue"
    f16 = models_io.load_master("f16")
    v = (target - cam_loc).normalized()
    side = v.cross(Z).normalized()
    bandit = cam_loc + v * 1100.0 + side * 260.0 + Z * 90.0
    bh = heading_of(-v) - 30.0
    place(f16, "Other", other, bandit, bh, 2.0, -55.0)
    contrail("trail_other", path_behind(bandit, bh, 2.0, -12.0, seconds=12.0), other, width=1.0, length_s=12.0)
    t = contrail(f"trail_{key}", path_behind(pos, hd, pt, -4.0, seconds=5.0), team, width=0.08, length_s=5.0)
    t["near0"], t["near1"] = 25.0, 90.0
    su.render_still(os.path.join(OUT, fname))


def still_topdown():
    """Real battle state at time --t from above (EEVEE, tactical look), last 40 s of trails."""
    import render_replay as rr
    su.reset_scene()
    sc = bpy.context.scene
    su.setup_render("EEVEE", res=(W, H), samples=64, view="Standard", look="None")
    env.build(sun_elev=40.0, sun_az=210.0, sheets=(), look="cool")
    b = replay_io.Battle(a.replay)
    t = a.t
    alive = b.alive_tracks(t)
    P = np.array([tr.position(t) for tr in alive])
    lo, hi = P[:, :2].min(0), P[:, :2].max(0)
    c = (lo + hi) / 2
    ext = max((hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2 * 16 / 9)
    ortho = max(9000.0, 2.9 * ext + 3000.0)
    cam = su.add_camera("Cam", loc=(c[0], c[1], 40000.0), target=(c[0], c[1] + 1e-3, 0.0), ortho=ortho,
                        clip=(1000.0, 1.0e5))
    cam.rotation_mode = "XYZ"
    cam.rotation_euler = (0, 0, 0)
    masters = {k: models_io.load_master(k) for k in ("f16", "a4")}
    ng = rr.trail_node_group()
    tm = {"blue": rr.trail_material("blue"), "red": rr.trail_material("red")}
    rmats = {tmn: rr.glow_material(f"contact_{tmn}", rr.TEAM_HEX[tmn], 2.0) for tmn in ("blue", "red")}
    cmats = {"blue": rr.cone_material("blue"), "red": rr.cone_material("red")}
    s = ortho * 50.0 / (1920 * rr.AC_LEN)   # sizes defined on a 1920-px reference (same look at 4K)
    for tr in b.tracks:
        trail = rr.make_trail(tr, t - 45.0, t, cam, ng, tm[tr.team], ortho * 2.0 / 1920, 0.0)
        if trail is not None:
            trail["now"], trail["lag"], trail["trail_len"] = t, 0.45 * rr.AC_LEN * s / 250.0, 45.0
        if not tr.is_alive(t):
            continue
        key = "a4" if tr.airframe.startswith("a4") else "f16"
        ob = models_io.instance(masters[key], tr.id, tr.team)
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = Quaternion(tuple(tr.quaternion(t)))
        ob.location = tuple(tr.position(t))
        ob.scale = (s, s, s)
        ob.visible_shadow = False
        rg = rr.make_ring(f"contact_{tr.id}", rmats[tr.team], inner=0.80, seg=64)
        rg.location = tuple(tr.position(t) + np.array([0, 0, 30.0]))
        rg.scale = (s * rr.AC_LEN * 0.62, s * rr.AC_LEN * 0.62, 1)
        rg.color = (1, 1, 1, 0.85)
        if tr.value(tr.fire, t):
            cone = rr.make_cone(f"cone_{tr.id}", cmats[tr.team])
            cone["cone_alpha"] = 0.5
            cone.rotation_mode = "QUATERNION"
            q = tr.quaternion(t)
            cone.rotation_quaternion = Quaternion(tuple(q))
            cone.location = tuple(tr.position(t) + replay_io.rotate(q, np.array([0, 1.0, 0])) * 0.5 * rr.AC_LEN * s)
            cone.color = (1, 1, 1, 1)
    su.render_still(os.path.join(OUT, f"topdown_tactical{a.suffix}.png"))


def still_threeview():
    """Print-friendly model sheet: orthographic side / top / front of the F-16 (blue) and A-4 (red) on white."""
    import subprocess
    su.reset_scene()
    sc = bpy.context.scene
    su.setup_render("EEVEE", res=(1200, 700), samples=64, transparent=True, view="AgX",
                    look="AgX - Medium High Contrast")
    sc.eevee.shadow_pool_size = "512"
    su.studio_world(top=(0.62, 0.66, 0.72), bottom=(0.30, 0.31, 0.33), strength=0.9)
    su.add_area_light("Key", (9, 12, 14), (0, 0, 0), 4200, size=8, color=(1.0, 0.96, 0.9))
    su.add_area_light("Fill", (-12, -8, 6), (0, 0, 0), 2200, size=12, color=(0.88, 0.92, 1.0))
    su.add_area_light("Under", (0, 0, -10), (0, 0, 0), 700, size=14)
    parts = []
    for key, team in (("f16", "blue"), ("a4", "red")):
        m = models_io.load_master(key)
        ob = models_io.instance(m, key.upper(), team)
        views = {"side": ((60, 0, 0.9), (math.pi / 2, 0, math.pi / 2), 16.5),
                 "top": ((0, 0, 60), (0, 0, math.pi / 2), 18.2),
                 "front": ((0, 60, 0.9), (math.pi / 2, 0, math.pi), 11.5)}
        for vname, (loc, rot, scale) in views.items():
            for o in [o for o in bpy.data.objects if o.type == "CAMERA"]:
                bpy.data.objects.remove(o)
            cam = su.add_camera("Cam", loc=loc, ortho=scale, clip=(0.1, 500))
            cam.rotation_mode = "XYZ"
            cam.rotation_euler = rot
            path = os.path.join(OUT, f"_tv_{key}_{vname}.png")
            su.render_still(path)
            parts.append(path)
        ob.hide_render = True
    out = os.path.join(OUT, f"models_threeview{a.suffix}.png")
    cmd = [su.ffmpeg(), "-y", "-loglevel", "error"]
    for pth in parts:
        cmd += ["-i", pth]
    cmd += ["-f", "lavfi", "-i", "color=c=white:s=3600x1400",
            "-filter_complex", "[0][1][2]hstack=3[r1];[3][4][5]hstack=3[r2];[r1][r2]vstack[m];[6][m]overlay=0:0",
            "-frames:v", "1", out]
    subprocess.run(cmd, check=True)
    for pth in parts:
        os.remove(pth)
    print("[stills] wrote", out)


jobs = a.only.split(",")
if "hero" in jobs:
    still_hero(a.engine)
if "closeup" in jobs:
    still_closeup(a.engine)
if "a4" in jobs:
    still_closeup(a.engine, key="a4", team="red", fname="closeup_a4_red.png", view="profile")
if "topdown" in jobs:
    still_topdown()
if "threeview" in jobs:
    still_threeview()
print("[stills] done")
