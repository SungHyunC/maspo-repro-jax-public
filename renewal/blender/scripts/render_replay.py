"""Animate a real battle (maspo-replay/1, see R/replays/README.md) and render it with EEVEE to MP4.

blender -b -P render_replay.py -- --replay R/replays/data/<scenario>.json --start 40 --end 70 \
        --camera follow|orbit|tactical [--focus B1] [--speed 2] [--out renders/replays/name.mp4] [--preview]

Scene scale: 1 BU = 1 m, world = replay frame (x east, y north, z altitude MSL). Aircraft are drawn at true size
when close and scaled up so that each keeps at least --min-px pixels on screen (tactical/orbit shots), see README.
Outputs: <out>.mp4 (H.264, yuv420p), <out>.labels.json (per-frame screen positions for the video compositor),
PNG frames in <out>_frames/.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from bpy_extras.object_utils import world_to_camera_view  # noqa: E402
from mathutils import Matrix, Quaternion, Vector  # noqa: E402

import aircraft  # noqa: E402
import environment as env  # noqa: E402
import models_io  # noqa: E402
import replay_io  # noqa: E402
import scene_utils as su  # noqa: E402

TEAM_HEX = {"blue": "#2F6FDE", "red": "#D64545"}
SHIELD_HEX = "#0EA5E9"
LIMIT_HEX = "#F59E0B"
AC_LEN = 14.0          # nominal aircraft length for on-screen size rules (m)
WEZ_RANGE, WEZ_HALF = 3500.0, 8.0


# ----------------------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------------------
def anim(id_data, path, index, frames, values):
    """Write one F-curve in bulk (keys at the given frames)."""
    if id_data.animation_data is None:
        id_data.animation_data_create()
    ad = id_data.animation_data
    if ad.action is None:
        ad.action = bpy.data.actions.new(f"{id_data.name}_act")
    fc = ad.action.fcurve_ensure_for_datablock(id_data, path, index=index)
    n = len(frames)
    fc.keyframe_points.clear()
    fc.keyframe_points.add(n)
    co = np.empty(2 * n)
    co[0::2] = frames
    co[1::2] = values
    fc.keyframe_points.foreach_set("co", co)
    fc.keyframe_points.foreach_set("interpolation", [1] * n)  # LINEAR
    fc.update()
    return fc


def anim_vec(id_data, path, frames, arr):
    arr = np.asarray(arr)
    for k in range(arr.shape[1]):
        anim(id_data, path, k, frames, arr[:, k])


def hexlin(h):
    return env._hex(h)


def ema(arr, alpha):
    out = np.array(arr, dtype=float)
    for i in range(1, len(out)):
        out[i] = out[i - 1] + alpha * (out[i] - out[i - 1])
    return out


def smoothstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def new_mat(name, method="BLENDED", backface=False):
    m = bpy.data.materials.new(name)
    m.surface_render_method = method
    m.use_backface_culling = backface
    m.node_tree.nodes.clear()
    return m


def node(nt, kind, **inputs):
    n = nt.nodes.new(kind)
    for k, v in inputs.items():
        n.inputs[k].default_value = v
    return n


def mathn(nt, op, a, b=None, clamp=False):
    return env._math(nt, op, a, b, clamp=clamp)


def link(nt, a, b):
    nt.links.new(a, b)


# ----------------------------------------------------------------------------------------------------------
# materials
# ----------------------------------------------------------------------------------------------------------
def trail_material(team, strength=2.2, alpha_max=1.0):
    m = new_mat(f"trail_{team}", backface=True)
    nt = m.node_tree
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    at_t = nt.nodes.new("ShaderNodeAttribute")
    at_t.attribute_type, at_t.attribute_name = "GEOMETRY", "t"
    at_now = nt.nodes.new("ShaderNodeAttribute")
    at_now.attribute_type, at_now.attribute_name = "OBJECT", "now"
    at_lag = nt.nodes.new("ShaderNodeAttribute")
    at_lag.attribute_type, at_lag.attribute_name = "OBJECT", "lag"
    at_len = nt.nodes.new("ShaderNodeAttribute")
    at_len.attribute_type, at_len.attribute_name = "OBJECT", "trail_len"
    age = mathn(nt, "SUBTRACT", at_now.outputs["Fac"], at_t.outputs["Fac"])
    a1 = mathn(nt, "SUBTRACT", age, at_lag.outputs["Fac"])                  # age past the tail
    span = mathn(nt, "MAXIMUM", mathn(nt, "SUBTRACT", at_len.outputs["Fac"], at_lag.outputs["Fac"]), 0.1)
    u = mathn(nt, "DIVIDE", a1, span)                                       # 0 at tail .. 1 at end
    vis = mathn(nt, "MULTIPLY", mathn(nt, "GREATER_THAN", a1, 0.0), mathn(nt, "LESS_THAN", u, 1.0))
    fade = mathn(nt, "POWER", mathn(nt, "SUBTRACT", 1.0, u, clamp=True), 1.1)
    alpha = mathn(nt, "MULTIPLY", mathn(nt, "MULTIPLY", vis, fade), alpha_max)
    em = node(nt, "ShaderNodeEmission", Color=(*hexlin(TEAM_HEX.get(team, team)), 1))
    link(nt, mathn(nt, "MULTIPLY", mathn(nt, "ADD", mathn(nt, "MULTIPLY", fade, 0.7), 0.3), strength),
         em.inputs["Strength"])
    camd = nt.nodes.new("ShaderNodeCameraData")
    at_n0 = nt.nodes.new("ShaderNodeAttribute")
    at_n0.attribute_type, at_n0.attribute_name = "OBJECT", "near0"
    at_n1 = nt.nodes.new("ShaderNodeAttribute")
    at_n1.attribute_type, at_n1.attribute_name = "OBJECT", "near1"
    near = mathn(nt, "DIVIDE", mathn(nt, "SUBTRACT", camd.outputs["View Distance"], at_n0.outputs["Fac"]),
                 mathn(nt, "MAXIMUM", mathn(nt, "SUBTRACT", at_n1.outputs["Fac"], at_n0.outputs["Fac"]), 1e-3))
    alpha = mathn(nt, "MULTIPLY", alpha, mathn(nt, "MINIMUM", near, 1.0, clamp=True))
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    link(nt, alpha, mix.inputs["Fac"])
    link(nt, tr.outputs[0], mix.inputs[1])
    link(nt, em.outputs[0], mix.inputs[2])
    link(nt, mix.outputs[0], out.inputs["Surface"])
    return m


def cone_material(team):
    """Cannon burst cone: bright near the apex, fading along its 3.5 km length; alpha = object colour alpha."""
    m = new_mat(f"cone_{team}")
    nt = m.node_tree
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    link(nt, tc.outputs["Object"], sep.inputs[0])
    along = mathn(nt, "DIVIDE", sep.outputs["Y"], WEZ_RANGE)
    fall = mathn(nt, "POWER", mathn(nt, "SUBTRACT", 1.0, along, clamp=True), 1.3)
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.35
    rim = mathn(nt, "ADD", mathn(nt, "MULTIPLY", lw.outputs["Facing"], 0.75), 0.25)
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    alpha = mathn(nt, "MULTIPLY", mathn(nt, "MULTIPLY", fall, rim), oi.outputs["Alpha"])
    at_ca = nt.nodes.new("ShaderNodeAttribute")
    at_ca.attribute_type, at_ca.attribute_name = "OBJECT", "cone_alpha"
    alpha = mathn(nt, "MULTIPLY", alpha, at_ca.outputs["Fac"])
    c = hexlin(TEAM_HEX.get(team, team))
    c = tuple(0.8 * v + 0.2 for v in c)
    em = node(nt, "ShaderNodeEmission", Color=(*c, 1), Strength=1.4)
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    link(nt, alpha, mix.inputs["Fac"])
    link(nt, tr.outputs[0], mix.inputs[1])
    link(nt, em.outputs[0], mix.inputs[2])
    link(nt, mix.outputs[0], out.inputs["Surface"])
    return m


def glow_material(name, hexcol, strength, rim_power=None, base_alpha=1.0):
    """Unlit emissive surface; alpha = object colour alpha (x optional fresnel rim)."""
    m = new_mat(name, backface=rim_power is not None)
    nt = m.node_tree
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    a = mathn(nt, "MULTIPLY", oi.outputs["Alpha"], base_alpha)
    if rim_power is not None and rim_power > 0:      # bubble: bright rim, clear centre
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        lw.inputs["Blend"].default_value = 0.5
        rim = mathn(nt, "POWER", lw.outputs["Facing"], rim_power)
        a = mathn(nt, "MULTIPLY", a, mathn(nt, "ADD", mathn(nt, "MULTIPLY", rim, 0.9), 0.1))
    elif rim_power is not None:                      # glow: bright centre, soft edge
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        lw.inputs["Blend"].default_value = 0.5
        soft = mathn(nt, "POWER", mathn(nt, "SUBTRACT", 1.0, lw.outputs["Facing"], clamp=True), -rim_power)
        a = mathn(nt, "MULTIPLY", a, soft)
    em = node(nt, "ShaderNodeEmission", Color=(*hexlin(hexcol), 1), Strength=strength)
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    link(nt, a, mix.inputs["Fac"])
    link(nt, tr.outputs[0], mix.inputs[1])
    link(nt, em.outputs[0], mix.inputs[2])
    link(nt, mix.outputs[0], out.inputs["Surface"])
    return m


def smoke_material():
    m = new_mat("smoke")
    nt = m.node_tree
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.6
    soft = mathn(nt, "SUBTRACT", 1.0, mathn(nt, "POWER", lw.outputs["Facing"], 1.5), clamp=True)
    a = mathn(nt, "MULTIPLY", mathn(nt, "MULTIPLY", oi.outputs["Alpha"], soft), 0.75)
    bsdf = node(nt, "ShaderNodeBsdfDiffuse", Color=(0.16, 0.16, 0.17, 1))
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    link(nt, a, mix.inputs["Fac"])
    link(nt, tr.outputs[0], mix.inputs[1])
    link(nt, bsdf.outputs[0], mix.inputs[2])
    link(nt, mix.outputs[0], out.inputs["Surface"])
    return m


# ----------------------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------------------
def trail_node_group():
    ng = bpy.data.node_groups.new("TrailTube", "GeometryNodeTree")
    itf = ng.interface
    itf.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    itf.new_socket("Camera", in_out="INPUT", socket_type="NodeSocketObject")
    itf.new_socket("RadiusMin", in_out="INPUT", socket_type="NodeSocketFloat")
    itf.new_socket("RadiusK", in_out="INPUT", socket_type="NodeSocketFloat")
    itf.new_socket("Material", in_out="INPUT", socket_type="NodeSocketMaterial")
    itf.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gin, gout = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    m2c = N.new("GeometryNodeMeshToCurve")
    L.new(gin.outputs["Geometry"], m2c.inputs["Mesh"])
    oi = N.new("GeometryNodeObjectInfo")
    oi.transform_space = "ORIGINAL"
    L.new(gin.outputs["Camera"], oi.inputs["Object"])
    pos = N.new("GeometryNodeInputPosition")
    dist = N.new("ShaderNodeVectorMath")
    dist.operation = "DISTANCE"
    L.new(pos.outputs[0], dist.inputs[0])
    L.new(oi.outputs["Location"], dist.inputs[1])
    mul = N.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    L.new(dist.outputs["Value"], mul.inputs[0])
    L.new(gin.outputs["RadiusK"], mul.inputs[1])
    mx = N.new("ShaderNodeMath")
    mx.operation = "MAXIMUM"
    L.new(mul.outputs[0], mx.inputs[0])
    L.new(gin.outputs["RadiusMin"], mx.inputs[1])
    circ = N.new("GeometryNodeCurvePrimitiveCircle")
    circ.inputs["Resolution"].default_value = 8
    circ.inputs["Radius"].default_value = 1.0
    c2m = N.new("GeometryNodeCurveToMesh")
    L.new(m2c.outputs["Curve"], c2m.inputs["Curve"])
    L.new(circ.outputs["Curve"], c2m.inputs["Profile Curve"])
    L.new(mx.outputs[0], c2m.inputs["Scale"])
    setm = N.new("GeometryNodeSetMaterial")
    L.new(c2m.outputs["Mesh"], setm.inputs["Geometry"])
    L.new(gin.outputs["Material"], setm.inputs["Material"])
    L.new(setm.outputs["Geometry"], gout.inputs["Geometry"])
    return ng


def gn_input_id(ng, name):
    return next(it.identifier for it in ng.interface.items_tree
                if getattr(it, "in_out", "") == "INPUT" and it.name == name)


def set_gn_input(mod, ng, name, value):
    """Blender 5.x: node-group inputs live in mod.properties.inputs.<identifier>.value (older: mod[identifier])."""
    ident = gn_input_id(ng, name)
    props = getattr(mod, "properties", None)
    if props is not None and hasattr(props, "inputs"):
        getattr(props.inputs, ident).value = value
        return f'modifiers["{mod.name}"].properties.inputs.{ident}.value'
    mod[ident] = value
    return f'modifiers["{mod.name}"]["{ident}"]'


def make_trail(tr, t0, t1, cam, ng, mat, rmin, k, dt=0.05):
    ts = np.arange(max(0.0, t0), min(t1, tr.t_death if tr.t_death is not None else t1) + 1e-6, dt)
    if len(ts) < 2:
        return None
    P = np.array([tr.position(t) for t in ts])
    me = bpy.data.meshes.new(f"trail_{tr.id}")
    me.from_pydata(P.tolist(), [(i, i + 1) for i in range(len(P) - 1)], [])
    att = me.attributes.new("t", "FLOAT", "POINT")
    att.data.foreach_set("value", ts.astype(np.float32))
    me.materials.append(mat)
    ob = bpy.data.objects.new(f"trail_{tr.id}", me)
    bpy.context.scene.collection.objects.link(ob)
    mod = ob.modifiers.new("TrailTube", "NODES")
    mod.node_group = ng
    set_gn_input(mod, ng, "Camera", cam)
    set_gn_input(mod, ng, "RadiusMin", rmin)
    set_gn_input(mod, ng, "RadiusK", k)
    set_gn_input(mod, ng, "Material", mat)
    ob.visible_shadow = False
    ob["now"], ob["lag"], ob["trail_len"], ob["near0"], ob["near1"] = 0.0, 0.0, 10.0, 0.0, 0.0
    return ob


def make_cone(name, mat, segments=40):
    r = WEZ_RANGE * math.tan(math.radians(WEZ_HALF))
    verts = [(0.0, 0.0, 0.0)]
    for k in range(segments):
        a = 2 * math.pi * k / segments
        verts.append((r * math.cos(a), WEZ_RANGE, r * math.sin(a)))
    faces = [(0, 1 + k, 1 + (k + 1) % segments) for k in range(segments)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.visible_shadow = False
    return ob


def make_sphere(name, mat, r=1.0, seg=24, ring=12):
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=ring, radius=r)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.visible_shadow = False
    return ob


def make_ring(name, mat, inner=0.92, seg=96):
    verts, faces = [], []
    for k in range(seg):
        a = 2 * math.pi * k / seg
        verts += [(math.cos(a), math.sin(a), 0.0), (inner * math.cos(a), inner * math.sin(a), 0.0)]
    for k in range(seg):
        k2 = (k + 1) % seg
        faces.append((2 * k, 2 * k2, 2 * k2 + 1, 2 * k + 1))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.visible_shadow = False
    return ob


# ----------------------------------------------------------------------------------------------------------
# cameras
# ----------------------------------------------------------------------------------------------------------
def cam_follow(battle, times, fps, focus_id, D=58.0, S=16.0, H=11.0):
    """Chase camera: rigidly offset from the focus aircraft, yaw-smoothed, horizon level.
    When the focus is lost the camera lingers ~1 s, then glides to the next aircraft (same team first)."""
    tr0 = battle.by_id[focus_id]
    team = tr0.team
    order = [focus_id] + [t.id for t in battle.tracks if t.team == team and t.id != focus_id] + \
            [t.id for t in battle.tracks if t.team != team]
    alpha = 1 - math.exp(-1.0 / (fps * 0.55))
    locs, tgts, foci = [], [], []
    h_s = None
    prev_focus, switch_t, hold_pos = None, None, None
    for t in times:
        cur = next((i for i in order if battle.by_id[i].is_alive(t)), order[0])
        trc = battle.by_id[cur]
        if prev_focus is not None and cur != prev_focus:
            switch_t = t
            hold_pos = battle.by_id[prev_focus].position(min(t, battle.by_id[prev_focus].t_death or t))
        prev_focus = cur
        P = trc.position(t)
        v = trc.velocity(t)
        h = np.array([v[0], v[1]]) / max(1e-3, math.hypot(v[0], v[1]))
        if h_s is None:
            h_s = h
        h_s = h_s + alpha * (h - h_s)
        h_s = h_s / max(1e-6, np.linalg.norm(h_s))
        if switch_t is not None:
            w = smoothstep((t - switch_t - 0.8) / 2.6)
            P = hold_pos * (1 - w) + P * w if w < 1 else P
        h3 = np.array([h_s[0], h_s[1], 0.0])
        r3 = np.array([h_s[1], -h_s[0], 0.0])
        locs.append(P - D * h3 + S * r3 + np.array([0, 0, H]))
        tgts.append(P + 22.0 * h3 + np.array([0, 0, 2.0]))
        foci.append(cur)
    return np.array(locs), np.array(tgts), foci


def cam_orbit(battle, times, fps, el_deg=11.0, deg_per_s=6.0, az0=200.0, vfov=None, focus=None, radius=None,
              zoom=1.0, min_dist=10000.0):
    cs, Rs = [], []
    for t in times:
        if focus:
            tr = battle.by_id[focus]
            c = tr.position(min(t, tr.t_death) if tr.t_death is not None else t)
            P = c[None, :]
        else:
            c, P = battle.centroid(t)
        cs.append(c)
        if radius:
            Rs.append(radius * math.sin(vfov / 2))
        else:
            Rs.append(max(3500.0, float(np.percentile(np.linalg.norm(P - c, axis=1), 75)) * 1.25))
    a1 = 1 - math.exp(-1.0 / (fps * 1.6))
    a2 = 1 - math.exp(-1.0 / (fps * 2.2))
    cs, Rs = ema(cs, a1), ema(Rs, a2)
    locs, tgts = [], []
    for f, (c, R) in enumerate(zip(cs, Rs)):
        D = R / math.sin(vfov / 2) * 1.05 if focus else max(min_dist * zoom, R / math.sin(vfov / 2) * 1.05 * zoom)
        az = math.radians(az0 + deg_per_s * f / fps)
        el = math.radians(el_deg)
        locs.append(c + D * np.array([math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), math.sin(el)]))
        tgts.append(c)
    return np.array(locs), np.array(tgts), Rs


def cam_tactical(battle, times, fps, margin=2.7, min_scale=9000.0, aspect=16 / 9):
    cs, scales = [], []
    for t in times:
        c, P = battle.centroid(t)
        lo, hi = P[:, :2].min(0), P[:, :2].max(0)
        c = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, c[2]])
        cs.append(c)
        ext = max((hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2 * aspect)
        scales.append(min(90000.0, max(min_scale, margin * ext + 2500.0)))
    a1 = 1 - math.exp(-1.0 / (fps * 0.7))
    cs, scales = ema(cs, a1), ema(scales, a1)
    locs = np.array([[c[0], c[1], 40000.0] for c in cs])
    return locs, scales


# ----------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--camera", choices=["follow", "orbit", "tactical"], default="orbit")
    ap.add_argument("--focus", default=None, help="aircraft id for --camera follow (default: first blue)")
    ap.add_argument("--speed", type=float, default=1.0, help="sim seconds per video second")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--res", default="1920x1080")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--trail", type=float, default=None, help="trail length in sim seconds")
    ap.add_argument("--min-px", type=float, default=None, help="minimum on-screen aircraft length (px)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--preview", action="store_true", help="half resolution, few samples, every 2nd frame")
    ap.add_argument("--frames", default=None, help="render only these frames, e.g. 1,60,120 (stills check)")
    ap.add_argument("--sun", default="34,210", help="sun elevation,azimuth (deg)")
    ap.add_argument("--no-sheets", action="store_true")
    ap.add_argument("--look", default="cool", choices=["cool", "day", "physical"])
    ap.add_argument("--chase", default="58,16,11", help="follow camera offset: behind,right,up (m)")
    ap.add_argument("--lens", type=float, default=None)
    ap.add_argument("--radius", type=float, default=None, help="orbit radius (m) around --focus")
    ap.add_argument("--elev", type=float, default=None, help="orbit elevation (deg)")
    ap.add_argument("--az0", type=float, default=200.0, help="orbit start azimuth (deg)")
    ap.add_argument("--orbit-speed", type=float, default=6.0, help="orbit rate (deg per video second)")
    ap.add_argument("--zoom", type=float, default=1.0, help="orbit distance factor (<1 = closer)")
    ap.add_argument("--sheet-grid", action="store_true", help="draw 5 km grid lines on the limit sheets")
    ap.add_argument("--save-blend", action="store_true")
    ap.add_argument("--keep-frames", action="store_true")
    ap.add_argument("--labels-only", action="store_true", help="write <out>.labels.json and stop (no render)")
    a = ap.parse_args(su.script_args())

    t_wall = time.time()
    battle = replay_io.Battle(a.replay)
    t0 = max(0.0, a.start)
    t1 = min(battle.t_end + 3.0, a.end if a.end is not None else battle.t_end)  # up to 3 s epilogue allowed
    fps = a.fps
    nfr = max(2, int(round((t1 - t0) / a.speed * fps)) + 1)
    times = t0 + np.arange(nfr) * a.speed / fps
    frames = np.arange(1, nfr + 1, dtype=float)
    W, H = (int(v) for v in a.res.lower().split("x"))
    mode = a.camera
    trail_len = a.trail if a.trail is not None else \
        {"follow": 9.0, "orbit": 16.0, "tactical": 20.0}[mode] * max(1.0, (a.speed / 2.0) ** 0.6)
    min_px = a.min_px if a.min_px is not None else {"follow": 30.0, "orbit": 42.0, "tactical": 46.0}[mode]
    tag = f"{battle.scenario}_{mode}_{int(t0)}-{int(t1)}"
    out = os.path.abspath(a.out or os.path.join(su.RENDERS_DIR, "replays", tag + ".mp4"))
    if a.preview:
        out = out.replace(".mp4", "_preview.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    frames_dir = out[:-4] + "_frames"
    print(f"[replay] {battle.scenario} ({'SYNTHETIC' if battle.synthetic else 'real'}) t={t0:.1f}-{t1:.1f}s "
          f"speed x{a.speed} -> {nfr} frames @ {fps} fps, camera {mode}")

    # ---------------- scene ---------------------------------------------------------------------------------
    su.reset_scene()
    sc = bpy.context.scene
    if a.look == "physical":
        su.setup_render("EEVEE", res=(W, H), samples=(8 if a.preview else a.samples),
                        percentage=(50 if a.preview else 100), look="AgX - Punchy", exposure=0.0)
    else:
        su.setup_render("EEVEE", res=(W, H), samples=(8 if a.preview else a.samples),
                        percentage=(50 if a.preview else 100), view="Standard", look="None", exposure=0.0)
    sc.eevee.shadow_pool_size = "1024"
    sc.render.fps = fps
    sc.frame_start, sc.frame_end = 1, nfr
    if a.preview:
        sc.frame_step = 2
    sun_el, sun_az = (float(v) for v in a.sun.split(","))
    alts = np.concatenate([tr.pos[:, 2] for tr in battle.tracks])
    sheets = () if (a.no_sheets or mode == "tactical") else ("floor", "ceiling")
    env_objs = env.build(sun_elev=sun_el, sun_az=sun_az, cam_altitude=float(np.median(alts)), sheets=sheets,
                         look=a.look, sheet_line_alpha=(0.24 if a.sheet_grid else 0.0),
                         sheet_alpha=(0.035 if a.sheet_grid else 0.03), sheet_grid_period=1000.0,
                         ocean_grid_scale=(0.35 if a.sheet_grid else 1.0))

    # camera object
    cam_data = bpy.data.cameras.new("ReplayCam")
    cam = bpy.data.objects.new("ReplayCam", cam_data)
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam_data.sensor_width = 36.0
    lens = a.lens or (35.0 if mode == "follow" else 40.0)
    cam_data.lens = lens
    hfov = 2 * math.atan(18.0 / lens)
    vfov = 2 * math.atan(math.tan(hfov / 2) * H / W)

    # ---------------- camera path --------------------------------------------------------------------------
    pre = int(fps * 3)  # pre-roll for smoothing
    times_pre = np.concatenate([t0 - np.arange(pre, 0, -1) * a.speed / fps, times])
    times_pre = np.clip(times_pre, 0.0, None)
    ortho_scales = None
    foci = None
    if mode == "follow":
        focus = a.focus or next(t.id for t in battle.tracks if t.team == "blue")
        Dc, Sc, Hc = (float(v) for v in a.chase.split(","))
        locs, tgts, foci = cam_follow(battle, times_pre, fps, focus, D=Dc, S=Sc, H=Hc)
        locs, tgts, foci = locs[pre:], tgts[pre:], foci[pre:]
        cam_data.clip_start, cam_data.clip_end = 1.0, 6.0e5
    elif mode == "orbit":
        locs, tgts, _ = cam_orbit(battle, times_pre, fps, vfov=vfov, focus=a.focus, radius=a.radius,
                                  el_deg=a.elev if a.elev is not None else 11.0, az0=a.az0,
                                  deg_per_s=a.orbit_speed, zoom=a.zoom)
        locs, tgts = locs[pre:], tgts[pre:]
        cam_data.clip_start, cam_data.clip_end = 40.0, 8.0e5
    else:
        locs, ortho_scales = cam_tactical(battle, times_pre, fps)
        locs, ortho_scales = locs[pre:], ortho_scales[pre:]
        tgts = None
        cam_data.type = "ORTHO"
        cam_data.clip_start, cam_data.clip_end = 1000.0, 1.0e5
    quats = []
    for i in range(nfr):
        if mode == "tactical":
            quats.append((1.0, 0.0, 0.0, 0.0))
        else:
            d = Vector(tgts[i]) - Vector(locs[i])
            q = d.to_track_quat("-Z", "Y")
            quats.append(tuple(q))
    quats = np.array(quats)
    for i in range(1, nfr):
        if np.dot(quats[i - 1], quats[i]) < 0:
            quats[i] = -quats[i]
    cam.rotation_mode = "QUATERNION"
    anim_vec(cam, "location", frames, locs)
    anim_vec(cam, "rotation_quaternion", frames, quats)
    if ortho_scales is not None:
        anim(cam_data, "ortho_scale", 0, frames, ortho_scales)
    # limit sheets: hide a sheet while the camera is on its far side (looking through it only tints the view)
    if "ceiling" in env_objs:
        above = (locs[:, 2] > env.CEILING_M).astype(float)
        anim(env_objs["ceiling"], "hide_render", 0, frames, above)
    if "floor" in env_objs:
        below = (locs[:, 2] < env.FLOOR_M).astype(float)
        anim(env_objs["floor"], "hide_render", 0, frames, below)

    # ---------------- aircraft -----------------------------------------------------------------------------
    masters = {key: models_io.load_master(key) for key in ("f16", "a4")}
    objs = {}
    scales_all = {}
    for tr in battle.tracks:
        key = "a4" if tr.airframe.startswith("a4") else "f16"
        ob = models_io.instance(masters[key], tr.id, tr.team)
        ob.rotation_mode = "QUATERNION"
        ob.visible_shadow = (mode == "follow")
        P = np.array([tr.position(t) for t in times])
        Q = np.array([tr.quaternion(t) for t in times])
        for i in range(1, nfr):
            if np.dot(Q[i - 1], Q[i]) < 0:
                Q[i] = -Q[i]
        # on-screen size rule
        if mode == "tactical":
            s = ortho_scales * min_px / (W * AC_LEN)
        else:
            d = np.linalg.norm(P - locs, axis=1)
            s = d * (2 * math.tan(hfov / 2)) * min_px / (W * AC_LEN)
        s = np.clip(s, 1.0, 400.0)
        alive = np.array([tr.is_alive(t) for t in times])
        s = np.where(alive, s, 0.0)
        anim_vec(ob, "location", frames, P)
        anim_vec(ob, "rotation_quaternion", frames, Q)
        anim_vec(ob, "scale", frames, np.stack([s, s, s], -1))
        objs[tr.id] = ob
        scales_all[tr.id] = np.where(alive, s, np.nan)
    if mode == "tactical":  # team-coloured contact rings: readable team identity in the top-down view
        rmats = {tm: glow_material(f"contact_{tm}", TEAM_HEX[tm], 2.0) for tm in ("blue", "red")}
        for tr in battle.tracks:
            rg = make_ring(f"contact_{tr.id}", rmats[tr.team], inner=0.80, seg=64)
            P = np.array([tr.position(t) for t in times])
            s = np.nan_to_num(scales_all[tr.id], nan=0.0) * AC_LEN * 0.62
            anim_vec(rg, "location", frames, P + np.array([0.0, 0.0, 30.0]))
            anim_vec(rg, "scale", frames, np.stack([s, s, np.ones(nfr)], -1))
            rg.color = (1, 1, 1, 0.85)
    print(f"[replay] aircraft keyed ({time.time() - t_wall:.1f}s)")

    # ---------------- trails -------------------------------------------------------------------------------
    ng = trail_node_group()
    tmats = {"blue": trail_material("blue"), "red": trail_material("red")}
    if mode == "tactical":
        rmin, k = 1.0, 0.0
    else:
        rmin, k = (0.15 if mode == "follow" else 2.0), 2.1 * math.tan(hfov / 2) / W    # ~4 px wide tube
    for tr in battle.tracks:
        ob = make_trail(tr, t0 - trail_len, t1, cam, ng, tmats[tr.team], rmin, k)
        if ob is None:
            continue
        if mode == "tactical":  # constant world radius per frame in ortho (~2.3 px wide)
            rad = ortho_scales * 2.0 / W
            path = set_gn_input(ob.modifiers["TrailTube"], ng, "RadiusMin", float(rad[0]))
            anim(ob, path, 0, frames, rad)
        if mode == "follow":
            ob["near0"], ob["near1"] = 45.0, 240.0
        anim(ob, '["now"]', 0, frames, times)
        V = np.array([max(60.0, float(np.linalg.norm(tr.velocity(t)))) for t in times])
        sc_ = np.nan_to_num(scales_all[tr.id], nan=1.0)
        lag = 0.45 * AC_LEN * sc_ / V
        anim(ob, '["lag"]', 0, frames, lag)
        ob["trail_len"] = trail_len
    print(f"[replay] trails built ({time.time() - t_wall:.1f}s)")

    # ---------------- cannon cones -------------------------------------------------------------------------
    cmats = {"blue": cone_material("blue"), "red": cone_material("red")}
    for tr in battle.tracks:
        fire = np.array([tr.value(tr.fire, t) if tr.is_alive(t) else 0 for t in times], dtype=float)
        if fire.max() <= 0:
            continue
        cone = make_cone(f"cone_{tr.id}", cmats[tr.team])
        cone["cone_alpha"] = 0.12 if mode == "follow" else 0.5
        cone.rotation_mode = "QUATERNION"
        sc_ = np.nan_to_num(scales_all[tr.id], nan=1.0)
        P = np.array([tr.position(t) for t in times])
        Q = np.array([tr.quaternion(t) for t in times])
        for i in range(1, nfr):
            if np.dot(Q[i - 1], Q[i]) < 0:
                Q[i] = -Q[i]
        noses = np.array([replay_io.rotate(Q[i], np.array([0.0, 1.0, 0.0])) for i in range(nfr)])
        apex = P + noses * (0.5 * AC_LEN * sc_)[:, None]
        # fade 0.25 s (video) in/out
        alpha = ema(fire, 1 - math.exp(-1.0 / (fps * 0.08)))
        anim_vec(cone, "location", frames, apex)
        anim_vec(cone, "rotation_quaternion", frames, Q)
        anim(cone, "color", 3, frames, alpha)
        anim(cone, "scale", 0, frames, np.where(alpha > 0.01, 1.0, 0.0))
        anim(cone, "scale", 1, frames, np.where(alpha > 0.01, 1.0, 0.0))
        anim(cone, "scale", 2, frames, np.where(alpha > 0.01, 1.0, 0.0))

    # ---------------- kills / crashes ----------------------------------------------------------------------
    flash_m = glow_material("flash", "#FFB347", 12.0, rim_power=-2.0)
    core_m = glow_material("flash_core", "#FFF4DD", 30.0, rim_power=-1.5)
    smoke_m = smoke_material()
    ring_m = glow_material("limit_ring", LIMIT_HEX, 6.0)
    events_out = []
    for (te, vid, kind, extra) in battle.losses():
        if te < t0 - 4.0 or te > t1:
            continue
        tr = battle.by_id[vid]
        pos = tr.position(te - 1e-3)
        # marker size follows the on-screen rule at the event (uses the last visible scale)
        idx = int(np.clip(round((te - t0) / a.speed * fps), 0, nfr - 1))
        sv = scales_all[vid][:idx + 1]
        s_ev = float(np.nanmax(sv[-30:])) if np.any(~np.isnan(sv)) else 1.0
        if mode == "tactical":
            s_ev = float(ortho_scales[idx] * min_px / (W * AC_LEN))
        s_ev = max(1.0, s_ev)
        f_ev = 1 + (te - t0) / a.speed * fps
        events_out.append({"t": te, "frame": round(f_ev, 2), "type": kind, "aircraft": vid, "detail": extra,
                           "pos": [round(float(v), 1) for v in pos]})

        def env_curve(dur_s, rise_s):
            fr = frames
            tt = (fr - f_ev) / fps * 1.0  # video seconds after event
            grow = np.clip(tt / max(1e-3, rise_s), 0, 1)
            fade = np.clip(1 - (tt - rise_s) / max(1e-3, dur_s - rise_s), 0, 1)
            on = (tt >= 0).astype(float)
            return tt, grow, fade * on

        tt, grow, fade = env_curve(1.1, 0.18)
        fl = make_sphere(f"flash_{vid}", flash_m, r=1.0)
        fl.location = pos
        rad = 5.0 * s_ev * (0.3 + 0.9 * np.sqrt(grow))
        anim_vec(fl, "scale", frames, np.stack([rad, rad, rad], -1))
        anim(fl, "color", 3, frames, fade * 0.9)
        tt2, grow2, fade2 = env_curve(0.45, 0.06)
        co = make_sphere(f"core_{vid}", core_m, r=1.0)
        co.location = pos
        rc = 2.4 * s_ev * (0.4 + 0.6 * grow2)
        anim_vec(co, "scale", frames, np.stack([rc, rc, rc], -1))
        anim(co, "color", 3, frames, fade2)
        for j in range(3):  # smoke puffs drifting up
            tt3, grow3, fade3 = env_curve(4.0, 2.2)
            sm = make_sphere(f"smoke_{vid}_{j}", smoke_m, r=1.0, seg=20, ring=10)
            off = np.array([math.cos(j * 2.1), math.sin(j * 2.1), 0.3 * j]) * 1.6 * s_ev
            p0 = np.array(pos) + off
            drift = np.stack([np.zeros(nfr), np.zeros(nfr), np.clip(tt3, 0, None) * 1.0 * s_ev], -1)
            anim_vec(sm, "location", frames, p0 + drift)
            rs = (2.2 + 0.9 * j) * s_ev * (0.2 + 0.8 * np.sqrt(grow3))
            anim_vec(sm, "scale", frames, np.stack([rs, rs, rs], -1))
            anim(sm, "color", 3, frames, fade3 * (tt3 > 0.08) * 0.85)
        if kind == "crash" and extra in ("floor", "ceiling"):
            zr = battle.floor if extra == "floor" else battle.ceiling
            tt4, grow4, fade4 = env_curve(2.6, 2.6)
            rg = make_ring(f"ring_{vid}", ring_m)
            rg.location = (pos[0], pos[1], zr)
            rr = 25.0 * s_ev * (0.05 + grow4 ** 0.6)
            anim_vec(rg, "scale", frames, np.stack([rr, rr, np.ones(nfr)], -1))
            anim(rg, "color", 3, frames, fade4 * (tt4 >= 0))

    # ---------------- shield bubbles -----------------------------------------------------------------------
    sh_m = glow_material("shield", SHIELD_HEX, 5.0, rim_power=2.0)
    for tr in battle.tracks:
        shv = np.array([tr.value(tr.shield, t) if tr.is_alive(t) else 0 for t in times], dtype=float)
        if shv.max() <= 0:
            continue
        b = make_sphere(f"shield_{tr.id}", sh_m, r=1.0, seg=32, ring=16)
        sc_ = np.nan_to_num(scales_all[tr.id], nan=1.0)
        P = np.array([tr.position(t) for t in times])
        on = ema((shv > 0).astype(float), 1 - math.exp(-1.0 / (fps * 0.12)))
        rad = 10.5 * sc_ * (0.85 + 0.15 * on)
        anim_vec(b, "location", frames, P)
        anim_vec(b, "scale", frames, np.stack([rad, rad, rad * 0.62], -1) * (on > 0.01)[:, None])
        anim(b, "color", 3, frames, on * (0.85 + 0.15 * np.sin(times * 9.0)))
        for e in battle.events:
            if e["type"] in ("shield_on", "shield_off") and e["aircraft"] == tr.id and t0 <= e["t"] <= t1:
                events_out.append({"t": e["t"], "frame": round(1 + (e["t"] - t0) / a.speed * fps, 2),
                                   "type": e["type"], "aircraft": tr.id, "detail": e.get("mode")})
    for e in battle.events:
        if e["type"] == "burst" and t0 <= e["t"] <= t1:
            events_out.append({"t": e["t"], "frame": round(1 + (e["t"] - t0) / a.speed * fps, 2),
                               "type": "burst", "aircraft": e["aircraft"], "detail": e.get("ammo_left")})
    events_out.sort(key=lambda e: e["t"])
    print(f"[replay] effects built ({time.time() - t_wall:.1f}s)")

    # ---------------- labels sidecar for the compositor -----------------------------------------------------
    labels = {"replay": os.path.basename(a.replay), "scenario": battle.scenario, "synthetic": battle.synthetic,
              "camera": mode, "fps": fps, "width": W, "height": H, "t_start": t0, "t_end": t1,
              "battle_t_end": battle.t_end,  # sim_time beyond this = extrapolated epilogue (no recorded data)
              "speed": a.speed, "frames": nfr, "sim_time": [round(float(t), 3) for t in times],
              "aircraft": [{"id": tr.id, "team": tr.team, "airframe": tr.airframe.upper()} for tr in battle.tracks],
              "focus": foci, "events": events_out, "screen": {}}
    for tr in battle.tracks:
        labels["screen"][tr.id] = []
    opt_name = {0: "attack", 1: "engage", 2: "defend"}
    for i in range(nfr):
        sc.frame_set(i + 1)
        t = times[i]
        for tr in battle.tracks:
            if not tr.is_alive(t):
                labels["screen"][tr.id].append(None)
                continue
            p = Vector(tr.position(t))
            v = world_to_camera_view(sc, cam, p)
            inside = 0.0 <= v.x <= 1.0 and 0.0 <= v.y <= 1.0 and v.z > 0
            labels["screen"][tr.id].append({
                "x": round(v.x * W, 1), "y": round((1 - v.y) * H, 1), "in": inside, "depth": round(v.z, 1),
                "alt": round(float(p.z), 0), "opt": opt_name.get(int(tr.value(tr.opt, t)), None),
                "fire": int(tr.value(tr.fire, t)), "shield": int(tr.value(tr.shield, t)),
                "scale": round(float(scales_all[tr.id][i]) if not np.isnan(scales_all[tr.id][i]) else 0.0, 2)})
    with open(out[:-4] + ".labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, separators=(",", ":"))
    sc.frame_set(1)
    if a.labels_only:
        print(f"[replay] labels written -> {out[:-4]}.labels.json")
        return

    if a.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=out[:-4] + ".blend")

    # ---------------- render -------------------------------------------------------------------------------
    if os.path.isdir(frames_dir):
        shutil.rmtree(frames_dir)
    os.makedirs(frames_dir)
    sc.render.filepath = os.path.join(frames_dir, "f_")
    if a.frames:
        for fr in [int(v) for v in a.frames.split(",")]:
            sc.frame_set(fr)
            sc.render.filepath = os.path.join(frames_dir, f"f_{fr:04d}.png")
            bpy.ops.render.render(write_still=True)
        print(f"[replay] stills done in {time.time() - t_wall:.0f}s -> {frames_dir}")
        return
    bpy.ops.render.render(animation=True)
    print(f"[replay] frames rendered ({time.time() - t_wall:.0f}s)")
    pattern = os.path.join(frames_dir, "f_%04d.png")
    if a.preview:
        # frame_step 2 -> renumber to a contiguous sequence
        files = sorted(f for f in os.listdir(frames_dir) if f.endswith(".png"))
        for j, fn in enumerate(files):
            os.replace(os.path.join(frames_dir, fn), os.path.join(frames_dir, f"p_{j + 1:04d}.png"))
        pattern = os.path.join(frames_dir, "p_%04d.png")
        su.encode_mp4(pattern, out, fps=fps // 2, crf=23)
    else:
        su.encode_mp4(pattern, out, fps=fps, crf=18)
    if not a.keep_frames and not a.preview:
        # keep a few stills for slides / thumbnails
        keep = os.path.join(os.path.dirname(out), "stills")
        os.makedirs(keep, exist_ok=True)
        for fr in (1, nfr // 2, nfr):
            src = os.path.join(frames_dir, f"f_{fr:04d}.png")
            if os.path.exists(src):
                shutil.copy(src, os.path.join(keep, f"{os.path.basename(out)[:-4]}_f{fr:04d}.png"))
        shutil.rmtree(frames_dir)
    print(f"[replay] done in {time.time() - t_wall:.0f}s -> {out}")


if __name__ == "__main__":
    main()
