"""Procedural F-16 and A-4 Skyhawk models for Blender 5.2 (bmesh lofts, no external assets).

Model frame (metres, real-world size): +Y = nose (forward), +X = right wing, +Z = up.
Origin = approximate centre of gravity. `s` below is the fuselage station in metres aft of the nose tip,
mapped to Y = S0 - s. Proportions were taken from public-domain 3-view line drawings (Wikimedia Commons:
"GENERAL DYNAMICS F-16 FIGHTING FALCON.svg", "Douglas A-4E Skyhawk 3-view line drawing.png") by measuring them
on a metre grid.

Fuselages are lofted from control-point cross-sections (10 points per half section, centripetal Catmull-Rom),
which lets the F-16 carry its blended strake (LERX) fillet in the section itself.

Material slots (same order on both aircraft; slot 4 can be overridden per object for team colours):
  0 airframe  1 dark (intake ducts, engine face)  2 metal (nozzle)  3 canopy glass
  4 team_accent  5 airframe_dark (radome, frames)  6 missile (AIM-9 white)
"""
import math

import bmesh
import bpy
from mathutils import Vector

MAT_BODY, MAT_DARK, MAT_METAL, MAT_GLASS, MAT_ACCENT, MAT_BODY2, MAT_WHITE = range(7)
SLOT_NAMES = ["airframe", "intake_dark", "nozzle_metal", "canopy_glass", "team_accent", "airframe_dark",
              "missile_white"]

TEAM_HEX = {"blue": "#2F6FDE", "red": "#D64545", "neutral": "#C9CED6"}


# ----------------------------------------------------------------------------------------------------------
# math helpers
# ----------------------------------------------------------------------------------------------------------
class Pchip:
    """Monotone piecewise-cubic interpolation (no overshoot), pure Python."""

    def __init__(self, xs, ys):
        self.x, self.y = list(xs), list(ys)
        n = len(xs)
        h = [xs[i + 1] - xs[i] for i in range(n - 1)]
        d = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
        m = [0.0] * n
        if n == 2:
            m = [d[0], d[0]]
        else:
            m[0], m[-1] = d[0], d[-1]
            for i in range(1, n - 1):
                if d[i - 1] * d[i] <= 0:
                    m[i] = 0.0
                else:
                    w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
                    m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
        self.h, self.m = h, m

    def __call__(self, x):
        xs, ys, h, m = self.x, self.y, self.h, self.m
        if x <= xs[0]:
            return ys[0]
        if x >= xs[-1]:
            return ys[-1]
        lo, hi = 0, len(xs) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if xs[mid] <= x:
                lo = mid
            else:
                hi = mid
        i = lo
        t = (x - xs[i]) / h[i]
        t2, t3 = t * t, t * t * t
        return ((2 * t3 - 3 * t2 + 1) * ys[i] + (t3 - 2 * t2 + t) * h[i] * m[i]
                + (-2 * t3 + 3 * t2) * ys[i + 1] + (t3 - t2) * h[i] * m[i + 1])


def table(rows):
    """rows: list of tuples (s, v1, v2, ...) -> list of Pchip, one per value column."""
    s = [r[0] for r in rows]
    return [Pchip(s, [r[k] for r in rows]) for k in range(1, len(rows[0]))]


def spow(v, e):
    return math.copysign(abs(v) ** e, v)


def stations(*segments):
    """stations((a, b, n), (b, c, m), ...) -> sorted unique list of samples."""
    out = []
    for a, b, n in segments:
        for k in range(n + 1):
            out.append(a + (b - a) * k / n)
    return sorted(set(round(v, 6) for v in out))


def hex_to_linear(hx):
    hx = hx.lstrip("#")
    c = [int(hx[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(((v + 0.055) / 1.055) ** 2.4 if v > 0.04045 else v / 12.92 for v in c)


def catmull_rom_loop(pts, counts, alpha=0.5):
    """Closed centripetal Catmull-Rom through 2D points; counts[i] samples on segment i (P_i -> P_i+1)."""
    n = len(pts)
    out = []
    for i in range(n):
        p0, p1, p2, p3 = pts[(i - 1) % n], pts[i], pts[(i + 1) % n], pts[(i + 2) % n]

        def nxt(t, a, b):
            return t + max(math.hypot(b[0] - a[0], b[1] - a[1]), 1e-7) ** alpha

        t0 = 0.0
        t1 = nxt(t0, p0, p1)
        t2 = nxt(t1, p1, p2)
        t3 = nxt(t2, p2, p3)

        def lerp(a, b, ta, tb, t):
            w = (t - ta) / (tb - ta)
            return (a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w)

        for k in range(counts[i]):
            t = t1 + (t2 - t1) * k / counts[i]
            a1 = lerp(p0, p1, t0, t1, t)
            a2 = lerp(p1, p2, t1, t2, t)
            a3 = lerp(p2, p3, t2, t3, t)
            b1 = lerp(a1, a2, t0, t2, t)
            b2 = lerp(a2, a3, t1, t3, t)
            out.append(lerp(b1, b2, t1, t2, t))
    return out


# ----------------------------------------------------------------------------------------------------------
# bmesh builders
# ----------------------------------------------------------------------------------------------------------
def _ring_is_point(r, eps=1e-5):
    p0 = r[0]
    return all((p - p0).length < eps for p in r)


def loft(rings, mat_fn=None, cap_start=True, cap_end=True, mat_cap=None):
    """Loft closed rings (lists of Vector, equal length) into a closed bmesh with outward normals.
    Rings that collapse to a point become pole vertices. mat_fn(i, j) -> material of quad (ring i -> i+1, seg j)."""
    bm = bmesh.new()
    vr = []
    for r in rings:
        vr.append([bm.verts.new(r[0])] if _ring_is_point(r) else [bm.verts.new(p) for p in r])
    M = max(len(r) for r in rings)
    for i in range(len(vr) - 1):
        A, B = vr[i], vr[i + 1]
        if len(A) == 1 and len(B) == 1:
            continue
        for j in range(M):
            j2 = (j + 1) % M
            if len(A) == 1:
                f = bm.faces.new((A[0], B[j2], B[j]))
            elif len(B) == 1:
                f = bm.faces.new((A[j], A[j2], B[0]))
            else:
                f = bm.faces.new((A[j], A[j2], B[j2], B[j]))
            f.material_index = mat_fn(i, j) if mat_fn else 0
    if cap_start and len(vr[0]) > 2:
        f = bm.faces.new(list(reversed(vr[0])))
        f.material_index = mat_cap if mat_cap is not None else (mat_fn(0, 0) if mat_fn else 0)
    if cap_end and len(vr[-1]) > 2:
        f = bm.faces.new(vr[-1])
        f.material_index = mat_cap if mat_cap is not None else (mat_fn(len(vr) - 2, 0) if mat_fn else 0)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if bm.calc_volume(signed=True) < 0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    return bm


def mirror_x(bm):
    """Append a mirrored (X -> -X) copy of all geometry with corrected winding."""
    geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
    ret = bmesh.ops.duplicate(bm, geom=geom)
    new_verts = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
    new_faces = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMFace)]
    for v in new_verts:
        v.co.x = -v.co.x
    bmesh.ops.reverse_faces(bm, faces=new_faces)
    return bm


class Assembler:
    """Collect part bmeshes into one mesh (single object, shared material slots)."""

    def __init__(self, name):
        self.name = name
        self.mesh = bpy.data.meshes.new(name)
        self.bm = bmesh.new()

    def add(self, part_bm, mirror=False):
        if mirror:
            mirror_x(part_bm)
        tmp = bpy.data.meshes.new("_tmp")
        part_bm.to_mesh(tmp)
        part_bm.free()
        self.bm.from_mesh(tmp)
        bpy.data.meshes.remove(tmp)

    def finish(self, sharp_angle_deg=40.0):
        self.bm.to_mesh(self.mesh)
        self.bm.free()
        me = self.mesh
        me.shade_smooth()
        me.set_sharp_from_angle(angle=math.radians(sharp_angle_deg))
        me.validate()
        me.update()
        return me


# ----------------------------------------------------------------------------------------------------------
# section generators
# ----------------------------------------------------------------------------------------------------------
# control points per half section: U0 (top centre), U1, U2, U3, U4, ET (edge top), EB (edge bottom), L1, L2, L3
ROUND_ANGLES = [90, 62, 38, 20, 8, 1.5, -1.5, -22, -50, -90]
HALF_COUNTS = [3, 3, 3, 3, 4, 2, 4, 3, 4]          # samples per segment U0->U1 ... L2->L3


def round_sec(hw, zc, ht, hb, nt=2.0, nb=2.0):
    pts = []
    for a in ROUND_ANGLES:
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        n = nt if s >= 0 else nb
        pts.append((hw * spow(c, 2.0 / n), zc + (ht if s >= 0 else hb) * spow(s, 2.0 / n)))
    pts[0] = (0.0, pts[0][1])
    pts[-1] = (0.0, pts[-1][1])
    return pts


def point_sec(z):
    return [(0.0, z)] * 10


def section_loft(keys, s_list, S0, mat_fn=None, cap_start=False, cap_end=True, x0=0.0):
    """keys: list of (s, [10 (x, z) points, right half]). Interpolates every control point along s with PCHIP,
    builds the closed mirrored loop and samples it with Catmull-Rom."""
    ks = [k[0] for k in keys]
    interp = [[Pchip(ks, [k[1][i][c] for k in keys]) for c in (0, 1)] for i in range(10)]
    counts = HALF_COUNTS + list(reversed(HALF_COUNTS))
    rings = []
    for s in s_list:
        half = [(interp[i][0](s), interp[i][1](s)) for i in range(10)]
        loop = half + [(-x, z) for (x, z) in reversed(half[1:-1])]
        pts = catmull_rom_loop(loop, counts)
        rings.append([Vector((x0 + x, S0 - s, z)) for (x, z) in pts])
    return loft(rings, mat_fn=(lambda i, j: mat_fn(s_list[i], j)) if mat_fn else None,
                cap_start=cap_start, cap_end=cap_end)


def superellipse_ring(hw, zc, zt, zb, nt, nb, M, x0=0.0):
    pts = []
    for k in range(M):
        a = math.pi / 2 - 2 * math.pi * k / M
        c, s = math.cos(a), math.sin(a)
        if s >= 0:
            x, z = hw * spow(c, 2.0 / nt), zc + (zt - zc) * spow(s, 2.0 / nt)
        else:
            x, z = hw * spow(c, 2.0 / nb), zc + (zc - zb) * spow(s, 2.0 / nb)
        pts.append((x0 + x, z))
    return pts


def profile_body(rows, s_list, S0, M=32, mat_fn=None, x0=0.0, cap_start=True, cap_end=True):
    """Simple loft from rows=(s, hw, zc, zt, zb, nt, nb)."""
    fhw, fzc, fzt, fzb, fnt, fnb = table(rows)
    rings = []
    for s in s_list:
        pts = superellipse_ring(fhw(s), fzc(s), fzt(s), fzb(s), fnt(s), fnb(s), M, x0=x0)
        rings.append([Vector((x, S0 - s, z)) for (x, z) in pts])
    return loft(rings, mat_fn=(lambda i, j: mat_fn(s_list[i], j)) if mat_fn else None,
                cap_start=cap_start, cap_end=cap_end)


def airfoil_half_thickness(x, t, p=0.3):
    """NACA-00xx half thickness (closed trailing edge) with the max-thickness position moved to p."""
    if x <= 0.0 or x >= 1.0:
        return 0.0
    e = math.log(0.3) / math.log(p)
    xx = x ** e
    return 5.0 * t * (0.2969 * math.sqrt(xx) - 0.1260 * xx - 0.3516 * xx ** 2 + 0.2843 * xx ** 3
                      - 0.1036 * xx ** 4)


def lifting_surface(sts, to_xyz, n_chord=18, mat_fn=None, cap_root=True, cap_tip=True):
    """Loft airfoil sections. sts: dicts {span, le, te, t, p (opt), off (opt)}; le/te are stations s (le < te),
    t thickness ratio, off a shift normal to the chord plane. to_xyz(span, s, h) -> Vector."""
    xs = [0.5 * (1 - math.cos(math.pi * k / (n_chord - 1))) for k in range(n_chord)]
    rings = []
    for st in sts:
        le, te, t = st["le"], st["te"], st["t"]
        p, off, span = st.get("p", 0.3), st.get("off", 0.0), st["span"]
        c = te - le
        ring = [to_xyz(span, te, off)]
        for x in reversed(xs[1:-1]):
            ring.append(to_xyz(span, le + x * c, off + airfoil_half_thickness(x, t, p) * c))
        ring.append(to_xyz(span, le, off))
        for x in xs[1:-1]:
            ring.append(to_xyz(span, le + x * c, off - airfoil_half_thickness(x, t, p) * c))
        rings.append(ring)
    return loft(rings, mat_fn=mat_fn, cap_start=cap_root, cap_end=cap_tip)


def canopy(rows, s_list, S0, M=30, embed=0.12):
    """Bubble canopy: rows=(s, half_width, height, z_base, n). Upper superellipse + flat buried base."""
    fw, fh, fz, fn = table(rows)
    rings = []
    half = M - 2
    for s in s_list:
        w, h, z0, n = fw(s), fh(s), fz(s), fn(s)
        if w < 1e-4:
            rings.append([Vector((0.0, S0 - s, z0))] * M)
            continue
        ring = []
        for k in range(half + 1):
            a = math.pi * k / half
            c, sn = math.cos(a), math.sin(a)
            ring.append(Vector((w * spow(c, 2.0 / n), S0 - s, z0 + h * spow(sn, 2.0 / n))))
        ring.append(Vector((-w * 0.97, S0 - s, z0 - embed)))
        ring.append(Vector((w * 0.97, S0 - s, z0 - embed)))
        rings.append(ring)
    return loft(rings, mat_fn=lambda i, j: MAT_GLASS)


def revolve(rows, S0, axis_x=0.0, axis_z=0.0, M=40, mat_fn=None, ripple=None):
    """Axisymmetric loft along -Y. rows: (s, r) in order (may go back and forth, e.g. a lip roll)."""
    rings = []
    for (s, r) in rows:
        if r < 1e-5:
            rings.append([Vector((axis_x, S0 - s, axis_z))] * M)
            continue
        ring = []
        for k in range(M):
            phi = 2 * math.pi * k / M
            rr = r * (ripple(s, phi) if ripple else 1.0)
            ring.append(Vector((axis_x + rr * math.cos(phi), S0 - s, axis_z + rr * math.sin(phi))))
        rings.append(ring)
    return loft(rings, mat_fn=mat_fn)


def duct(rows, n_outer, S0, M=40, shear=None):
    """Open intake with lip thickness as one closed loft: outer rings (back -> front), then lip/inner rings
    (front -> back), closed by a dark cap. rows: (s, hw, zt, zb, n_top, n_bot, inset)."""
    rings = []
    for (s, hw, zt, zb, ntop, nbot, inset) in rows:
        hw2, zt2, zb2 = hw - inset, zt - inset, zb + inset
        zc = zt2 - 0.35 * (zt2 - zb2)
        pts = superellipse_ring(hw2, zc, zt2, zb2, ntop, nbot, M)
        rings.append([Vector((x, S0 - (s + (shear(z) if shear else 0.0)), z)) for (x, z) in pts])
    return loft(rings, mat_fn=lambda i, j: MAT_BODY if i < n_outer - 1 else MAT_DARK, mat_cap=MAT_DARK)


def side_intake(rows, n_outer, S0, x_side, M_round=26, M_flat=6, shear=None):
    """D-section side intake: flat side follows the fuselage side x_side(s), round side bulges outward.
    rows: (s, protrusion, zt, zb, n, inset)."""
    rings = []
    for (s, prot, zt, zb, n, inset) in rows:
        x0 = x_side(s) - 0.05
        zt2, zb2 = zt - inset, zb + inset
        zc = 0.5 * (zt2 + zb2)
        xo = prot + 0.05 - inset
        pts = []
        for k in range(M_round + 1):
            a = math.pi / 2 - math.pi * k / M_round
            c, sn = math.cos(a), math.sin(a)
            pts.append((x0 + inset * 0.6 + xo * spow(c, 2.0 / n), zc + (zt2 - zc) * spow(sn, 2.0 / n)))
        for k in range(1, M_flat):
            pts.append((x0 + inset * 0.6, zb2 + (zt2 - zb2) * k / M_flat))
        rings.append([Vector((x, S0 - (s + (shear(z) if shear else 0.0)), z)) for (x, z) in pts])
    return loft(rings, mat_fn=lambda i, j: MAT_BODY if i < n_outer - 1 else MAT_DARK, mat_cap=MAT_DARK)


def box(cx, cy, cz, sx, sy, sz, mat=MAT_BODY):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((cx + v.co.x * sx, cy + v.co.y * sy, cz + v.co.z * sz))
    for f in bm.faces:
        f.material_index = mat
    return bm


def frame_ring(can_rows, s_frame, thick, S0, grow=0.014, mat=MAT_BODY2):
    """Thin canopy frame hoop following a canopy() table at station s_frame."""
    fw, fh, fz, fn = table(can_rows)
    rings = []
    for s in (s_frame - thick / 2, s_frame + thick / 2):
        w, h, z0, n = fw(s_frame) + grow, fh(s_frame) + grow, fz(s_frame), fn(s_frame)
        ring = []
        for k in range(29):
            a = math.pi * k / 28
            ring.append(Vector((w * spow(math.cos(a), 2 / n), S0 - s, z0 + h * spow(math.sin(a), 2 / n))))
        ring.append(Vector((-w * 0.97, S0 - s, z0 - 0.10)))
        ring.append(Vector((w * 0.97, S0 - s, z0 - 0.10)))
        rings.append(ring)
    return loft(rings, mat_fn=lambda i, j: mat)


# ----------------------------------------------------------------------------------------------------------
# materials
# ----------------------------------------------------------------------------------------------------------
def _principled(name, color, rough=0.5, metal=0.0, coat=0.0, emit=None, emit_strength=0.0, spec=0.5,
                coat_rough=0.08):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (-300, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Coat Roughness"].default_value = coat_rough
    bsdf.inputs["Specular IOR Level"].default_value = spec
    if emit is not None:
        bsdf.inputs["Emission Color"].default_value = (*emit, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emit_strength
    mat.diffuse_color = (*color, 1.0)
    return mat


def airframe_material(name, hexcol, rough=0.5, hex_under=None):
    """Matte airframe paint: counter-shaded (upper surfaces hexcol, undersides hex_under, soft blend driven by the
    object-space normal) plus a very faint large-scale tone/roughness variation (clean, not dirty)."""
    col = hex_to_linear(hexcol)
    col_u = hex_to_linear(hex_under) if hex_under else col
    mat = _principled(name, col, rough=rough, metal=0.0, coat=0.12, spec=0.5, coat_rough=0.25)
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    coord = nt.nodes.new("ShaderNodeTexCoord")
    coord.location = (-1300, 100)
    # counter-shading: factor 0 on top, 1 underneath
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-1100, 350)
    nt.links.new(coord.outputs["Normal"], sep.inputs[0])
    band = nt.nodes.new("ShaderNodeMapRange")
    band.location = (-900, 350)
    band.interpolation_type = "SMOOTHSTEP"
    band.inputs["From Min"].default_value = 0.25
    band.inputs["From Max"].default_value = -0.35
    nt.links.new(sep.outputs["Z"], band.inputs["Value"])
    two = nt.nodes.new("ShaderNodeMix")
    two.data_type = "RGBA"
    two.location = (-650, 350)
    two.inputs["A"].default_value = (*col, 1.0)
    two.inputs["B"].default_value = (*col_u, 1.0)
    nt.links.new(band.outputs["Result"], two.inputs["Factor"])
    tex = nt.nodes.new("ShaderNodeTexNoise")
    tex.location = (-900, 100)
    tex.inputs["Scale"].default_value = 0.6
    tex.inputs["Detail"].default_value = 2.0
    nt.links.new(coord.outputs["Object"], tex.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeMapRange")
    ramp.location = (-650, 100)
    ramp.inputs["From Min"].default_value = 0.3
    ramp.inputs["From Max"].default_value = 0.7
    ramp.inputs["To Min"].default_value = 0.96
    ramp.inputs["To Max"].default_value = 1.03
    nt.links.new(tex.outputs["Fac"], ramp.inputs["Value"])
    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.location = (-450, 200)
    mul.inputs["Factor"].default_value = 1.0
    nt.links.new(two.outputs["Result"], mul.inputs["A"])
    nt.links.new(ramp.outputs["Result"], mul.inputs["B"])
    nt.links.new(mul.outputs["Result"], bsdf.inputs["Base Color"])
    rr = nt.nodes.new("ShaderNodeMapRange")
    rr.location = (-650, -150)
    rr.inputs["To Min"].default_value = rough - 0.05
    rr.inputs["To Max"].default_value = rough + 0.05
    nt.links.new(tex.outputs["Fac"], rr.inputs["Value"])
    nt.links.new(rr.outputs["Result"], bsdf.inputs["Roughness"])
    mat.diffuse_color = (*[0.5 * (a + b) for a, b in zip(col, col_u)], 1.0)
    return mat


def _scale_hex(hx, k):
    return "#%02X%02X%02X" % tuple(min(255, int(int(hx.lstrip("#")[i:i + 2], 16) * k)) for i in (0, 2, 4))


def accent_material(team, emit_strength=0.25):
    col = hex_to_linear(TEAM_HEX[team])
    return _principled(f"team_accent_{team}", col, rough=0.35, coat=0.3, emit=col, emit_strength=emit_strength)


def make_materials(airframe_hex, team="blue"):
    """Return the 7 materials in slot order."""
    body = airframe_material(f"airframe_{airframe_hex.strip('#')}", _scale_hex(airframe_hex, 0.93),
                             hex_under=_scale_hex(airframe_hex, 1.16))
    dark_hex = "#%02X%02X%02X" % tuple(int(int(airframe_hex[i:i + 2], 16) * 0.74) for i in (1, 3, 5))
    body2 = airframe_material(f"airframe_dark_{airframe_hex.strip('#')}", dark_hex, rough=0.48)
    dark = _principled("intake_dark", (0.010, 0.010, 0.012), rough=0.75)
    metal = _principled("nozzle_metal", (0.20, 0.18, 0.16), rough=0.38, metal=0.9)
    glass = _principled("canopy_glass", (0.06, 0.045, 0.02), rough=0.03, metal=0.6, coat=1.0, spec=0.9,
                        coat_rough=0.02)
    accent = accent_material(team)
    white = _principled("missile_white", (0.70, 0.71, 0.72), rough=0.45, coat=0.1)
    return [body, dark, metal, glass, accent, body2, white]


def finish_object(name, me, mats, collection=None, weighted_normals=True):
    for m in mats:
        me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(ob)
    if weighted_normals:
        mod = ob.modifiers.new("WeightedNormal", "WEIGHTED_NORMAL")
        mod.keep_sharp = True
        mod.mode = "FACE_AREA_WITH_ANGLE"
        mod.weight = 50
    return ob


def set_team(ob, team):
    """Per-object team colour: override slot 4 at object level (mesh data stays shared between instances)."""
    slot = ob.material_slots[MAT_ACCENT]
    slot.link = "OBJECT"
    slot.material = accent_material(team)
    ob["team"] = team


# ----------------------------------------------------------------------------------------------------------
# F-16 Fighting Falcon (length 15.0 m incl. pitot, span 9.45 m, 9.96 m incl. tip missiles)
# z = 0 is the wing plane.
# ----------------------------------------------------------------------------------------------------------
def build_f16(name="F16", team="blue", collection=None, airframe_hex="#8A9199"):
    S0 = 8.0
    A = Assembler(name)

    def P(x, s, z):
        return Vector((x, S0 - s, z))

    # --- fuselage with blended strake: control-point sections --------------------------------------------
    keys = [
        (0.00, point_sec(-0.21)),
        (0.15, round_sec(0.075, -0.195, 0.060, 0.060)),
        (0.50, round_sec(0.195, -0.160, 0.160, 0.150)),
        (1.00, round_sec(0.315, -0.140, 0.235, 0.230)),
        (1.70, round_sec(0.430, -0.060, 0.350, 0.345, 2.05, 2.1)),
        (2.50, round_sec(0.525, 0.020, 0.455, 0.450, 2.3, 2.3)),
        #        U0            U1            U2            U3            U4            ET            EB
        #        L1            L2            L3
        (2.90, [(0, 0.505), (0.25, 0.500), (0.44, 0.470), (0.525, 0.340), (0.575, 0.170), (0.625, 0.030),
                (0.625, 0.008), (0.575, -0.110), (0.460, -0.370), (0, -0.445)]),
        (3.90, [(0, 0.520), (0.26, 0.515), (0.46, 0.480), (0.55, 0.320), (0.64, 0.150), (0.810, 0.038),
                (0.810, 0.014), (0.630, -0.035), (0.540, -0.300), (0, -0.460)]),
        (4.90, [(0, 0.530), (0.27, 0.525), (0.47, 0.490), (0.575, 0.320), (0.71, 0.150), (0.960, 0.042),
                (0.960, 0.014), (0.700, -0.040), (0.690, -0.345), (0, -0.400)]),
        (5.90, [(0, 0.620), (0.28, 0.600), (0.48, 0.530), (0.600, 0.340), (0.79, 0.150), (1.190, 0.048),
                (1.190, 0.016), (0.760, -0.040), (0.700, -0.350), (0, -0.395)]),
        (6.90, [(0, 0.730), (0.30, 0.700), (0.50, 0.580), (0.640, 0.360), (0.87, 0.160), (1.330, 0.060),
                (1.330, 0.000), (0.840, -0.060), (0.705, -0.350), (0, -0.395)]),
        (8.50, [(0, 0.665), (0.30, 0.640), (0.50, 0.540), (0.660, 0.340), (0.89, 0.170), (1.320, 0.100),
                (1.320, -0.060), (0.850, -0.100), (0.700, -0.350), (0, -0.400)]),
        (10.00, [(0, 0.660), (0.30, 0.630), (0.50, 0.520), (0.640, 0.330), (0.87, 0.160), (1.250, 0.070),
                 (1.250, -0.050), (0.850, -0.110), (0.660, -0.350), (0, -0.520)]),
        (11.00, [(0, 0.650), (0.30, 0.620), (0.50, 0.520), (0.620, 0.330), (0.81, 0.145), (1.050, 0.090),
                 (1.050, -0.090), (0.800, -0.140), (0.620, -0.380), (0, -0.600)]),
        (12.40, [(0, 0.630), (0.30, 0.600), (0.50, 0.500), (0.600, 0.320), (0.79, 0.130), (1.050, 0.090),
                 (1.050, -0.090), (0.780, -0.130), (0.580, -0.360), (0, -0.530)]),
        (13.45, round_sec(0.560, 0.0, 0.560, 0.520, 2.1, 2.1)),
    ]
    s_list = stations((0, 0.5, 5), (0.5, 2.5, 8), (2.5, 7.0, 16), (7.0, 12.4, 14), (12.4, 13.45, 5))
    A.add(section_loft(keys, s_list, S0, mat_fn=lambda s, j: MAT_BODY2 if s < 1.8 else MAT_BODY))

    # pitot boom
    A.add(revolve([(0.08, 0.040), (-0.05, 0.022), (-0.55, 0.012), (-0.64, 0.0)], S0, axis_z=-0.21, M=12,
                  mat_fn=lambda i, j: MAT_BODY2))

    # --- canopy: frameless bubble ------------------------------------------------------------------------
    can = [
        # s    w      h      zbase  n
        (2.45, 0.000, 0.000, 0.500, 2.0),
        (2.70, 0.300, 0.140, 0.520, 2.0),
        (3.10, 0.405, 0.360, 0.545, 2.0),
        (3.60, 0.440, 0.500, 0.565, 2.0),
        (4.20, 0.450, 0.555, 0.575, 2.0),
        (4.80, 0.440, 0.520, 0.585, 2.0),
        (5.40, 0.410, 0.420, 0.600, 2.05),
        (6.00, 0.340, 0.270, 0.630, 2.1),
        (6.45, 0.220, 0.120, 0.665, 2.1),
        (6.75, 0.000, 0.000, 0.690, 2.1),
    ]
    A.add(canopy(can, stations((2.45, 3.1, 6), (3.1, 6.0, 12), (6.0, 6.75, 5)), S0, M=32))
    A.add(frame_ring(can, 5.55, 0.07, S0))

    # --- ventral intake: wide "smile" mouth, upper lip ~0.25 m ahead of the lower lip --------------------
    def shear(z):
        return 0.25 * (-0.37 - z) / 0.63

    rows = [
        # s     hw     zt      zb      ntop nbot inset
        (12.30, 0.220, -0.400, -0.520, 4.0, 2.2, 0.0),
        (11.50, 0.420, -0.380, -0.640, 4.0, 2.3, 0.0),
        (10.50, 0.560, -0.370, -0.840, 4.5, 2.4, 0.0),
        (9.50, 0.630, -0.370, -0.940, 5.0, 2.5, 0.0),
        (8.00, 0.670, -0.370, -0.990, 5.0, 2.5, 0.0),
        (6.50, 0.690, -0.370, -1.000, 5.0, 2.5, 0.0),
        (5.20, 0.700, -0.370, -1.000, 5.0, 2.5, 0.0),
        (4.42, 0.700, -0.370, -1.000, 5.0, 2.5, 0.0),
        (4.36, 0.690, -0.370, -0.995, 5.0, 2.5, 0.022),
        (4.38, 0.680, -0.370, -0.990, 5.0, 2.5, 0.050),
        (4.52, 0.670, -0.370, -0.990, 5.0, 2.5, 0.068),
        (5.30, 0.650, -0.370, -0.980, 5.0, 2.5, 0.078),
        (5.80, 0.630, -0.370, -0.970, 5.0, 2.5, 0.085),
    ]
    A.add(duct(rows, 8, S0, M=44, shear=shear))

    # --- wing (40 deg LE, straight TE), starts inside the strake; outer band = team accent ---------------
    tan40 = math.tan(math.radians(40))
    y_tip = 4.42
    ys = [1.12, 1.30, 1.50, 1.8, 2.2, 2.6, 3.0, 3.4, 3.72, 3.78, 4.1, y_tip]
    wing_sts = []
    for y in ys:
        le = 6.86 + (y - 1.41) * tan40
        te = 10.70
        t = 0.044 - 0.006 * (y - 1.12) / (y_tip - 1.12)
        wing_sts.append(dict(span=y, le=le, te=te, t=t, p=0.36, off=0.02))
    acc0 = ys.index(3.78)
    A.add(lifting_surface(wing_sts, lambda span, s, h: P(span, s, h), n_chord=24,
                          mat_fn=lambda i, j: MAT_ACCENT if i >= acc0 else MAT_BODY, cap_root=True), mirror=True)

    # wingtip launch rail + AIM-9 on each side
    A.add(box(y_tip + 0.05, S0 - 9.66, 0.02, 0.10, 2.58, 0.075, mat=MAT_BODY2), mirror=True)
    mx, mz = y_tip + 0.17, 0.02
    A.add(revolve([(8.15, 0.0), (8.18, 0.040), (8.26, 0.060), (8.40, 0.064), (11.00, 0.064), (11.08, 0.055),
                   (11.10, 0.0)], S0, axis_x=mx, axis_z=mz, M=16, mat_fn=lambda i, j: MAT_WHITE), mirror=True)
    for k in range(4):
        ang = math.radians(45 + 90 * k)
        d = Vector((math.cos(ang), 0, math.sin(ang)))
        nrm = Vector((-math.sin(ang), 0, math.cos(ang)))

        def fin_xyz(span, s, h, d=d, nrm=nrm):
            return Vector((mx, S0 - s, mz)) + d * span + nrm * h
        A.add(lifting_surface([dict(span=0.04, le=10.60, te=11.08, t=0.06),
                               dict(span=0.26, le=10.90, te=11.08, t=0.06)],
                              fin_xyz, n_chord=6, mat_fn=lambda i, j: MAT_WHITE), mirror=True)
        A.add(lifting_surface([dict(span=0.04, le=8.50, te=8.86, t=0.06),
                               dict(span=0.16, le=8.68, te=8.86, t=0.06)],
                              fin_xyz, n_chord=6, mat_fn=lambda i, j: MAT_WHITE), mirror=True)

    # --- side booms (carry the tailerons, end in the split speedbrakes) ---------------------------------
    boom = [
        (12.00, 0.050, 0.00, 0.040, -0.040, 2.0, 2.0),
        (12.40, 0.150, 0.00, 0.095, -0.095, 3.0, 3.0),
        (13.90, 0.150, 0.00, 0.100, -0.100, 3.2, 3.2),
        (14.18, 0.130, 0.00, 0.085, -0.085, 3.0, 3.0),
    ]
    A.add(profile_body(boom, stations((12.0, 14.18, 10)), S0, M=20, x0=0.91), mirror=True)

    # --- all-moving horizontal tails (40 deg LE, 10 deg anhedral) ---------------------------------------
    an = math.tan(math.radians(10))
    ht = []
    for y in [0.95, 1.06, 1.5, 2.0, 2.45, 2.73]:
        le = 11.78 + max(0.0, y - 1.06) * tan40
        ht.append(dict(span=y, le=le, te=14.26, t=0.040, p=0.35, off=-max(0.0, y - 1.06) * an))
    A.add(lifting_surface(ht, lambda span, s, h: P(span, s, h), n_chord=16), mirror=True)

    # --- vertical fin with dorsal fairing; accent band near the top --------------------------------------
    tan47 = math.tan(math.radians(47))
    fz = [0.55, 0.75, 0.95, 1.15, 1.25, 1.7, 2.2, 2.45, 2.52, 2.88, 2.95, 3.25]
    fin = []
    for z in fz:
        if z <= 1.25:
            le = Pchip([0.55, 0.75, 0.95, 1.15, 1.25], [9.10, 9.95, 10.75, 11.30, 11.50])(z)
        else:
            le = 11.50 + (z - 1.25) * tan47
        te = 13.88 + max(0.0, z - 1.15) * (14.80 - 13.88) / (3.25 - 1.15)
        if z <= 1.15:
            t = 0.36 / (14.0 - le) * (1.0 if z < 1.0 else 0.8)
            p = 0.55
        else:
            t, p = 0.048 - 0.008 * (z - 1.15) / 2.1, 0.38
        fin.append(dict(span=z, le=le, te=te, t=t, p=p))
    b0, b1 = fz.index(2.52), fz.index(2.88)
    A.add(lifting_surface(fin, lambda span, s, h: P(h, s, span), n_chord=22,
                          mat_fn=lambda i, j: MAT_ACCENT if b0 <= i < b1 else MAT_BODY))

    # drag-chute housing at the fin root trailing edge (blunt box fairing)
    chute = [
        (10.90, 0.030, 0.80, 0.86, 0.70, 2.0, 2.0),
        (11.60, 0.110, 0.86, 1.06, 0.62, 2.4, 2.4),
        (12.30, 0.170, 0.90, 1.14, 0.60, 3.0, 3.0),
        (13.80, 0.175, 0.90, 1.15, 0.60, 3.0, 3.0),
        (14.02, 0.150, 0.90, 1.12, 0.62, 2.5, 2.5),
        (14.08, 0.080, 0.90, 1.05, 0.70, 2.0, 2.0),
    ]
    A.add(profile_body(chute, stations((10.9, 14.08, 14)), S0, M=24))

    # ventral fins (canted 15 deg outward)
    cant = math.radians(15)
    dv, nv = Vector((math.sin(cant), 0, -math.cos(cant))), Vector((math.cos(cant), 0, math.sin(cant)))

    def vf_xyz(span, s, h):
        return Vector((0.50, S0 - s, -0.50)) + dv * span + nv * h

    A.add(lifting_surface([dict(span=0.0, le=10.30, te=11.90, t=0.05), dict(span=0.40, le=10.55, te=11.88, t=0.05),
                           dict(span=0.72, le=10.80, te=11.86, t=0.05)], vf_xyz, n_chord=10), mirror=True)

    # --- nozzle (convergent petals, dark inside) ----------------------------------------------------------
    noz = [(13.30, 0.0), (13.31, 0.545), (13.55, 0.555), (13.90, 0.535), (14.20, 0.495), (14.44, 0.455),
           (14.46, 0.440), (14.44, 0.420), (14.30, 0.405), (14.10, 0.390), (14.05, 0.0)]

    def petals(s, phi):
        return 1.0 + (0.012 * math.cos(16 * phi) if s > 13.75 else 0.0)

    A.add(revolve(noz, S0, axis_z=-0.03, M=64, mat_fn=lambda i, j: MAT_METAL if i < 6 else MAT_DARK,
                  ripple=petals))

    me = A.finish(sharp_angle_deg=42)
    ob = finish_object(name, me, make_materials(airframe_hex, team), collection)
    ob["aircraft_type"] = "f16"
    ob["team"] = team
    return ob


# ----------------------------------------------------------------------------------------------------------
# A-4 Skyhawk (length 12.2 m, span 8.38 m). z = 0 is the (low) wing plane.
# ----------------------------------------------------------------------------------------------------------
def build_a4(name="A4", team="blue", collection=None, airframe_hex="#A5ABB1"):
    S0 = 6.2
    A = Assembler(name)

    def P(x, s, z):
        return Vector((x, S0 - s, z))

    keys = [
        (0.00, point_sec(-0.10)),
        (0.15, round_sec(0.070, -0.100, 0.065, 0.065)),
        (0.50, round_sec(0.190, -0.100, 0.210, 0.220)),
        (1.00, round_sec(0.285, -0.070, 0.330, 0.340)),
        (1.50, round_sec(0.380, -0.020, 0.440, 0.430, 2.1, 2.1)),
        (2.10, round_sec(0.475, 0.060, 0.530, 0.520, 2.2, 2.3)),
        #        U0           U1            U2            U3            U4            ET            EB
        #        L1            L2            L3
        (3.00, [(0, 0.780), (0.25, 0.770), (0.42, 0.720), (0.52, 0.580), (0.56, 0.400), (0.575, 0.150),
                (0.575, 0.110), (0.555, -0.150), (0.430, -0.420), (0, -0.500)]),
        (4.00, [(0, 1.180), (0.22, 1.150), (0.40, 1.060), (0.55, 0.920), (0.60, 0.650), (0.610, 0.300),
                (0.610, 0.260), (0.585, -0.100), (0.450, -0.420), (0, -0.500)]),
        (5.00, [(0, 1.495), (0.26, 1.445), (0.42, 1.320), (0.55, 1.150), (0.62, 0.850), (0.630, 0.400),
                (0.630, 0.360), (0.600, -0.100), (0.460, -0.420), (0, -0.490)]),
        (6.50, [(0, 1.595), (0.27, 1.545), (0.43, 1.420), (0.56, 1.200), (0.63, 0.880), (0.635, 0.400),
                (0.635, 0.360), (0.600, -0.100), (0.460, -0.400), (0, -0.470)]),
        (7.80, [(0, 1.530), (0.26, 1.480), (0.42, 1.360), (0.55, 1.180), (0.62, 0.880), (0.630, 0.450),
                (0.630, 0.410), (0.590, 0.000), (0.450, -0.250), (0, -0.320)]),
        (8.60, [(0, 1.420), (0.22, 1.390), (0.38, 1.300), (0.52, 1.160), (0.59, 0.900), (0.600, 0.500),
                (0.600, 0.460), (0.560, 0.080), (0.420, -0.110), (0, -0.140)]),
        (10.00, [(0, 1.240), (0.20, 1.220), (0.34, 1.160), (0.44, 1.050), (0.50, 0.850), (0.505, 0.620),
                 (0.505, 0.580), (0.470, 0.280), (0.340, 0.100), (0, 0.060)]),
        (11.00, [(0, 1.100), (0.17, 1.080), (0.28, 1.030), (0.35, 0.950), (0.39, 0.820), (0.400, 0.660),
                 (0.400, 0.620), (0.380, 0.420), (0.270, 0.270), (0, 0.230)]),
        (11.90, [(0, 0.960), (0.14, 0.940), (0.22, 0.890), (0.27, 0.815), (0.29, 0.740), (0.295, 0.680),
                 (0.295, 0.660), (0.280, 0.550), (0.200, 0.440), (0, 0.400)]),
    ]
    s_list = stations((0, 0.5, 5), (0.5, 2.1, 7), (2.1, 6.5, 16), (6.5, 11.9, 16))
    A.add(section_loft(keys, s_list, S0, mat_fn=lambda s, j: MAT_BODY2 if s < 0.62 else MAT_BODY))

    # canopy (framed: windscreen frame + rear bow)
    can = [
        (2.15, 0.000, 0.000, 0.600, 2.2),
        (2.35, 0.280, 0.120, 0.630, 2.2),
        (2.67, 0.400, 0.330, 0.670, 2.2),
        (2.95, 0.430, 0.430, 0.730, 2.2),
        (3.40, 0.440, 0.440, 0.830, 2.3),
        (3.75, 0.430, 0.400, 0.900, 2.3),
        (4.05, 0.400, 0.300, 0.970, 2.3),
        (4.30, 0.300, 0.180, 1.030, 2.3),
        (4.50, 0.000, 0.000, 1.100, 2.3),
    ]
    A.add(canopy(can, stations((2.15, 2.67, 5), (2.67, 4.05, 10), (4.05, 4.5, 4)), S0, M=30))
    A.add(frame_ring(can, 2.70, 0.06, S0))
    A.add(frame_ring(can, 3.98, 0.07, S0))

    # D-shaped side intakes just aft of the canopy, high on the fuselage side
    x_side = Pchip([3.6, 4.0, 5.0, 6.5, 8.0], [0.57, 0.60, 0.625, 0.63, 0.62])

    def shear(z):  # mouth raked: top slightly ahead
        return 0.10 * (1.22 - z) / 0.97

    rows = [
        # s     prot   zt     zb     n    inset
        (6.82, -0.020, 0.850, 0.520, 2.0, 0.0),  # end cap inside the fuselage
        (6.66, 0.010, 0.910, 0.465, 2.0, 0.0),
        (6.45, 0.035, 0.965, 0.425, 2.0, 0.0),
        (6.16, 0.085, 1.025, 0.380, 2.1, 0.0),
        (5.80, 0.170, 1.100, 0.325, 2.1, 0.0),
        (5.40, 0.250, 1.155, 0.275, 2.2, 0.0),
        (5.00, 0.318, 1.190, 0.250, 2.2, 0.0),
        (4.55, 0.338, 1.213, 0.248, 2.2, 0.0),
        (4.05, 0.340, 1.220, 0.250, 2.2, 0.0),
        (4.00, 0.335, 1.215, 0.255, 2.2, 0.025),
        (4.02, 0.330, 1.210, 0.260, 2.2, 0.055),
        (4.20, 0.325, 1.200, 0.265, 2.2, 0.075),
        (5.00, 0.312, 1.180, 0.280, 2.2, 0.090),
    ]
    A.add(side_intake(rows, 9, S0, x_side, shear=shear), mirror=True)

    # low delta wing: 40 deg LE, straight TE at s = 8.45, rounded tips; outer band = team accent
    tan40 = math.tan(math.radians(40))
    ys = [0.45, 0.62, 0.94, 1.4, 1.9, 2.4, 2.9, 3.30, 3.36, 3.7, 3.92, 4.03, 4.09, 4.12]
    wing = []
    for y in ys:
        le = 4.55 + (y - 0.94) * tan40
        te = 8.45
        t = 0.068 - 0.020 * (y / 4.12)
        if y > 3.92:  # rounded tip
            k = (y - 3.92) / 0.20
            le = 4.55 + (3.92 - 0.94) * tan40 + 0.55 * (1 - math.sqrt(max(0.0, 1 - k * k)))
            te = 8.45 - 0.05 * k
            t *= (1.0 - 0.55 * k * k)
        wing.append(dict(span=y, le=le, te=te, t=t, p=0.33, off=0.0))
    acc0 = ys.index(3.36)
    A.add(lifting_surface(wing, lambda span, s, h: P(span, s, h), n_chord=22,
                          mat_fn=lambda i, j: MAT_ACCENT if i >= acc0 else MAT_BODY), mirror=True)

    # The bottom section is buried in the tailcone. The heel sweeps aft from the
    # tailpipe crown to meet the nearly vertical trailing edge of the rudder.
    fin_outline = [  # z, leading station, trailing station, thickness ratio
        (0.78, 8.08, 12.08, 0.060), (0.94, 8.09, 12.22, 0.058),
        (1.10, 8.18, 12.32, 0.055), (1.30, 8.45, 12.42, 0.051),
        (1.50, 8.78, 12.43, 0.047), (1.62, 9.05, 12.43, 0.046),
        (2.00, 9.57, 12.44, 0.046), (2.50, 10.26, 12.47, 0.046),
        (3.00, 10.95, 12.50, 0.046), (3.48, 11.61, 12.53, 0.046),
        (3.60, 11.82, 12.53, 0.039), (3.68, 12.02, 12.53, 0.035),
    ]
    fle, fte, ft = table(fin_outline)
    fz = sorted({row[0] for row in fin_outline} | {2.82, 2.88, 3.24, 3.30})
    fin = [dict(span=z, le=fle(z), te=fte(z), t=ft(z), p=0.40) for z in fz]
    f0, f1 = fz.index(2.88), fz.index(3.24)
    A.add(lifting_surface(fin, lambda span, s, h: P(h, s, span), n_chord=22,
                          mat_fn=lambda i, j: MAT_ACCENT if f0 <= i < f1 else MAT_BODY))
    # rudder stiffener ribs (the A-4's characteristic external ribs)
    for k in range(8):
        zr = 2.05 + k * 0.19
        A.add(box(0.0, S0 - (fte(zr) - 0.26), zr, 0.075, 0.42, 0.025, mat=MAT_BODY))

    # A continuous tailplane section passes through the fin at its mounting height.
    tan44 = math.tan(math.radians(43.7))
    hs = []
    for x in (-1.82, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 1.82):
        le = 10.40 + max(0.0, abs(x) - 0.5) * tan44
        hs.append(dict(span=x, le=le, te=12.20, t=0.048 if abs(x) < 1.6 else 0.035, p=0.35, off=1.30))
    A.add(lifting_surface(hs, P, n_chord=14))

    # tailpipe
    pipe = [(11.75, 0.0), (11.76, 0.290), (12.00, 0.280), (12.26, 0.262), (12.28, 0.245), (12.22, 0.228),
            (12.05, 0.218), (12.00, 0.0)]
    A.add(revolve(pipe, S0, axis_z=0.675, M=40, mat_fn=lambda i, j: MAT_METAL if i < 4 else MAT_DARK))

    # in-flight refuelling probe on the starboard nose side
    A.add(revolve([(3.80, 0.0), (3.78, 0.070), (3.30, 0.075), (2.90, 0.058), (-0.31, 0.052), (-0.33, 0.070),
                   (-0.52, 0.070), (-0.58, 0.040), (-0.60, 0.0)], S0, axis_x=0.52, axis_z=-0.08, M=14,
                  mat_fn=lambda i, j: MAT_BODY2))
    # pitot
    A.add(revolve([(0.06, 0.025), (-0.30, 0.012), (-0.34, 0.0)], S0, axis_z=-0.10, M=10,
                  mat_fn=lambda i, j: MAT_BODY2))

    me = A.finish(sharp_angle_deg=42)
    ob = finish_object(name, me, make_materials(airframe_hex, team), collection)
    ob["aircraft_type"] = "a4"
    ob["team"] = team
    return ob


BUILDERS = {"f16": build_f16, "a4": build_a4}
