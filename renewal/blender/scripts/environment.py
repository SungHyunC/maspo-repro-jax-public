"""Battle environment: physical sky, hazy ocean with a faint arena grid, translucent altitude-limit sheets, sun.

Scene scale: 1 Blender unit = 1 m, world frame = replay frame (x east, y north, z altitude MSL).
The battle arena is the HHMARL map: radius 40 km around (0, 0); altitude band 2.5-10 km.
"""
import math

import bpy
from mathutils import Vector

import scene_utils as su

ARENA_RADIUS = 40000.0
FLOOR_M, CEILING_M = 2500.0, 10000.0


def _hex(h):
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(((v + 0.055) / 1.055) ** 2.4 if v > 0.04045 else v / 12.92 for v in c)


# ----------------------------------------------------------------------------------------------------------
def setup_world(sun_elev=30.0, sun_az=215.0, strength=0.075, altitude=6000.0, air=1.0, aerosol=1.2, ozone=1.0):
    """Physical (multiple-scattering) sky without the sun disc; the Sun lamp provides direct light."""
    w = bpy.data.worlds.new("Sky")
    bpy.context.scene.world = w
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.name = "SKY"
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_disc = False
    sky.sun_elevation = math.radians(sun_elev)
    sky.sun_rotation = math.radians(sun_az)
    sky.altitude = altitude
    sky.air_density = air
    sky.aerosol_density = aerosol
    sky.ozone_density = ozone
    bg.inputs["Strength"].default_value = strength
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    w["sky_strength"] = strength
    return w


LOOKS = {
    # stylised deep-blue sky, dark sea: data overlays (trails, cones, flashes) pop; default for replays
    "cool": dict(stops=[(-90, "#0B1A2B"), (-20, "#1B3550"), (-0.6, "#A9C6DE"), (0.0, "#A9C6DE"), (2.5, "#8DB3D6"),
                        (10, "#4F84BC"), (30, "#245891"), (90, "#0E2D57")],
                 glow="#FFE2B8", glow_strength=0.9, sea="#0B2236", haze_km=210.0, sky_scale=1.0, sun=4.6,
                 grid=0.24),
    # brighter daylight variant of the same palette (stills, turntable backgrounds)
    "day": dict(stops=[(-90, "#26415C"), (-20, "#4D6F90"), (-0.6, "#DCE8F2"), (0.0, "#DCE8F2"), (2.5, "#C3D8EA"),
                       (10, "#8FB6DD"), (30, "#5B8FC9"), (90, "#2F65A6")],
                glow="#FFF1DC", glow_strength=0.8, sea="#123A57", haze_km=170.0, sky_scale=1.0, sun=5.0,
                grid=0.18),
}


def setup_world_gradient(look="cool", sun_elev=30.0, sun_az=215.0):
    """Art-directed sky: colour stops by elevation of the view ray + soft glow around the sun direction."""
    L = LOOKS[look]
    w = bpy.data.worlds.new("SkyGradient")
    bpy.context.scene.world = w
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = L["sky_scale"]
    sky_rgb = _gradient_nodes(nt, L, view_vector=None)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    el, az = math.radians(sun_elev), math.radians(sun_az)
    sdir = (math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el))
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    dot.inputs[1].default_value = sdir
    nt.links.new(tc.outputs["Generated"], dot.inputs[0])
    g1 = _math(nt, "POWER", _math(nt, "MAXIMUM", dot.outputs["Value"], 0.0), 24.0)
    g2 = _math(nt, "POWER", _math(nt, "MAXIMUM", dot.outputs["Value"], 0.0), 4.0)
    glow = _math(nt, "MULTIPLY", _math(nt, "ADD", _math(nt, "MULTIPLY", g1, 0.8), _math(nt, "MULTIPLY", g2, 0.25)),
                 L["glow_strength"])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "ADD"
    mix.inputs["B"].default_value = (*_hex(L["glow"]), 1)
    nt.links.new(glow, mix.inputs["Factor"])
    nt.links.new(sky_rgb, mix.inputs["A"])
    nt.links.new(mix.outputs["Result"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    w["look"] = look
    return w


def _gradient_nodes(nt, L, view_vector=None):
    """Colour ramp over the elevation (deg) of a direction (view_vector socket, or the world's Generated coords)."""
    if view_vector is None:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        view_vector = tc.outputs["Generated"]
    nrm = nt.nodes.new("ShaderNodeVectorMath")
    nrm.operation = "NORMALIZE"
    nt.links.new(view_vector, nrm.inputs[0])
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(nrm.outputs[0], sep.inputs[0])
    elev = _math(nt, "MULTIPLY", _math(nt, "ARCSINE", sep.outputs["Z"]), 180.0 / math.pi)
    pos = _math(nt, "DIVIDE", _math(nt, "ADD", elev, 90.0), 180.0)
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "LINEAR"
    stops = L["stops"]
    els = ramp.color_ramp.elements
    while len(els) < len(stops):
        els.new(0.5)
    for e, (deg, hx) in zip(els, stops):
        e.position = (deg + 90.0) / 180.0
        e.color = (*_hex(hx), 1)
    nt.links.new(pos, ramp.inputs["Fac"])
    return ramp.outputs["Color"]


def add_sun(sun_elev=30.0, sun_az=215.0, strength=4.2):
    return su.add_sun("Sun", elevation=sun_elev, azimuth=sun_az, strength=strength, angle=0.5,
                      color=(1.0, 0.965, 0.92))


# ----------------------------------------------------------------------------------------------------------
def _sky_node_copy(nt, sun_elev, sun_az, altitude, air=1.0, aerosol=1.2, ozone=1.0):
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_disc = False
    sky.sun_elevation = math.radians(sun_elev)
    sky.sun_rotation = math.radians(sun_az)
    sky.altitude = altitude
    sky.air_density = air
    sky.aerosol_density = aerosol
    sky.ozone_density = ozone
    return sky


def _math(nt, op, a=None, b=None, loc=(0, 0), clamp=False):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp
    n.location = loc
    for i, v in enumerate((a, b)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            n.inputs[i].default_value = v
        else:
            nt.links.new(v, n.inputs[i])
    return n.outputs[0]


def _grid_mask(nt, coord_x, coord_y, period, halfwidth):
    """Anti-alias-friendly line mask: 1 on lines x = k*period or y = k*period."""
    out = []
    for c in (coord_x, coord_y):
        q = _math(nt, "DIVIDE", c, period)
        fr = _math(nt, "FRACT", _math(nt, "ADD", q, 0.5))
        d = _math(nt, "MULTIPLY", _math(nt, "ABSOLUTE", _math(nt, "SUBTRACT", fr, 0.5)), period)  # metres
        m = _math(nt, "SUBTRACT", 1.0, _math(nt, "DIVIDE", d, halfwidth), clamp=True)
        out.append(m)
    return _math(nt, "MAXIMUM", out[0], out[1])


def make_ocean(sun_elev=30.0, sun_az=215.0, altitude=6000.0, sky_strength=0.075, size=3000e3, haze_km=95.0,
               grid=True, grid_strength=0.20, color="#12304A", look=None):
    """Ocean plane at z = 0 with aerial perspective toward the sky colour and a faint 1/5 km arena grid."""
    me = bpy.data.meshes.new("Ocean")
    h = size / 2
    me.from_pydata([(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)], [], [(0, 1, 2, 3)])
    ob = bpy.data.objects.new("Ocean", me)
    bpy.context.scene.collection.objects.link(ob)
    mat = bpy.data.materials.new("OceanMat")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (1400, 0)
    # stylised sea: mostly diffuse (no grazing-angle Fresnel wash-out) + a light glossy layer for the sun glint
    dif = nt.nodes.new("ShaderNodeBsdfDiffuse")
    glo = nt.nodes.new("ShaderNodeBsdfAnisotropic") if False else nt.nodes.new("ShaderNodeBsdfGlossy")
    glo.inputs["Roughness"].default_value = 0.18
    glo.inputs["Color"].default_value = (0.55, 0.6, 0.65, 1)
    sea = nt.nodes.new("ShaderNodeMixShader")
    sea.inputs["Fac"].default_value = 0.10
    nt.links.new(dif.outputs[0], sea.inputs[1])
    nt.links.new(glo.outputs[0], sea.inputs[2])
    base = _hex(color)

    class _B:  # adapter so the code below can keep using bsdf.inputs["Base Color"] / bsdf.outputs["BSDF"]
        inputs = {"Base Color": dif.inputs["Color"]}
        outputs = {"BSDF": sea.outputs[0]}
    bsdf = _B()
    dif.inputs["Color"].default_value = (*base, 1)
    # subtle large-scale colour variation (currents / cloud shadows), keeps the sea from looking like plastic
    coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.00004
    noise.inputs["Detail"].default_value = 4.0
    nt.links.new(coord.outputs["Object"], noise.inputs["Vector"])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = (*[c * 0.75 for c in base], 1)
    mix.inputs["B"].default_value = (*[min(1.0, c * 1.25) for c in base], 1)
    nt.links.new(noise.outputs["Fac"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    # camera distance
    cam = nt.nodes.new("ShaderNodeCameraData")
    dist = cam.outputs["View Distance"]
    # haze factor 1 - exp(-d / D)
    dk = _math(nt, "DIVIDE", dist, haze_km * 1000.0)
    fog = _math(nt, "SUBTRACT", 1.0, _math(nt, "EXPONENT", _math(nt, "MULTIPLY", _math(nt, "MULTIPLY", dk, dk), -1.0)),
                clamp=True)
    # haze colour = sky colour just above the horizon in the viewing azimuth
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    vm = nt.nodes.new("ShaderNodeVectorMath")
    vm.operation = "MULTIPLY"
    vm.inputs[1].default_value = (-1.0, -1.0, 0.0)
    nt.links.new(geo.outputs["Incoming"], vm.inputs[0])
    va = nt.nodes.new("ShaderNodeVectorMath")
    va.operation = "ADD"
    va.inputs[1].default_value = (0.0, 0.0, 0.0)
    nt.links.new(vm.outputs[0], va.inputs[0])
    vn = nt.nodes.new("ShaderNodeVectorMath")
    vn.operation = "NORMALIZE"
    nt.links.new(va.outputs[0], vn.inputs[0])
    # tilt a little above the horizon (z = 0.03 after normalising the horizontal part)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(vn.outputs[0], sep.inputs[0])
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(sep.outputs["X"], comb.inputs["X"])
    nt.links.new(sep.outputs["Y"], comb.inputs["Y"])
    comb.inputs["Z"].default_value = 0.035
    haze = nt.nodes.new("ShaderNodeEmission")
    if look:
        haze.inputs["Strength"].default_value = LOOKS[look]["sky_scale"]
        comb.inputs["Z"].default_value = 0.004
        nt.links.new(_gradient_nodes(nt, LOOKS[look], view_vector=comb.outputs[0]), haze.inputs["Color"])
    else:
        sky = _sky_node_copy(nt, sun_elev, sun_az, altitude)
        nt.links.new(comb.outputs[0], sky.inputs["Vector"])
        haze.inputs["Strength"].default_value = sky_strength
        nt.links.new(sky.outputs["Color"], haze.inputs["Color"])
    mixs = nt.nodes.new("ShaderNodeMixShader")
    mixs.location = (1100, 0)
    nt.links.new(fog, mixs.inputs["Fac"])
    surf = bsdf.outputs["BSDF"]
    if grid:
        wpos = nt.nodes.new("ShaderNodeNewGeometry")
        sepw = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(wpos.outputs["Position"], sepw.inputs[0])
        # line half-width grows with distance (~1 px) so lines neither vanish nor alias
        hw_minor = _math(nt, "MAXIMUM", 5.0, _math(nt, "MULTIPLY", dist, 0.0011))
        hw_major = _math(nt, "MAXIMUM", 9.0, _math(nt, "MULTIPLY", dist, 0.0016))
        minor = _grid_mask(nt, sepw.outputs["X"], sepw.outputs["Y"], 1000.0, hw_minor)
        major = _grid_mask(nt, sepw.outputs["X"], sepw.outputs["Y"], 5000.0, hw_major)
        g = _math(nt, "MAXIMUM", _math(nt, "MULTIPLY", minor, 0.22), major)
        # arena boundary circle r = 40 km and fade outside of it
        rx = _math(nt, "MULTIPLY", sepw.outputs["X"], sepw.outputs["X"])
        ry = _math(nt, "MULTIPLY", sepw.outputs["Y"], sepw.outputs["Y"])
        r = _math(nt, "SQRT", _math(nt, "ADD", rx, ry))
        inside = _math(nt, "SUBTRACT", 1.0, _math(nt, "DIVIDE", _math(nt, "SUBTRACT", r, ARENA_RADIUS), 6000.0),
                       clamp=True)
        hw_ring = _math(nt, "MAXIMUM", 40.0, _math(nt, "MULTIPLY", dist, 0.0022))
        ring = _math(nt, "SUBTRACT", 1.0, _math(nt, "DIVIDE", _math(nt, "ABSOLUTE",
                                                                     _math(nt, "SUBTRACT", r, ARENA_RADIUS)),
                                                  hw_ring), clamp=True)
        g = _math(nt, "MAXIMUM", _math(nt, "MULTIPLY", g, inside), _math(nt, "MULTIPLY", ring, 1.4))
        # fade grid with distance (keeps the horizon clean)
        gfade = _math(nt, "EXPONENT", _math(nt, "DIVIDE", dist, -38000.0))
        g = _math(nt, "MULTIPLY", _math(nt, "MULTIPLY", g, gfade), grid_strength)
        gem = nt.nodes.new("ShaderNodeEmission")
        gem.inputs["Color"].default_value = (0.55, 0.78, 1.0, 1)
        nt.links.new(g, gem.inputs["Strength"])
        add = nt.nodes.new("ShaderNodeAddShader")
        nt.links.new(bsdf.outputs["BSDF"], add.inputs[0])
        nt.links.new(gem.outputs["Emission"], add.inputs[1])
        surf = add.outputs[0]
    nt.links.new(surf, mixs.inputs[1])
    nt.links.new(haze.outputs["Emission"], mixs.inputs[2])
    nt.links.new(mixs.outputs["Shader"], out.inputs["Surface"])
    me.materials.append(mat)
    ob.visible_shadow = False
    return ob


# ----------------------------------------------------------------------------------------------------------
def make_limit_sheet(name, z, radius=ARENA_RADIUS, color="#F59E0B", alpha=0.03, line_alpha=0.10,
                     grid_period=10000.0, segments=160, sort_bias=0.0):
    """Translucent altitude-limit disc (arena-sized) with grid lines and a soft rim; unlit (emission).
    sort_bias shifts the object origin along z (geometry unchanged) to steer EEVEE's blend sorting."""
    verts = [(0.0, 0.0, -sort_bias)]
    for k in range(segments):
        a = 2 * math.pi * k / segments
        verts.append((radius * 1.04 * math.cos(a), radius * 1.04 * math.sin(a), -sort_bias))
    faces = [(0, 1 + k, 1 + (k + 1) % segments) for k in range(segments)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = (0, 0, z + sort_bias)
    mat = bpy.data.materials.new(name + "Mat")
    mat.surface_render_method = "BLENDED"
    mat.use_backface_culling = False
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geo.outputs["Position"], sep.inputs[0])
    cam = nt.nodes.new("ShaderNodeCameraData")
    dist = cam.outputs["View Distance"]
    hw = _math(nt, "MAXIMUM", 5.0, _math(nt, "MULTIPLY", dist, 0.0010))
    lines = _grid_mask(nt, sep.outputs["X"], sep.outputs["Y"], grid_period, hw)
    rx = _math(nt, "MULTIPLY", sep.outputs["X"], sep.outputs["X"])
    ry = _math(nt, "MULTIPLY", sep.outputs["Y"], sep.outputs["Y"])
    r = _math(nt, "SQRT", _math(nt, "ADD", rx, ry))
    # soft disc edge + brighter rim line at the arena radius
    inside = _math(nt, "SUBTRACT", 1.0, _math(nt, "DIVIDE", _math(nt, "SUBTRACT", r, radius * 0.94),
                                              radius * 0.06), clamp=True)
    hwr = _math(nt, "MAXIMUM", 12.0, _math(nt, "MULTIPLY", dist, 0.0020))
    rim = _math(nt, "SUBTRACT", 1.0, _math(nt, "DIVIDE", _math(nt, "ABSOLUTE", _math(nt, "SUBTRACT", r, radius)),
                                           hwr), clamp=True)
    a = _math(nt, "ADD", alpha, _math(nt, "MULTIPLY", lines, line_alpha)) if line_alpha > 0 else alpha
    a = _math(nt, "MAXIMUM", _math(nt, "MULTIPLY", a, inside), _math(nt, "MULTIPLY", rim, 0.32))
    a = _math(nt, "MINIMUM", a, 1.0)
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*_hex(color), 1)
    em.inputs["Strength"].default_value = 1.0
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(a, mix.inputs["Fac"])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    me.materials.append(mat)
    ob.visible_shadow = False
    ob["limit_sheet"] = True
    return ob


# ----------------------------------------------------------------------------------------------------------
def build(sun_elev=30.0, sun_az=215.0, sky_strength=0.075, cam_altitude=6000.0, sheets=("floor", "ceiling"),
          grid=True, sheet_alpha=0.012, sheet_line_alpha=0.20, look="cool", sheet_grid_period=5000.0,
          ocean_grid_scale=1.0):
    """look = 'cool' | 'day' (art-directed gradient skies) | 'physical' (multiple-scattering sky)."""
    if look in LOOKS:
        L = LOOKS[look]
        setup_world_gradient(look, sun_elev, sun_az)
        sun = add_sun(sun_elev, sun_az, strength=L["sun"])
        ocean = make_ocean(sun_elev, sun_az, grid=grid, grid_strength=L["grid"] * ocean_grid_scale, color=L["sea"],
                           haze_km=L["haze_km"], look=look)
    else:
        setup_world(sun_elev, sun_az, sky_strength, altitude=cam_altitude)
        sun = add_sun(sun_elev, sun_az)
        ocean = make_ocean(sun_elev, sun_az, altitude=cam_altitude, sky_strength=sky_strength, grid=grid)
    objs = {"sun": sun, "ocean": ocean}
    # origins pushed far away so EEVEE draws the sheets before (behind) trails/cones between them
    if "floor" in sheets:
        objs["floor"] = make_limit_sheet("FloorSheet", FLOOR_M, alpha=sheet_alpha, line_alpha=sheet_line_alpha,
                                         grid_period=sheet_grid_period, sort_bias=-2.0e6)
    if "ceiling" in sheets:
        objs["ceiling"] = make_limit_sheet("CeilingSheet", CEILING_M, alpha=sheet_alpha * 0.8,
                                           line_alpha=sheet_line_alpha * 0.8, color="#F59E0B", grid_period=sheet_grid_period,
                                           sort_bias=2.0e6)
    return objs
