"""Build the procedural aircraft and save them: models/<key>.blend, <key>.glb (blue accent), <key>_red.glb.

blender -b --factory-startup -P build_models.py -- [--out DIR] [--only f16|a4]

glTF frame: the exporter's default +Y-up conversion maps Blender (x, y, z) -> glTF (x, z, -y), so the nose (+Y in
Blender) points to -Z in three.js, right wing +X, canopy +Y. This matches the replay convention for three.js
positions (x, z, -y) (R/replays/README.md): apply the same heading/pitch/roll rotation after converting frames.
GLB materials are flattened to constant PBR factors (glTF cannot carry the procedural noise); the accent material
is named "team_accent" so three.js can recolour it.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402

import aircraft  # noqa: E402
import scene_utils as su  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=su.MODELS_DIR)
ap.add_argument("--only", default=None)
ap.add_argument("--glb-only", action="store_true", help="re-export GLBs from the saved .blend files")
a = ap.parse_args(su.script_args())
a.out = os.path.abspath(a.out)
os.makedirs(a.out, exist_ok=True)


def flat_material(src, name=None):
    """Constant-factor copy of a Principled material for glTF."""
    bsdf_src = next((n for n in src.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    m = bpy.data.materials.new(name or ("gltf_" + src.name))
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(b.outputs[0], out.inputs[0])
    if bsdf_src is not None:
        for k in ("Metallic", "Roughness", "Emission Strength", "Coat Weight", "Coat Roughness"):
            inp = bsdf_src.inputs[k]
            b.inputs[k].default_value = inp.default_value
        b.inputs["Emission Color"].default_value = bsdf_src.inputs["Emission Color"].default_value
    b.inputs["Base Color"].default_value = tuple(src.diffuse_color)
    return m


def export_glbs(ob, key):
    """Two GLBs (blue / red accent) with constant-factor materials; slot materials are swapped in place
    (clearing a mesh's material list would reset every face's material index to 0)."""
    for team in ("blue", "red"):
        exp = ob.copy()
        exp.data = ob.data.copy()
        bpy.context.scene.collection.objects.link(exp)
        mats = []
        for i, slot in enumerate(ob.material_slots):
            src = aircraft.accent_material(team) if i == aircraft.MAT_ACCENT else slot.material
            nm = "team_accent" if i == aircraft.MAT_ACCENT else "mat_" + aircraft.SLOT_NAMES[i]
            mats.append(flat_material(src, nm))
        for i, m in enumerate(mats):
            exp.data.materials[i] = m
            exp.material_slots[i].link = "DATA"
        bpy.ops.object.select_all(action="DESELECT")
        exp.select_set(True)
        bpy.context.view_layer.objects.active = exp
        glb = os.path.join(a.out, f"{key}.glb" if team == "blue" else f"{key}_red.glb")
        bpy.ops.export_scene.gltf(filepath=glb, export_format="GLB", use_selection=True, export_apply=True,
                                  export_yup=True, export_materials="EXPORT", export_extras=True)
        print(f"[models] wrote {glb}")
        tmp_mesh = exp.data
        bpy.data.objects.remove(exp)
        bpy.data.meshes.remove(tmp_mesh)
        for m in mats:
            bpy.data.materials.remove(m)


for key, builder in aircraft.BUILDERS.items():
    if a.only and key != a.only:
        continue
    name = {"f16": "F16", "a4": "A4"}[key]
    blend = os.path.join(a.out, f"{key}.blend")
    if a.glb_only:
        bpy.ops.wm.open_mainfile(filepath=blend)
        export_glbs(bpy.data.objects[name], key)
        continue
    su.reset_scene()
    ob = builder(name=name, team="blue")
    red = aircraft.accent_material("red")
    red.use_fake_user = True
    me = ob.data
    tris = sum(len(p.vertices) - 2 for p in me.polygons)
    ob["triangles"] = tris
    ob["source"] = "procedural (scripts/aircraft.py), frame +Y nose / +X right / +Z up, metres"
    bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True)
    print(f"[models] {key}: {len(me.vertices)} verts, {tris} tris, dims {tuple(round(d, 2) for d in ob.dimensions)}"
          f" -> {blend}")
    export_glbs(ob, key)
print("[models] done")
