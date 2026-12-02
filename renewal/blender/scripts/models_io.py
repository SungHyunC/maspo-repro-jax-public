"""Load the frozen aircraft models (models/f16.blend, models/a4.blend) or build them procedurally.

Renderers call load_master(key) once per airframe and instance its mesh for every aircraft, so all renders use
the same model version. MASPO_MODELS_DIR overrides the models folder (used for tests).
"""
import os

import bpy

import scene_utils as su

NAMES = {"f16": "F16", "a4": "A4"}


def models_dir():
    return os.environ.get("MASPO_MODELS_DIR", su.MODELS_DIR)


def load_master(key, hide=True):
    key = key.lower()
    path = os.path.join(models_dir(), f"{key}.blend")
    ob = None
    if os.path.exists(path):
        with bpy.data.libraries.load(path, link=False) as (src, dst):
            dst.objects = [n for n in src.objects if n == NAMES[key]]
            dst.materials = [n for n in src.materials if n.startswith("team_accent_")]
        if dst.objects:
            ob = dst.objects[0]
            bpy.context.scene.collection.objects.link(ob)
            ob.name = f"_master_{key}"
            print(f"[models] loaded {path}")
    if ob is None:
        import aircraft
        ob = aircraft.BUILDERS[key](name=f"_master_{key}")
        print(f"[models] built {key} procedurally (no {path})")
    ob.location = (0, 0, 0)
    ob.rotation_euler = (0, 0, 0)
    if hide:
        ob.hide_render = True
        ob.hide_viewport = True
    return ob


def instance(master, name, team, collection=None):
    """Linked duplicate sharing the master's mesh; team colour via object-level accent slot."""
    import aircraft
    ob = bpy.data.objects.new(name, master.data)
    (collection or bpy.context.scene.collection).objects.link(ob)
    for m in master.modifiers:
        if m.type == "WEIGHTED_NORMAL":
            mod = ob.modifiers.new(m.name, "WEIGHTED_NORMAL")
            mod.keep_sharp, mod.mode, mod.weight = m.keep_sharp, m.mode, m.weight
    aircraft.set_team(ob, team)
    ob.hide_render = False
    ob.hide_viewport = False
    return ob
