"""Shared helpers: scene reset, render settings, studio lighting, cameras, ffmpeg encoding."""
import math
import os
import shutil
import subprocess
import sys

import bpy
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
BLENDER_DIR = os.path.dirname(HERE)
R_DIR = os.path.dirname(BLENDER_DIR)
MODELS_DIR = os.path.join(BLENDER_DIR, "models")
RENDERS_DIR = os.path.join(BLENDER_DIR, "renders")


def script_args():
    """Arguments after '--' on the blender command line."""
    argv = sys.argv
    return argv[argv.index("--") + 1:] if "--" in argv else []


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = "METRIC"
    return sc


def setup_render(engine="EEVEE", res=(1920, 1080), samples=64, transparent=False, percentage=100,
                 cycles_device="OPTIX", view="AgX", look="AgX - Medium High Contrast", exposure=0.0):
    sc = bpy.context.scene
    r = sc.render
    r.resolution_x, r.resolution_y = res
    r.resolution_percentage = percentage
    r.film_transparent = transparent
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGBA" if transparent else "RGB"
    r.image_settings.color_depth = "8"
    if engine.upper() == "CYCLES":
        r.engine = "CYCLES"
        cyc = sc.cycles
        ok = enable_gpu(cycles_device)
        cyc.device = "GPU" if ok else "CPU"
        cyc.samples = samples
        cyc.use_denoising = True
        cyc.denoiser = "OPTIX" if (ok and cycles_device == "OPTIX") else "OPENIMAGEDENOISE"
        cyc.max_bounces = 8
        cyc.caustics_reflective = False
        cyc.caustics_refractive = False
        print(f"[render] Cycles on {'GPU ' + cycles_device if ok else 'CPU'}; {samples} samples")
    else:
        r.engine = "BLENDER_EEVEE"
        ee = sc.eevee
        ee.taa_render_samples = samples
        ee.use_shadows = True
        ee.shadow_resolution_scale = 1.0
        try:
            ee.use_raytracing = True
            ee.ray_tracing_options.resolution_scale = "2"
            ee.use_fast_gi = True
        except Exception:
            pass
    vs = sc.view_settings
    vs.view_transform = view
    try:
        vs.look = look
    except TypeError:
        vs.look = "None"
    vs.exposure = exposure
    return sc


def enable_gpu(kind="OPTIX"):
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for k in (kind, "CUDA"):
            try:
                prefs.compute_device_type = k
            except TypeError:
                continue
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == k]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == k
                return True
    except Exception as e:  # pragma: no cover
        print("[render] GPU setup failed:", e)
    return False


def look_at(obj, target, up=Vector((0, 0, 1))):
    d = (Vector(target) - obj.location)
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = d.to_track_quat("-Z", "Y")


def add_camera(name="Camera", loc=(0, -30, 5), target=(0, 0, 0), lens=50.0, ortho=None, clip=(0.1, 1e5)):
    cam = bpy.data.cameras.new(name)
    cam.lens = lens
    cam.clip_start, cam.clip_end = clip
    if ortho:
        cam.type = "ORTHO"
        cam.ortho_scale = ortho
    ob = bpy.data.objects.new(name, cam)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = loc
    look_at(ob, target)
    bpy.context.scene.camera = ob
    return ob


def add_area_light(name, loc, target, power, size=5.0, color=(1, 1, 1)):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy = power
    ld.size = size
    ld.color = color
    ob = bpy.data.objects.new(name, ld)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = loc
    look_at(ob, target)
    return ob


def add_sun(name="Sun", elevation=35.0, azimuth=135.0, strength=4.0, angle=0.6, color=(1.0, 0.97, 0.92)):
    """azimuth: compass degrees of the direction the light comes FROM (0 = north/+Y, 90 = east/+X)."""
    ld = bpy.data.lights.new(name, "SUN")
    ld.energy = strength
    ld.angle = math.radians(angle)
    ld.color = color
    ob = bpy.data.objects.new(name, ld)
    bpy.context.scene.collection.objects.link(ob)
    el, az = math.radians(elevation), math.radians(azimuth)
    to_sun = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)))
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = (-to_sun).to_track_quat("-Z", "Y")
    return ob


def studio_world(top=(0.58, 0.62, 0.68), bottom=(0.16, 0.17, 0.19), strength=0.8):
    """Soft vertical-gradient world for model previews/turntables."""
    w = bpy.data.worlds.new("Studio")
    bpy.context.scene.world = w
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = strength
    coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = -0.3
    mr.inputs["From Max"].default_value = 0.8
    nt.links.new(coord.outputs["Generated"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], ramp.inputs["Fac"])
    ramp.color_ramp.elements[0].color = (*bottom, 1)
    ramp.color_ramp.elements[1].color = (*top, 1)
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return w


def studio_lights(scale=1.0, key=3500.0):
    s = scale
    add_area_light("Key", (12 * s, -10 * s, 14 * s), (0, 0, 0), key * s * s, size=8 * s, color=(1.0, 0.96, 0.9))
    add_area_light("Fill", (-14 * s, -6 * s, 4 * s), (0, 0, 0), key * 0.35 * s * s, size=12 * s,
                   color=(0.85, 0.9, 1.0))
    add_area_light("Rim", (-4 * s, 16 * s, 9 * s), (0, 0, 0), key * 0.9 * s * s, size=6 * s, color=(0.9, 0.95, 1.0))
    add_area_light("Under", (0, 0, -12 * s), (0, 0, 0), key * 0.12 * s * s, size=14 * s)


def render_still(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sc = bpy.context.scene
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print("[render] wrote", path)


def ffmpeg():
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found on PATH")
    return exe


def encode_mp4(frame_pattern, out_mp4, fps=30, crf=18, start_number=1, bg=None):
    """PNG sequence -> H.264 MP4 (yuv420p). bg='#rrggbb' flattens transparent frames onto a colour."""
    cmd = [ffmpeg(), "-y", "-loglevel", "error", "-framerate", str(fps), "-start_number", str(start_number),
           "-i", frame_pattern]
    if bg:
        cmd += ["-f", "lavfi", "-i", f"color=c={bg}:s=1920x1080:r={fps}",
                "-filter_complex", "[1][0]scale2ref[b][f];[b][f]overlay=shortest=1,format=yuv420p"]
    else:
        cmd += ["-pix_fmt", "yuv420p"]
    cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-movflags", "+faststart", out_mp4]
    subprocess.run(cmd, check=True)
    print("[ffmpeg] wrote", out_mp4)


def encode_webm_alpha(frame_pattern, out_webm, fps=30, start_number=1):
    cmd = [ffmpeg(), "-y", "-loglevel", "error", "-framerate", str(fps), "-start_number", str(start_number),
           "-i", frame_pattern, "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", "28",
           "-row-mt", "1", out_webm]
    subprocess.run(cmd, check=True)
    print("[ffmpeg] wrote", out_webm)
