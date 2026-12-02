"""Overlay a 3-view reference drawing (red lines) on Blender silhouettes (blue fill) at the same metric scale.

python overlay_reference.py --model f16 --ref REF.png --sil DIR --out OUT.png
Calibration constants (pixel origin and px/m of each view in the reference image) are listed in REFS below;
they were measured on a metre grid. Run silhouette.py in Blender first.
"""
import argparse
import json
import os

from PIL import Image

# For each reference: per view, (x0, y0, ppm, s_axis_sign, mode)
#   side : x0 = pixel of s=0 (nose tip), y0 = pixel of z=0 (wing plane); s grows to the right
#   top  : x0/y0 = pixel of the nose tip on the centreline; 'h' = nose right (s grows left), 'v' = nose up
#   front: x0 = centreline pixel, y0 = pixel of z=0
REFS = {
    "f16": {"side": (1224, 2172, 172.8), "top": (2604, 1248, 173.8, "h"), "front": (2911, 576, 173.8)},
    "a4": {"side": (835, 945, 76.51), "top": (370, 68, 78.2, "v"), "front": (1267, 400, 80.5)},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="f16")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--sil", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    info = json.load(open(os.path.join(a.sil, f"{a.model}_sil.json")))
    ppm, W, H, S0 = info["ppm"], info["W"], info["H"], info["S0"]
    ref = Image.open(a.ref)
    if ref.mode in ("LA", "RGBA"):
        bg = Image.new("RGBA", ref.size, (255, 255, 255, 255))
        bg.paste(ref, mask=ref.split()[-1])
        ref = bg
    ref = ref.convert("L")
    rw, rh = ref.size
    rpx = ref.load()
    panels = []
    for view in ("side", "top", "front"):
        sil = Image.open(os.path.join(a.sil, f"{a.model}_sil_{view}.png")).convert("L")
        spx = sil.load()
        out = Image.new("RGB", (W, H), (255, 255, 255))
        opx = out.load()
        for y in range(H):
            for x in range(W):
                if spx[x, y] < 128:
                    opx[x, y] = (150, 190, 255)
        cx, cy, cz = info[view]["center"]
        cal = REFS[a.model][view]
        for y in range(H):
            for x in range(W):
                # output pixel -> model coordinates
                if view == "side":       # image right = +Y, up = +Z
                    Y = cy + (x - W / 2) / ppm
                    Z = cz - (y - H / 2) / ppm
                    s = S0 - Y
                    xr, yr = cal[0] + s * cal[2], cal[1] - Z * cal[2]
                elif view == "top":      # image right = +Y, up = -X
                    Y = cy + (x - W / 2) / ppm
                    X = (y - H / 2) / ppm
                    s = S0 - Y
                    if cal[3] == "h":
                        xr, yr = cal[0] - s * cal[2], cal[1] + X * cal[2]
                    else:
                        xr, yr = cal[0] + X * cal[2], cal[1] + s * cal[2]
                else:                    # front: image right = -X, up = +Z
                    X = -(x - W / 2) / ppm
                    Z = cz - (y - H / 2) / ppm
                    xr, yr = cal[0] + X * cal[2], cal[1] - Z * cal[2]
                xi, yi = int(round(xr)), int(round(yr))
                if 0 <= xi < rw and 0 <= yi < rh and rpx[xi, yi] < 110:
                    opx[x, y] = (220, 20, 20)
        panels.append(out)
    sheet = Image.new("RGB", (W, H * 3), (255, 255, 255))
    for i, p in enumerate(panels):
        sheet.paste(p, (0, i * H))
    sheet = sheet.resize((W * 2 // 3, H * 2))
    sheet.save(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
