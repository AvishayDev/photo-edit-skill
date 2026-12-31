"""Request: "Create a realistic image" -> Sahara sand dunes at golden hour with a camel caravan on a ridge.

Realism comes from physics-based painting: a dune height field built to measured dune geometry (windward
slope ~10-12 deg, slip face ~32-34 deg, sharp brink), lit by a low sun with ray-marched terrain shadows and a
sky-blue ambient, drawn through a perspective camera (voxel-space projection), then aerial perspective,
fine wind ripples near the camera, a caravan with long cast shadows and a photographic grade.
No photo and no generative model is used.

Sources (geometry): encyclopedia.com "dune"; NPS Great Sand Dunes (slip face ~34 deg);
Pelletier et al. 2015, JGR Earth Surface (critical 34 deg / repose 32 deg on barchans).
Run: python pipelines/create_sahara_dunes.py           (QUICK=1 for a half-size test render)
"""

import os

import cv2
import numpy as np

from image_studio.paint import canvas, finish, shapes
from image_studio.pipeline import Pipeline

QUICK = os.environ.get("QUICK") == "1"
W, H = (800, 500) if QUICK else (1600, 1000)
S = W / 1600                                # screen scale factor for pixel-sized parameters
N = 1536 if QUICK else 3072                 # height-field cells per side
CELL = 3.2 if QUICK else 1.6                # metres per cell (field covers ~4.9 km)
FOCAL = 1150 * S
HORIZON = int(0.40 * H)
EYE = 8.0                                   # camera eye height above the local dune top (m)
D_MAX = 4200.0
SUN_EL = np.deg2rad(11.0)                   # low golden-hour sun
TO_SUN = np.array([-0.93, np.sin(SUN_EL), 0.36])        # world (x right, y up, z forward): left, slightly ahead
TO_SUN /= np.linalg.norm(TO_SUN)
SUN_COL = canvas.rgb("#ffcf98") * 1.55
SKY_COL = canvas.rgb("#8fa9d6")
HAZE_COL = canvas.rgb("#f1c9a0")

p = Pipeline(
    "Realistic image: Sahara sand dunes at golden hour with a camel caravan",
    plan=[
        "Search the pattern library and knowledge base for desert, dunes, sand and low-sun light",
        "Research dune geometry: windward slope 10-12 deg, slip face 32-34 deg, sharp brink, sinuous crests",
        "Research desert light: low warm sun, blue sky fill in shadows, hazy horizon, sand colour",
        "Composition: camera just above the sand, horizon at 40%, crest lines leading diagonally into depth",
        "Build the dune height field: warped asymmetric dune profiles at two scales plus long swells",
        "Light the field: sun diffuse, ray-marched terrain shadows, sky ambient and occlusion",
        "Project the terrain through a perspective camera, nearest surface wins",
        "Paint the sky: warm glow toward the sun, blue zenith, thin high haze",
        "Add aerial perspective: distance haze and colour shift toward the horizon",
        "Add fine wind ripples on near windward slopes only, fading with distance",
        "Place a small camel caravan on a ridge with long cast shadows for scale",
        "Photographic finish: curves, warm/cool split, slight vignette, lens softness, grain",
        "Preview, inspect slope angles, shadow direction, scale, haze; fix and export",
    ],
    size=(W, H), name="Create - Sahara dunes golden hour", seed=77)


def fast_noise(n, cells, seed):
    rng = np.random.default_rng(seed)
    g = rng.random((cells + 3, cells + 3)).astype(np.float32)
    return cv2.resize(g, (n + int(n / cells) * 3, n + int(n / cells) * 3), interpolation=cv2.INTER_CUBIC)[:n, :n]


def fbm(n, cells, octaves, seed, gain=0.5):
    out, amp, tot = np.zeros((n, n), np.float32), 1.0, 0.0
    for o in range(octaves):
        out += fast_noise(n, cells * 2 ** o, seed + o) * amp
        tot += amp
        amp *= gain
    return out / tot


with p.step(1):
    p.note("Library/knowledge: no desert, dune or sand entries yet -> researched; reused lighting/natural-light "
           "(warm key, cool fill, haze near the horizon).")
with p.step(2):
    p.note("Dunes: windward slope ~10-12 deg, slip face at angle of repose 32-34 deg, sharp brink at the crest; "
           "ripples on windward slopes, none on fresh slip faces; crests sinuous (encyclopedia.com, NPS, "
           "Pelletier et al. 2015).")
with p.step(3):
    p.note("Golden hour in the Sahara: sunlit faces orange (iron-oxide sand), shadowed slip faces lit only by the "
           "blue sky -> violet-brown; strong contrast at the brink; dusty warm horizon haze.")
with p.step(4):
    p.note(f"Camera eye {EYE} m, focal {FOCAL:.0f} px, horizon y={HORIZON}; sun elevation 11 deg from the left.")

with p.step(5):
    zz, xx = np.mgrid[0:N, 0:N].astype(np.float32) * CELL          # metres
    wind = np.deg2rad(28)
    along = xx * np.cos(wind) + zz * np.sin(wind)
    warp = (fbm(N, 6, 3, 1) - 0.5) * 260 + (fbm(N, 16, 3, 2) - 0.5) * 150 + (fbm(N, 40, 2, 4) - 0.5) * 30
    height = np.zeros((N, N), np.float32)
    for period, amp, seed, phase in [(230.0, 30.0, 3, 0.0), (75.0, 6.0, 5, 0.37)]:
        u = (along + warp * (period / 230.0) ** 0.5) / period + phase
        s = u - np.floor(u)
        brink = 0.80
        prof = np.where(s < brink, (s / brink) ** 1.25, (1 - (s - brink) / (1 - brink)) ** 1.6)
        a = amp * np.clip(0.95 + 1.2 * (fbm(N, 9, 3, seed) - 0.5), 0.35, 1.6)
        height += prof * a
    height += (fbm(N, 3, 3, 9) - 0.5) * 40
    height = height.astype(np.float32)
    height = cv2.GaussianBlur(height, (0, 0), 0.8 / (CELL / 1.6))
    slope = np.degrees(np.arctan(np.hypot(*np.gradient(height, CELL))))
    p.note(f"Height field {N}x{N} cells @ {CELL} m; slope 50th/99th pct {np.percentile(slope, 50):.1f}/"
           f"{np.percentile(slope, 99):.1f} deg (target: windward ~10-12, slip faces ~32-34)")

with p.step(6):
    gz, gx = np.gradient(height, CELL)
    nrm = np.stack([-gx, np.ones_like(gx), -gz], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    ndl = np.clip(nrm @ TO_SUN.astype(np.float32), 0, 1)
    # ray-marched shadows toward the sun with a soft penumbra
    horiz = np.array([TO_SUN[0], TO_SUN[2]]) / np.hypot(TO_SUN[0], TO_SUN[2])
    tan_el = TO_SUN[1] / np.hypot(TO_SUN[0], TO_SUN[2])
    lit = np.ones((N, N), np.float32)
    ii, jj = np.mgrid[0:N, 0:N].astype(np.float32)
    for t in np.geomspace(2.0, 420.0, 34):
        off = t / CELL
        hs = cv2.remap(height, (jj + horiz[0] * off).astype(np.float32), (ii + horiz[1] * off).astype(np.float32),
                       cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REFLECT)
        over = hs - (height + t * tan_el)
        lit = np.minimum(lit, np.clip(1 - over / (0.6 + t * 0.02), 0, 1))
    ao = np.clip(1 + (height - cv2.GaussianBlur(height, (0, 0), 25 / CELL)) / 25, 0.55, 1.1)
    albedo_n = fbm(N, 40, 3, 13)
    albedo = canvas.ramp(albedo_n * 0.5 + 0.25 + (height - height.mean()) / 400,
                         ["#b8743f", "#cf8a4c", "#dc9a58", "#e3a865"])
    sun_term = SUN_COL * (ndl * lit)[..., None]
    sky_term = SKY_COL * (0.42 * (0.55 + 0.45 * nrm[..., 1]) * ao)[..., None]
    bounce = canvas.rgb("#e0915a") * (0.10 * (1 - nrm[..., 1]))[..., None]
    shade = albedo * (sun_term + sky_term + bounce)
    shade_mips = [shade] + [cv2.GaussianBlur(shade, (0, 0), s_) for s_ in (1.0, 2.0, 4.0)]
    del gz, gx, ii, jj, zz, xx, along, warp

with p.step(7):
    cam_x, cam_z = (float(v) for v in os.environ.get("CAM", "3000,400").split(","))
    r_cells = int(60 / CELL)
    ci, cj = int(cam_z / CELL), int(cam_x / CELL)
    ground_h = float(height[ci - r_cells:ci + r_cells, cj - r_cells:cj + r_cells].max())
    cam_y = ground_h + EYE
    # render the terrain 2x supersampled (anti-aliased crest silhouettes), downsample after step 9
    W0, H0, F0, HZ0, S0 = W, H, FOCAL, HORIZON, S
    W, H, FOCAL, HORIZON, S = 2 * W, 2 * H, 2 * FOCAL, 2 * HORIZON, 2 * S
    cols = np.arange(W, dtype=np.float32)
    ray_x = (cols - W / 2) / FOCAL
    dists = np.geomspace(1.5, D_MAX, int(2200 * max(S, 0.5)))
    ys_all = np.empty((len(dists), W), np.float32)
    for i, d in enumerate(dists):
        wx = ((cam_x + ray_x * d) / CELL).astype(np.float32)
        wz = np.full_like(wx, (cam_z + d) / CELL)
        h = cv2.remap(height, wx[None, :], wz[None, :], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[0]
        ys_all[i] = HORIZON + (cam_y - h) * FOCAL / d
    ymin = np.minimum.accumulate(ys_all, axis=0)            # occlusion: nearest surface wins
    rows = np.arange(H, dtype=np.float32)
    idx = np.full((H, W), -1, np.int32)
    for c in range(W):
        col = -ymin[:, c]                                    # non-decreasing
        k = np.searchsorted(col, -rows - 0.5, side="left")
        idx[:, c] = np.where(k < len(dists), k, -1)
    ground = idx >= 0
    dpx = np.where(ground, dists[np.clip(idx, 0, len(dists) - 1)], D_MAX).astype(np.float32)
    colsg = np.broadcast_to(cols[None, :], (H, W))
    wxp = ((cam_x + (colsg - W / 2) / FOCAL * dpx) / CELL).astype(np.float32)
    wzp = ((cam_z + dpx) / CELL).astype(np.float32)
    footprint = dpx / FOCAL / CELL                          # cells per pixel
    level = np.clip(np.log2(np.maximum(footprint, 1e-3)) + 1, 0, 3)
    terrain = np.zeros((H, W, 3), np.float32)
    for lv, mip in enumerate(shade_mips):
        sample = cv2.remap(mip, wxp, wzp, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        wgt = np.clip(1 - np.abs(level - lv), 0, 1)
        terrain += sample * wgt[..., None]

with p.step(8):
    yy, xs_ = np.mgrid[0:H, 0:W].astype(np.float32)
    sun_screen = (W / 2 + (-0.93 / 0.36) * FOCAL * 0.15 - 400 * S, HORIZON - np.tan(SUN_EL) * FOCAL)
    t = np.clip((HORIZON - yy) / HORIZON, 0, 1)
    sky = canvas.ramp(t ** 0.7, ["#f3c896", "#e7b892", "#b9b6c4", "#7f9cc9", "#4f74ad"], [0, 0.12, 0.35, 0.7, 1])
    glow = np.exp(-((xs_ - (-200 * S)) ** 2 + ((yy - HORIZON + 60 * S) * 2.2) ** 2) / (900 * S) ** 2)
    sky = sky + canvas.rgb("#ffd6a0") * (glow * 0.55)[..., None]
    p.note("Sun is out of frame to the left (azimuth ~70 deg left of the view axis); its glow warms the left sky.")

with p.step(9):
    fog = 1 - np.exp(-dpx / 2300.0)
    fog = np.where(ground, fog, 1.0)
    hazed = terrain * (1 - fog[..., None]) + HAZE_COL * fog[..., None] * (0.92 + 0.12 * glow[..., None])
    img = np.where(ground[..., None], hazed, sky)
    band = np.exp(-((yy - HORIZON) / (14 * S)) ** 2) * np.where(ground, np.clip((dpx - 1500) / 1500, 0, 1), 1.0)
    img = img * (1 - 0.35 * band[..., None]) + HAZE_COL * 1.02 * (0.35 * band[..., None])
    down = (W0, H0)
    img, sky, glow, band = (cv2.resize(a_.astype(np.float32), down, interpolation=cv2.INTER_AREA)
                            for a_ in (img, sky, glow, band))
    ground_a = cv2.resize(ground.astype(np.float32), down, interpolation=cv2.INTER_AREA)
    dpx, wxp, wzp = dpx[1::2, 1::2], wxp[1::2, 1::2], wzp[1::2, 1::2]
    ground = ground_a > 0.5
    W, H, FOCAL, HORIZON, S = W0, H0, F0, HZ0, S0
    yy, xs_ = np.mgrid[0:H, 0:W].astype(np.float32)
    p.add("Sky", canvas.layer(np.clip(sky, 0, 1), 1.0), group="Render")
    p.add("Dunes (lit, shadowed, hazed)", canvas.layer(np.clip(img, 0, 1), ground_a),
          group="Render")
    p.add("Horizon dust", canvas.layer(np.broadcast_to(HAZE_COL, (H, W, 3)).copy(), band * 0.3), group="Render")
    p.preview("render")

with p.step(10):
    wx_m, wz_m = wxp * CELL, wzp * CELL
    rip_dir = wind + np.deg2rad(90)
    phase = (wx_m * np.cos(wind) + wz_m * np.sin(wind)) / 0.32
    phase += (cv2.resize(fbm(256, 8, 3, 21), (W, H)) - 0.5) * 14
    ripple = np.sin(phase * 2 * np.pi) ** 3
    pix_m = dpx / FOCAL
    fade = np.clip(1 - pix_m / 0.08, 0, 1)                   # only where a ripple spans > ~4 px
    hgt_at = cv2.remap(height, wxp, wzp, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    gzz, gxx = np.gradient(height, CELL)
    gxp = cv2.remap(gxx, wxp, wzp, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    gzp = cv2.remap(gzz, wxp, wzp, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    windward = np.clip((gxp * np.cos(wind) + gzp * np.sin(wind)) * 6 + 0.4, 0, 1)   # rising along the wind
    rip = ripple * fade * windward * ground
    ripple_rgb = np.where(rip[..., None] > 0, canvas.rgb("#ffe0b0"), canvas.rgb("#5a3a40"))
    p.add("Wind ripples", canvas.layer(ripple_rgb, np.abs(rip) * 0.16), group="Detail", blend="soft_light")
    del gzz, gxx

with p.step(11):
    def surface_y(wx_world, wz_world):
        h = float(cv2.getRectSubPix(height, (1, 1), (wx_world / CELL, wz_world / CELL))[0, 0])
        d = wz_world - cam_z
        return W / 2 + (wx_world - cam_x) / d * FOCAL, HORIZON + (cam_y - h) * FOCAL / d, d

    # find a lit crest in the mid distance: scan a row band for the brightest ridge pixel
    # a crest silhouette = a surface pixel whose upper neighbour is much farther away (occlusion edge)
    up = np.roll(dpx, 1, axis=0)
    crest = ground & (up > dpx * 1.4) & (dpx > 110) & (dpx < 380)
    crest[:, :int(0.5 * W)] = False
    crest[:, int(0.82 * W):] = False
    cy_s, cx_s = np.nonzero(crest)
    best = np.argmin(np.abs(dpx[cy_s, cx_s] - 190) + np.abs(cx_s - 0.66 * W) * 0.5 / S)
    cx0, cy0 = int(cx_s[best]), int(cy_s[best])
    d0 = float(dpx[cy0, cx0])
    scale = FOCAL / d0                                       # px per metre at the caravan
    p.note(f"Caravan at ~{d0:.0f} m on a ridge (screen {cx0},{cy0}); {scale:.2f} px per metre")
    sil = np.zeros((H, W), np.float32)
    shadow = np.zeros((H, W), np.float32)
    for k in range(5):
        bx = cx0 - k * 4.2 * scale * 1.0
        # follow the ridge: find the surface top at this column near cy0
        col = np.where(np.abs(dpx[:, int(np.clip(bx, 0, W - 1))] - d0) < d0 * 0.2)[0]
        by = col.min() if col.size else cy0
        sc = scale * (0.9 if k == 4 else 1.0)
        if k == 4:      # the guide walking ahead
            parts = [shapes.capsule(W, H, (bx, by - 1.0 * sc), (bx, by - 1.6 * sc), 0.22 * sc),
                     shapes.ellipse(W, H, bx, by - 1.75 * sc, 0.13 * sc, 0.13 * sc),
                     shapes.polyline(W, H, [(bx - 0.1 * sc, by - 1.0 * sc), (bx - 0.2 * sc, by)], 0.12 * sc),
                     shapes.polyline(W, H, [(bx + 0.1 * sc, by - 1.0 * sc), (bx + 0.25 * sc, by)], 0.12 * sc)]
        else:           # dromedary walking left: long thin jointed legs, small body, one hump, S-neck
            parts = [shapes.ellipse(W, H, bx, by - 1.45 * sc, 0.72 * sc, 0.26 * sc),
                     shapes.ellipse(W, H, bx + 0.08 * sc, by - 1.72 * sc, 0.36 * sc, 0.26 * sc),
                     shapes.bent_capsule(W, H, [(bx - 0.6 * sc, by - 1.5 * sc), (bx - 0.95 * sc, by - 1.35 * sc),
                                                (bx - 1.12 * sc, by - 1.75 * sc), (bx - 1.15 * sc, by - 1.95 * sc)],
                                         [0.17 * sc, 0.1 * sc, 0.08 * sc, 0.08 * sc]),
                     shapes.ellipse(W, H, bx - 1.27 * sc, by - 1.97 * sc, 0.17 * sc, 0.075 * sc, angle=12),
                     shapes.polyline(W, H, [(bx + 0.68 * sc, by - 1.5 * sc), (bx + 0.8 * sc, by - 1.05 * sc)],
                                     max(1.0, 0.05 * sc))]
            swing = 0.16 * sc * (1 if k % 2 else -1)
            for lx, sw in [(-0.5, swing), (-0.36, -swing), (0.4, -swing), (0.54, swing)]:
                top = (bx + lx * sc, by - 1.3 * sc)
                knee = (bx + lx * sc + sw * 0.4, by - 0.62 * sc)
                foot = (bx + lx * sc + sw, by)
                parts.append(shapes.bent_capsule(W, H, [top, knee, foot],
                                                 [0.09 * sc, 0.05 * sc, 0.045 * sc]))
        fig = np.clip(np.max(parts, axis=0), 0, 1)
        sil = np.maximum(sil, fig)
        # cast shadow: projected away from the sun (to the right), stretched by 1/tan(elevation), foreshortened
        ys_f, xs_f = np.nonzero(fig > 0.3)
        if xs_f.size:
            hgt = (by - ys_f).astype(np.float32)
            sx = xs_f + hgt / np.tan(SUN_EL) * 0.93 * 0.55
            sy = by + hgt * 0.06
            pts = np.stack([sx, sy], 1).astype(np.int32)
            for (x_, y_) in pts[::2]:
                if 0 <= x_ < W and 0 <= y_ < H:
                    shadow[y_, x_] = 1
    shadow = cv2.GaussianBlur(cv2.dilate(shadow, np.ones((3, 3), np.uint8)), (0, 0), 1.2 * S)
    p.add("Caravan shadows", canvas.layer(np.broadcast_to(canvas.rgb("#6a4a5e"), (H, W, 3)).copy(),
                                          shadow * 0.55 * ground), group="Caravan", blend="multiply")
    haze_at = float(1 - np.exp(-d0 / 2300.0))
    cam_col = canvas.rgb("#2a1a16") * (1 - haze_at) + HAZE_COL * 0.75 * haze_at
    p.add("Camel caravan", canvas.layer(np.broadcast_to(cam_col, (H, W, 3)).copy(), sil), group="Caravan")
    rimg = np.clip(sil - cv2.erode(sil, np.ones((2, 2), np.uint8)), 0, 1) * (xs_ < 1e9)
    rim_left = np.clip(sil - np.roll(sil, 1, axis=1), 0, 1)
    p.add("Caravan sun rim", canvas.layer(np.broadcast_to(canvas.rgb("#ffcf98"), (H, W, 3)).copy(), rim_left * 0.3),
          group="Caravan", blend="screen")

with p.step(12):
    p.adjust("Grade · filmic curve", "curves", {"points": [[0, 8], [50, 40], [128, 128], [205, 214], [255, 248]]})
    p.adjust("Grade · warm highlights / cool shadows", "color_balance",
             {"shadows": [-0.04, -0.01, 0.06], "highlights": [0.04, 0.01, -0.03]})
    p.add("Vignette", finish.vignette(W, H, amount=0.3, radius=0.8), blend="multiply")
    p.add("Grain", finish.grain(W, H, amount=0.03, seed=5), blend="overlay", opacity=0.4)

with p.step(13):
    p.note("Inspect: slip faces in shadow on the side away from the sun, sharp brinks, ripples only near and "
           "on windward slopes, caravan scale plausible (~2 m camels), shadows to the right")
    p.finish()
