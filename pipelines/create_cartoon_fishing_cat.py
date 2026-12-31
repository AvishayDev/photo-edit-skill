"""Request: "Create a cartoon image" -> a cel-shaded cartoon: an orange tabby cat in a bucket hat, fishing
from a little rowboat, as a surprised fish leaps out of the lake on the line.

Classic TV-cartoon look: flat fills, one hard cel-shadow tone and one highlight per shape (light from the
upper left, where the sun is), bold anti-aliased ink outlines (each part outlined, drawn back to front),
simple shapes, saturated palette. Painted entirely with the engine; no generative model.
Run: python pipelines/create_cartoon_fishing_cat.py
"""

import cv2
import numpy as np

from image_studio.paint import canvas, finish, shapes
from image_studio.pipeline import Pipeline

W, H = 1600, 1000
INK = "#2a1b2e"
OUTLINE = 5.0
LIGHT = np.array([-1.0, -1.0]) / np.sqrt(2)           # light from the upper left
SUN = (230, 165)
LAKE_TOP = 560
WATERLINE = 792

p = Pipeline(
    "Cartoon image: a cat fishing from a rowboat while a fish leaps out of the lake",
    plan=[
        "Search the library and knowledge base for cartoon, character and outline techniques",
        "Study cel-shaded cartoon conventions: bold outlines, flat colour, one hard shadow, simple shapes",
        "Design the cat for appeal: big head, big eyes looking at the fish, bucket hat, tabby stripes",
        "Composition: boat centre-left, rod diagonal leading to the leaping fish on the right, sun upper left",
        "Paint the sky, sun and outlined puffy clouds",
        "Paint rolling hills with lollipop trees and the lake with cartoon wave strokes",
        "Paint the rowboat: back rim, hull with planks, gunwale, water cutting the hull, reflection",
        "Build the cat back to front: tail, body, belly, paws, head, muzzle, eyes, nose, mouth, whiskers",
        "Add tabby stripes, the bucket hat with ears poking through and the fishing rod and line",
        "Paint the leaping fish with splash crown, droplets and ripple rings",
        "Cel-shade every shape (hard shadow away from the sun) and ink all outlines",
        "Foreground lily pads with a flower to frame the scene, birds in the sky",
        "Finish: subtle paper texture and vignette that keep the flat cartoon look",
        "Preview, inspect readability of the gag, outline consistency and light direction; export",
    ],
    size=(W, H), name="Create - Cartoon fishing cat", seed=12)

ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)


def ring(mask, width):
    """Anti-aliased ink ring just outside a mask."""
    m = (mask > 0.5).astype(np.uint8)
    d_out = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    return np.clip(width + 0.5 - d_out, 0, 1) * (d_out > 0) + np.clip(mask - (mask > 0.5), 0, 1)


def toon(name, mask, base, shade=None, light=None, *, group=None, outline=OUTLINE, shift=None, hl_scale=0.6):
    """One cel-shaded, outlined shape as one layer: fill + hard shadow (away from the light) + highlight + ink."""
    mask = np.clip(mask, 0, 1)
    rgb = np.broadcast_to(canvas.rgb(base), (H, W, 3)).copy()
    ys_m, xs_m = np.nonzero(mask > 0.5)
    if ys_m.size and shade:
        size = max(np.ptp(xs_m), np.ptp(ys_m))
        off = shift if shift is not None else size * 0.12
        M = np.float32([[1, 0, LIGHT[0] * off], [0, 1, LIGHT[1] * off]])   # copy moved toward the light
        lit = cv2.warpAffine(mask, M, (W, H))
        shadow = np.clip(mask - lit, 0, 1)
        shadow = (cv2.GaussianBlur(shadow, (0, 0), 1.0) > 0.5).astype(np.float32)
        rgb = rgb * (1 - shadow[..., None]) + canvas.rgb(shade) * shadow[..., None]
    if ys_m.size and light:
        cx, cy = xs_m.mean(), ys_m.mean()
        rx, ry = np.ptp(xs_m) / 2, np.ptp(ys_m) / 2
        hl = shapes.ellipse(W, H, cx - rx * 0.38, cy - ry * 0.42, rx * 0.22 * hl_scale / 0.6,
                            ry * 0.14 * hl_scale / 0.6, angle=-35) * mask
        rgb = rgb * (1 - hl[..., None]) + canvas.rgb(light) * hl[..., None]
    alpha = mask
    if outline > 0:
        ink = ring(mask, outline)
        rgb = rgb * (1 - ink[..., None]) + canvas.rgb(INK) * ink[..., None]
        alpha = np.maximum(alpha, ink)
    return p.add(name, canvas.layer(rgb, alpha), group=group)


def line(name, pts, width, color=INK, group=None, smooth=True):
    pts_s = shapes.catmull_rom(pts, closed=False, samples=12) if smooth and len(pts) > 2 else pts
    return p.add(name, canvas.layer(np.broadcast_to(canvas.rgb(color), (H, W, 3)).copy(),
                                    shapes.polyline(W, H, pts_s, width)), group=group)


def circles(spec):
    return np.clip(np.max([shapes.ellipse(W, H, x, y, r, r * k) for x, y, r, k in spec], axis=0), 0, 1)


with p.step(1):
    p.note("Library has no cartoon recipes; reused techniques/stylized-3d-character (appeal rules: big head, "
           "big eyes, simple volumes) and turned them into flat cel shading.")
with p.step(2):
    p.note("Cel cartoon: flat base colour, ONE hard shadow shape per form offset away from the key light, a small "
           "highlight, a uniform 4-6 px dark (not black) ink line; background lines thinner than the hero's.")
with p.step(3):
    p.note("Cat: head ~ as large as the body, eyes ~1/4 head width with big pupils and two catchlights, looking "
           "right at the fish; green bucket hat with ears through it; orange tabby with darker stripes.")
with p.step(4):
    p.note(f"Lake top y={LAKE_TOP}, boat waterline y={WATERLINE}, sun {SUN}; rod diagonal to the fish at x~1180.")

with p.step(5):
    sky = canvas.ramp(np.clip(ys / LAKE_TOP, 0, 1), ["#4fb3ff", "#8fd3ff", "#c9ecff"])
    p.add("Sky", canvas.layer(sky, 1.0), group="Background")
    sun = shapes.ellipse(W, H, *SUN, 70, 70)
    rays = np.zeros((H, W), np.float32)
    for a in np.linspace(0, 2 * np.pi, 12, endpoint=False):
        rays = np.maximum(rays, shapes.capsule(W, H, (SUN[0] + np.cos(a) * 92, SUN[1] + np.sin(a) * 92),
                                               (SUN[0] + np.cos(a) * 125, SUN[1] + np.sin(a) * 125), 7))
    p.add("Sun rays", canvas.layer(np.broadcast_to(canvas.rgb("#ffd23f"), (H, W, 3)).copy(), rays), group="Background")
    toon("Sun", sun, "#ffe14d", "#ffb92e", "#fff6b8", group="Background", outline=4)
    for i, spec in enumerate([[(560, 150, 48, 1), (615, 125, 62, 1), (680, 148, 50, 1), (620, 170, 70, 0.55)],
                              [(1180, 230, 40, 1), (1230, 205, 55, 1), (1290, 228, 42, 1), (1235, 248, 62, 0.5)],
                              [(900, 90, 30, 1), (935, 75, 38, 1), (975, 92, 30, 1)]]):
        toon(f"Cloud {i + 1}", circles(spec), "#ffffff", "#d6ecff", group="Background", outline=3.5)

with p.step(6):
    hills = [((-50, LAKE_TOP), [(-50, 470), (250, 420), (520, 470), (700, LAKE_TOP)], "#7ed957", "#5bb446"),
             ((1600, LAKE_TOP), [(820, LAKE_TOP), (1050, 450), (1350, 430), (1650, 480)], "#6cc94c", "#4da23d")]
    for i, (_, pts, base, sh) in enumerate(hills):
        poly = pts + [(pts[-1][0], LAKE_TOP + 5), (pts[0][0], LAKE_TOP + 5)]
        toon(f"Hill {i + 1}", shapes.polygon(W, H, poly, smooth=True), base, sh, group="Background", outline=3.5)
    for i, (tx, ty, r) in enumerate([(240, 440, 34), (330, 455, 26), (1180, 452, 38), (1300, 440, 30),
                                     (1420, 455, 24)]):
        trunk = shapes.capsule(W, H, (tx, ty), (tx, ty + 46), 6)
        toon(f"Tree trunk {i + 1}", trunk, "#9b6a3c", "#7a5030", group="Background", outline=3)
        toon(f"Tree crown {i + 1}", shapes.ellipse(W, H, tx, ty - r * 0.6, r, r * 1.1), "#3fae4a", "#2c8a3c",
             "#6fd36a", group="Background", outline=3.5)
    lake = canvas.ramp(np.clip((ys - LAKE_TOP) / (H - LAKE_TOP), 0, 1), ["#5cc6f2", "#2f9fe0", "#1f7fc8"])
    p.add("Lake", canvas.layer(lake, (ys >= LAKE_TOP).astype(np.float32)), group="Background")
    line("Lake far edge", [(0, LAKE_TOP), (W, LAKE_TOP)], 3.5, group="Background", smooth=False)
    waves = np.zeros((H, W), np.float32)
    rng = p.rng(4)
    for _ in range(26):
        wx, wy = rng.uniform(40, W - 40), rng.uniform(LAKE_TOP + 25, H - 20)
        s = 0.5 + (wy - LAKE_TOP) / (H - LAKE_TOP)
        if 420 < wx < 980 and 640 < wy < 900:
            continue
        pts = [(wx - 30 * s, wy), (wx - 15 * s, wy - 7 * s), (wx, wy), (wx + 15 * s, wy - 7 * s), (wx + 30 * s, wy)]
        waves = np.maximum(waves, shapes.polyline(W, H, shapes.catmull_rom(pts, closed=False), 3.5 * s))
    p.add("Wave strokes", canvas.layer(np.broadcast_to(canvas.rgb("#c9f0ff"), (H, W, 3)).copy(), waves),
          group="Background")
    p.preview("background")

with p.step(7):
    refl = shapes.polygon(W, H, [(480, WATERLINE), (920, WATERLINE), (880, 850), (700, 870), (520, 850)], smooth=True)
    wob = np.sin(ys / 9) * 6
    refl = cv2.remap(refl, (xs + wob).astype(np.float32), ys, cv2.INTER_LINEAR)
    p.add("Boat reflection", canvas.layer(np.broadcast_to(canvas.rgb("#1a6aab"), (H, W, 3)).copy(), refl * 0.8),
          group="Boat")
    toon("Boat inside (back rim)", shapes.ellipse(W, H, 700, 690, 238, 30), "#6b3f22", group="Boat", outline=4)

with p.step(8):
    g = "Cat"
    toon("Tail", shapes.bent_capsule(W, H, [(585, 690), (520, 660), (485, 600), (515, 565), (545, 580)],
                                     [20, 18, 16, 15, 14]), "#ff9a3c", "#e0742a", group=g)
    body = shapes.polygon(W, H, [(575, 720), (560, 640), (585, 570), (650, 545), (715, 570), (740, 640),
                                 (725, 720)], smooth=True)
    toon("Body", body, "#ff9a3c", "#e0742a", "#ffc27a", group=g)
    toon("Belly", shapes.ellipse(W, H, 665, 650, 48, 62), "#fff3e2", "#f2d9c0", group=g, outline=3)

with p.step(9):
    stripes = np.zeros((H, W), np.float32)
    for pts in [[(585, 610), (610, 600), (625, 612)], [(580, 650), (605, 642), (620, 655)],
                [(712, 600), (690, 592), (676, 604)], [(728, 645), (706, 638), (694, 650)]]:
        stripes = np.maximum(stripes, shapes.polyline(W, H, shapes.catmull_rom(pts, closed=False), 9))
    p.add("Body stripes", canvas.layer(np.broadcast_to(canvas.rgb("#d9661f"), (H, W, 3)).copy(), stripes * body),
          group=g)
    # rod held across the body, tip high on the right; line drops to the fish
    line("Rod", [(700, 640), (1080, 285)], 9, "#8a5a32", group=g, smooth=False)
    line("Rod ink", [(700, 640), (1080, 285)], 3, "#5a3a20", group=g, smooth=False)
    toon("Reel", shapes.ellipse(W, H, 735, 612, 16, 16), "#c9c9d6", "#9a9ab0", group=g, outline=3)

    toon("Paw left", shapes.ellipse(W, H, 718, 628, 26, 20, angle=-35), "#fff3e2", "#f2d9c0", group=g, outline=4)
    toon("Paw right", shapes.ellipse(W, H, 770, 584, 24, 19, angle=-35), "#fff3e2", "#f2d9c0", group=g, outline=4)
    hx, hy = 640, 470
    head = shapes.polygon(W, H, [(hx - 112, hy + 15), (hx - 95, hy - 55), (hx, hy - 82), (hx + 95, hy - 55),
                                 (hx + 115, hy + 15), (hx + 75, hy + 75), (hx, hy + 88), (hx - 80, hy + 75)],
                          smooth=True)
    for side, ex in [(-1, hx - 70), (1, hx + 72)]:
        ear = shapes.polygon(W, H, [(ex - 32, hy - 48), (ex + side * 18, hy - 135), (ex + 38, hy - 52)])
        toon(f"Ear {'left' if side < 0 else 'right'}", ear, "#ff9a3c", "#e0742a", group=g)
        inner = shapes.polygon(W, H, [(ex - 16, hy - 58), (ex + side * 14, hy - 112), (ex + 20, hy - 60)])
        toon(f"Ear inner {'left' if side < 0 else 'right'}", inner, "#ff8fb0", group=g, outline=0)
    toon("Head", head, "#ff9a3c", "#e0742a", "#ffc27a", group=g)
    head_str = np.zeros((H, W), np.float32)
    for pts in [[(hx - 18, hy - 78), (hx - 12, hy - 52)], [(hx + 2, hy - 82), (hx + 2, hy - 54)],
                [(hx + 22, hy - 78), (hx + 16, hy - 52)], [(hx - 112, hy + 5), (hx - 88, hy + 8)],
                [(hx - 108, hy + 28), (hx - 86, hy + 24)], [(hx + 115, hy + 5), (hx + 92, hy + 8)]]:
        head_str = np.maximum(head_str, shapes.polyline(W, H, pts, 8))
    p.add("Head stripes", canvas.layer(np.broadcast_to(canvas.rgb("#d9661f"), (H, W, 3)).copy(), head_str * head),
          group=g)
    muzzle = np.maximum(shapes.ellipse(W, H, hx + 2, hy + 42, 36, 27), shapes.ellipse(W, H, hx + 44, hy + 42, 36, 27))
    toon("Muzzle", muzzle, "#fff3e2", "#f2d9c0", group=g, outline=3.5)
    for k, (ex, ey) in enumerate([(hx - 18, hy - 8), (hx + 62, hy - 10)]):
        toon(f"Eye white {k}", shapes.ellipse(W, H, ex, ey, 28, 34), "#ffffff", "#e3e6ef", group=g, outline=4)
        toon(f"Pupil {k}", shapes.ellipse(W, H, ex + 11, ey + 2, 16, 22), "#2a1b2e", group=g, outline=0)
        toon(f"Iris glint {k}", shapes.ellipse(W, H, ex + 6, ey - 8, 6, 7), "#ffffff", group=g, outline=0)
        toon(f"Iris glint small {k}", shapes.ellipse(W, H, ex + 17, ey + 12, 3, 3), "#ffffff", group=g, outline=0)
    line("Brow left", [(hx - 44, hy - 52), (hx - 22, hy - 60), (hx - 2, hy - 54)], 5, group=g)
    line("Brow right", [(hx + 38, hy - 56), (hx + 60, hy - 64), (hx + 84, hy - 56)], 5, group=g)
    toon("Nose", shapes.polygon(W, H, [(hx + 12, hy + 22), (hx + 36, hy + 22), (hx + 24, hy + 36)], smooth=True),
         "#ff6f9a", group=g, outline=3)
    line("Mouth", [(hx + 2, hy + 50), (hx + 13, hy + 58), (hx + 24, hy + 46), (hx + 35, hy + 58), (hx + 47, hy + 50)],
         4, group=g)
    for (a, b) in [((hx - 20, hy + 38), (hx - 85, hy + 26)), ((hx - 20, hy + 46), (hx - 82, hy + 50)),
                   ((hx + 70, hy + 36), (hx + 135, hy + 22)), ((hx + 70, hy + 44), (hx + 132, hy + 48))]:
        line(f"Whisker {a[0]}-{a[1]}", [a, b], 2.5, group=g, smooth=False)
    toon("Cheek blush", np.maximum(shapes.ellipse(W, H, hx - 55, hy + 30, 16, 9, feather=2),
                                   shapes.ellipse(W, H, hx + 95, hy + 28, 14, 8, feather=2)), "#ff9fbf", group=g,
         outline=0)
    brim = shapes.ellipse(W, H, hx + 4, hy - 62, 132, 26, angle=-4)
    crown = shapes.polygon(W, H, [(hx - 80, hy - 66), (hx - 66, hy - 128), (hx + 74, hy - 132), (hx + 90, hy - 70)],
                           smooth=True)
    toon("Hat brim", brim, "#3aa86b", "#2a8454", "#6fd39a", group=g)
    toon("Hat crown", crown, "#3aa86b", "#2a8454", "#6fd39a", group=g)
    toon("Hat band", shapes.polygon(W, H, [(hx - 76, hy - 70), (hx + 86, hy - 74), (hx + 84, hy - 90),
                                           (hx - 74, hy - 86)]), "#ffd23f", "#e8b52a", group=g, outline=3)
    toon("Hat lure", shapes.ellipse(W, H, hx + 50, hy - 100, 10, 10), "#ff5a5a", group=g, outline=3)
    for side, ex in [(-1, hx - 70), (1, hx + 72)]:            # ear tips poke through slits in the hat
        tip = shapes.polygon(W, H, [(ex - 18, hy - 120), (ex + side * 14, hy - 160), (ex + 22, hy - 122)])
        toon(f"Ear tip {'left' if side < 0 else 'right'}", tip, "#ff9a3c", "#e0742a", group=g, outline=4)

with p.step(7, "hull drawn in front of the cat"):
    hull = shapes.polygon(W, H, [(455, 688), (945, 688), (905, 770), (820, 808), (580, 808), (495, 770)],
                          smooth=True)
    toon("Hull", hull, "#c9773a", "#9c5526", "#e9a066", group="Boat")
    planks = np.zeros((H, W), np.float32)
    for yk in (722, 752, 782):
        planks = np.maximum(planks, shapes.polyline(W, H, [(470, yk - 4), (700, yk + 4), (930, yk - 6)], 3))
    p.add("Hull planks", canvas.layer(np.broadcast_to(canvas.rgb(INK), (H, W, 3)).copy(), planks * hull * 0.85),
          group="Boat")
    toon("Gunwale", shapes.capsule(W, H, (452, 688), (948, 688), 11), "#e9a066", "#c9773a", group="Boat", outline=4)
    toon("Oar", shapes.capsule(W, H, (500, 670), (330, 800), 7), "#b9803f", "#8f5e2c", group="Boat", outline=3.5)
    toon("Oar blade", shapes.ellipse(W, H, 320, 812, 22, 40, angle=-50), "#b9803f", "#8f5e2c", group="Boat",
         outline=3.5)
    water_front = (ys > WATERLINE + 6 * np.sin(xs / 22)).astype(np.float32)
    water_front = cv2.GaussianBlur(water_front, (0, 0), 0.8)
    front = water_front * np.clip(cv2.dilate(hull, np.ones((15, 15), np.uint8)), 0, 1)
    lake_rgb = canvas.ramp(np.clip((ys - LAKE_TOP) / (H - LAKE_TOP), 0, 1), ["#5cc6f2", "#2f9fe0", "#1f7fc8"])
    p.add("Water over hull", canvas.layer(lake_rgb, front), group="Boat")
    wl = np.clip(ring(front, 3.0) * (ys > WATERLINE - 12), 0, 1) * np.clip(cv2.dilate(hull, np.ones((21, 21), np.uint8)),
                                                                           0, 1)
    p.add("Waterline", canvas.layer(np.broadcast_to(canvas.rgb("#e8f8ff"), (H, W, 3)).copy(), wl), group="Boat")
    p.preview("character")

with p.step(10):
    fx, fy = 1180, 548
    splash = np.zeros((H, W), np.float32)
    for k in range(7):
        a = np.deg2rad(200 + k * 23)
        splash = np.maximum(splash, shapes.polygon(W, H, [(fx - 14 + k * 4, 700), (fx + np.cos(a) * 95, 700 +
                                                           np.sin(a) * 70), (fx + 14 + k * 4, 700)]))
    splash = np.maximum(splash, shapes.ellipse(W, H, fx, 702, 92, 18))
    toon("Splash crown", splash, "#ffffff", "#bfe9ff", group="Fish", outline=3.5)
    for i, (rx, ry) in enumerate([(150, 26), (200, 38)]):
        rr = np.clip(shapes.ellipse(W, H, fx, 712, rx, ry) - shapes.ellipse(W, H, fx, 712, rx - 6, ry - 3), 0, 1)
        p.add(f"Ripple ring {i + 1}", canvas.layer(np.broadcast_to(canvas.rgb("#c9f0ff"), (H, W, 3)).copy(), rr),
              group="Fish")
    body = shapes.ellipse(W, H, fx, fy, 78, 42, angle=-35)
    tail = shapes.polygon(W, H, [(fx + 45, fy + 40), (fx + 120, fy + 108), (fx + 130, fy + 40),
                                 (fx + 62, fy + 22)], smooth=True)
    toon("Fish tail", tail, "#ffcf3f", "#f0a92a", group="Fish")
    fin = shapes.polygon(W, H, [(fx - 10, fy - 30), (fx + 25, fy - 75), (fx + 40, fy - 20)], smooth=True)
    toon("Fish fin", fin, "#ffcf3f", "#f0a92a", group="Fish")
    toon("Fish body", body, "#2ec4b6", "#1f9a8f", "#8ff0e4", group="Fish")
    belly = shapes.ellipse(W, H, fx - 8, fy + 14, 58, 18, angle=-35) * body
    toon("Fish belly", belly, "#fff3c4", group="Fish", outline=0)
    fspots = circles([(fx + 18, fy - 6, 7, 1), (fx + 36, fy + 6, 5, 1), (fx + 4, fy - 20, 5, 1)]) * body
    toon("Fish spots", fspots, "#1f9a8f", group="Fish", outline=0)
    toon("Fish eye", shapes.ellipse(W, H, fx - 42, fy - 4, 17, 19), "#ffffff", group="Fish", outline=3.5)
    toon("Fish pupil", shapes.ellipse(W, H, fx - 47, fy - 2, 8, 10), INK, group="Fish", outline=0)
    toon("Fish glint", shapes.ellipse(W, H, fx - 49, fy - 7, 3, 3), "#ffffff", group="Fish", outline=0)
    toon("Fish mouth (surprised)", shapes.ellipse(W, H, fx - 70, fy + 24, 9, 12, angle=-35), "#7a2440", group="Fish",
         outline=3)
    line("Fishing line", [(1080, 285), (1092, 380), (1100, 480), (fx - 72, fy + 20)], 2.2, "#ffffff", group="Fish")
    drops = circles([(fx - 120, 640, 9, 1.3), (fx - 95, 600, 7, 1.3), (fx + 120, 620, 8, 1.3), (fx + 150, 665, 6, 1.3),
                     (fx - 140, 682, 6, 1.3), (fx + 60, 600, 6, 1.3)])
    toon("Droplets", drops, "#ffffff", "#bfe9ff", group="Fish", outline=3)
    surprise = np.zeros((H, W), np.float32)
    for a in (-60, -35, -10):
        r = np.deg2rad(a - 90)
        surprise = np.maximum(surprise, shapes.capsule(W, H, (fx - 60 + np.cos(r) * 60, fy - 40 + np.sin(r) * 60),
                                                       (fx - 60 + np.cos(r) * 95, fy - 40 + np.sin(r) * 95), 4))
    p.add("Surprise lines", canvas.layer(np.broadcast_to(canvas.rgb(INK), (H, W, 3)).copy(), surprise), group="Fish")

with p.step(11):
    p.note("Cel shading and inks are built into every toon() layer: hard shadow = mask minus mask shifted toward "
           "the upper-left light, highlight ellipse upper-left, 3-5 px ink ring outside each shape.")

with p.step(12):
    for i, (lx, ly, r) in enumerate([(110, 930, 80), (250, 975, 60), (1500, 950, 75)]):
        pad = np.clip(shapes.ellipse(W, H, lx, ly, r, r * 0.42) -
                      shapes.polygon(W, H, [(lx, ly), (lx + r * 1.2, ly - r * 0.2), (lx + r * 1.2, ly + r * 0.2)]), 0, 1)
        toon(f"Lily pad {i + 1}", pad, "#4cc35a", "#33994a", "#8fe48a", group="Foreground", outline=4)
    petals = np.max([shapes.ellipse(W, H, 150 + np.cos(a) * 22, 905 + np.sin(a) * 10, 20, 11,
                                    angle=np.degrees(a)) for a in np.linspace(0, np.pi * 2, 7, endpoint=False)],
                    axis=0)
    toon("Lotus petals", petals, "#ff8fc0", "#e8679e", group="Foreground", outline=3.5)
    toon("Lotus centre", shapes.ellipse(W, H, 150, 905, 11, 7), "#ffd23f", group="Foreground", outline=3)
    birds = np.zeros((H, W), np.float32)
    for bx, by, s in [(820, 230, 1.0), (870, 205, 0.8), (1460, 120, 0.7)]:
        birds = np.maximum(birds, shapes.polyline(W, H, shapes.catmull_rom(
            [(bx - 22 * s, by - 6 * s), (bx - 10 * s, by - 12 * s), (bx, by), (bx + 10 * s, by - 12 * s),
             (bx + 22 * s, by - 6 * s)], closed=False), 4 * s))
    p.add("Birds", canvas.layer(np.broadcast_to(canvas.rgb(INK), (H, W, 3)).copy(), birds))

with p.step(13):
    p.add("Paper texture", finish.grain(W, H, amount=0.02, size=1.5, seed=3), blend="overlay", opacity=0.35)
    p.add("Soft vignette", finish.vignette(W, H, amount=0.18, radius=0.85), blend="multiply")

with p.step(14):
    p.note("Inspect: the gag reads at thumbnail size (cat eyes -> rod -> fish), every shape outlined, cel shadows "
           "all on the lower right, boat sits in the water (hull cut by the waterline)")
    p.finish()
