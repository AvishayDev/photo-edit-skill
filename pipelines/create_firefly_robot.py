"""Request: "Create an image from scratch - anything you imagine" -> CREATION 1: a Pixar-style 3D-animation
character: "Pip", a little round robot sitting on a mossy log at dusk, holding a jar of fireflies.

Everything is painted with the engine (shape masks -> rounded-form shading with a key, ambient and rim light,
glow layers, bokeh, depth of field). No photo and no generative model is used.
Run: python pipelines/create_firefly_robot.py
"""

import cv2
import numpy as np

from image_studio.paint import brush, canvas, finish, noise, scene, shading, shapes
from image_studio.pipeline import Pipeline

W, H = 1600, 1000
HORIZON = 600
LOG_TOP = 772
CX = 765                                  # character centre line
JAR = (765, 668)                          # the jar of fireflies is the warm key light
MOON = (250, 150)
AMBIENT = "#4c4f8c"                       # dusk sky fill (violet-blue)
RIM = "#9cc0ff"                           # moonlight rim from back-left

p = Pipeline(
    "Pixar-style character: a little robot with a jar of fireflies on a mossy log at dusk",
    plan=[
        "Search the library and knowledge base for character, glow, bokeh and dusk-light patterns",
        "Study 3D-animation character design: big head, huge eyes, simple rounded volumes, appeal",
        "Study animated-film lighting: warm practical key light, cool rim, coloured ambient, soft shadows",
        "Define composition: hero centred low, rule-of-thirds moon, shallow depth of field, 16:10",
        "Paint the dusk sky gradient, crescent moon and soft clouds",
        "Paint far and mid forest silhouettes and a meadow, blurred for depth of field",
        "Paint the mossy log the robot sits on with bark, moss and two glowing mushrooms",
        "Build the robot from rounded volumes: feet, legs, body, belly panel, arms, head, ears, antenna",
        "Shade every volume with the jar key light from below, violet ambient and blue moon rim",
        "Paint the face screen: glossy visor, big glowing eyes with catchlights, smile and cheek blush",
        "Paint the glass jar with fireflies inside, glass highlights and its warm light spill",
        "Ground the character: contact shadows on the log and warm bounce light",
        "Add fireflies as bokeh in front of and behind the character",
        "Foreground grass out of focus and a final grade: bloom, warm-cool split, vignette, grain",
        "Render previews, inspect appeal, readability of the silhouette, light consistency; export",
    ],
    size=(W, H), name="Create - Firefly robot (3D animation style)", seed=21)

ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)


def solid_layer(color, alpha):
    return canvas.layer(np.broadcast_to(canvas.rgb(color), (H, W, 3)).copy(), np.clip(alpha, 0, 1))


def form(mask, color, *, key_from=JAR, key_el=-25, key_color="#ffcf7a", key=1.0, depth=40, spec=0.35,
         shininess=30, rim=0.9, occlusion=0.3, gradient=None):
    """Shade a mask as a rounded 3D volume: warm key toward the jar, violet ambient, blue moon rim."""
    base = np.broadcast_to(canvas.rgb(color), (H, W, 3)).copy()
    if gradient is not None:                                   # (top colour, bottom colour) for painted variation
        ys_m = ys[mask > 0.5]
        if ys_m.size:
            t = np.clip((ys - ys_m.min()) / max(np.ptp(ys_m), 1), 0, 1)[..., None]
            base = canvas.rgb(gradient[0]) * (1 - t) + canvas.rgb(gradient[1]) * t
    m_ys, m_xs = np.nonzero(mask > 0.5)
    cx, cy = (m_xs.mean(), m_ys.mean()) if m_xs.size else (CX, 500)
    az = float(np.degrees(np.arctan2(-(key_from[1] - cy), key_from[0] - cx)))  # screen angle toward the key
    az = 90 + np.clip(az, -60, 60) * 0.5 if abs(key_from[0] - cx) < 260 else az
    h = shading.height_from_mask(mask, blur=2.0)
    lit = shading.shade(base, mask, azimuth=az, elevation=key_el, key_color=key_color, ambient_color=AMBIENT,
                        ambient=0.55, wrap=0.5, depth=depth, height=h, specular=spec, shininess=shininess,
                        occlusion=occlusion)
    lit = lit * (0.55 + 0.45 * key)
    n = shading.normals(h, depth)
    mdir = np.array([-0.75, -0.66], np.float32)                 # moon is up-left behind the robot
    edge = (1 - np.clip(n[..., 2], 0, 1)) ** 1.6
    side = np.clip(n[..., 0] * mdir[0] + n[..., 1] * mdir[1], 0, 1)
    lit = lit + canvas.rgb(RIM) * (edge * side * rim)[..., None] * 0.8
    return canvas.layer(np.clip(lit, 0, 1), mask)


with p.step(1):
    p.note("Library: no character/robot recipes yet (only tiger/peacock); reused knowledge: lighting/natural-light "
           "(warm key / cool fill), techniques/cinematic-color-grading.")
with p.step(2):
    p.note("Appeal in 3D-animation design: head ~45% of body height, eyes ~1/3 of face width, simple primary "
           "volumes, slight head tilt for curiosity, soft rounded silhouettes, no sharp corners.")
with p.step(3):
    p.note("Animated-film dusk lighting: a practical (the jar) as warm key from below-front, cool moonlight rim "
           "separating the silhouette, saturated violet ambient, glowing bokeh for depth.")
with p.step(4):
    p.note(f"Canvas {W}x{H}, horizon {HORIZON}, log top {LOG_TOP}, character centre x={CX}, moon {MOON}")

with p.step(5):
    p.add("Dusk sky", scene.sky(W, H, horizon_y=HORIZON + 40,
                                colors=["#141634", "#2c2d66", "#6a4a8c", "#d77a8a", "#ffb784"],
                                positions=[0, 0.35, 0.65, 0.85, 1.0], sun=(1250, HORIZON + 20),
                                sun_color="#ffc78f", sun_glow=0.6, glow_radius=0.35), group="Environment")
    stars = np.zeros((H, W), np.float32)
    rng = p.rng(3)
    for _ in range(180):
        x, y = rng.integers(0, W), rng.integers(0, 380)
        stars[y, x] = rng.uniform(0.4, 1)
    p.add("Stars", solid_layer("#ffffff", cv2.GaussianBlur(stars, (0, 0), 0.8) * 4 * (1 - ys / 420).clip(0, 1)),
          group="Environment", blend="screen")
    moon = shapes.ellipse(W, H, *MOON, 46, 46) - shapes.ellipse(W, H, MOON[0] + 22, MOON[1] - 10, 44, 44)
    moon = np.clip(moon, 0, 1)
    p.add("Crescent moon", solid_layer("#fff4d6", moon), group="Environment")
    p.add("Moon glow", solid_layer("#a9b8ff", np.exp(-(np.hypot(xs - MOON[0], ys - MOON[1]) / 170) ** 2) * 0.45),
          group="Environment", blend="screen")
    cl = scene.clouds(W, H, top=120, bottom=520, coverage=0.32, period=520, color="#f3a0a0", shadow="#3b3570",
                      light_from=(1250, HORIZON), softness=0.35, stretch=3.5, seed=6)
    p.add("Clouds", canvas.blur(cl, 4), group="Environment", opacity=0.55)

with p.step(6):
    far = np.zeros((H, W), np.float32)
    rng = p.rng(5)
    for x in np.linspace(-40, W + 40, 34):
        x += rng.uniform(-20, 20)
        top = HORIZON - rng.uniform(60, 190)
        far = np.maximum(far, shapes.polygon(W, H, [(x - 38, HORIZON + 20), (x, top), (x + 38, HORIZON + 20)]))
    far = np.maximum(far, (ys > HORIZON - 5).astype(np.float32))
    p.add("Far pines", solid_layer("#3c3d74", cv2.GaussianBlur(far, (0, 0), 5)),
          group="Environment")
    mid = np.zeros((H, W), np.float32)
    for x in [60, 230, 1290, 1480, 1580]:
        x += rng.uniform(-30, 30)
        top = HORIZON - rng.uniform(260, 380)
        for k in range(5):
            yk = top + k * 70
            wk = 50 + k * 34
            mid = np.maximum(mid, shapes.polygon(W, H, [(x - wk, yk + 110), (x, yk), (x + wk, yk + 110)]))
        mid = np.maximum(mid, shapes.capsule(W, H, (x, top + 300), (x, HORIZON + 120), 14))
    p.add("Mid pines", solid_layer("#262651", cv2.GaussianBlur(mid, (0, 0), 7)), group="Environment")
    meadow = scene.ground(W, H, horizon_y=HORIZON, near="#1d3340", far="#4a4a7a", texture=0.4, period=0.8,
                          detail_colors=["#16283a", "#2a4752", "#3d5a63"], seed=p.seed)
    meadow = canvas.blur(meadow, 4)
    p.add("Meadow", meadow, group="Environment")
    p.add("Horizon haze", scene.haze(W, H, horizon_y=HORIZON + 10, color="#e08f9a", strength=0.45, band=0.07,
                                     seed=2), group="Environment", blend="screen")
    p.preview("environment")

with p.step(7):
    log_mask = shapes.polygon(W, H, [(150, LOG_TOP + 20), (300, LOG_TOP - 4), (1250, LOG_TOP + 6),
                                     (1460, LOG_TOP + 30), (1480, LOG_TOP + 150), (1300, LOG_TOP + 190),
                                     (200, LOG_TOP + 185), (120, LOG_TOP + 120)], smooth=True)
    bark = noise.fbm(W, H, period=26, octaves=4, seed=8)
    bark_lines = 0.5 + 0.5 * np.sin(ys * 0.11 + noise.fbm(W, H, period=90, octaves=3, seed=4) * 9)
    log_col = canvas.ramp(np.clip(bark * 0.6 + bark_lines * 0.4, 0, 1), ["#2a1a14", "#5a3824", "#8a5a36"])
    log_lit = shading.shade(log_col, log_mask, azimuth=90, elevation=10, key_color="#ffcf8a",
                            ambient_color=AMBIENT, ambient=0.6, depth=60, occlusion=0.45)
    log_lit *= (0.55 + 0.6 * np.exp(-(np.hypot(xs - JAR[0], (ys - JAR[1]) * 1.4) / 420) ** 2))[..., None]
    p.add("Mossy log", canvas.layer(log_lit, log_mask), group="Log")
    end = shapes.ellipse(W, H, 1440, LOG_TOP + 88, 52, 82)
    rings = 0.5 + 0.5 * np.sin(np.hypot(xs - 1440, (ys - LOG_TOP - 88) * 0.63) * 0.5)
    end_col = canvas.ramp(rings * 0.5 + noise.fbm(W, H, 20, 3, seed=1) * 0.5, ["#6e4a2e", "#b98a5a", "#d9b07a"])
    p.add("Log end grain", canvas.layer(end_col * 0.7, end), group="Log")
    moss_n = noise.fbm(W, H, period=30, octaves=5, seed=12)
    moss = log_mask * np.clip((LOG_TOP + 55 - ys) / 40, 0, 1) * np.clip((moss_n - 0.35) * 4, 0, 1)
    moss_col = canvas.ramp(moss_n, ["#1f4a2a", "#3f7a36", "#7fb04a"])
    moss_lit = moss_col * (0.6 + 0.8 * np.exp(-(np.hypot(xs - JAR[0], ys - JAR[1]) / 380) ** 2))[..., None]
    p.add("Moss", canvas.layer(np.clip(moss_lit, 0, 1), moss), group="Log")
    for (mx, my, s, col) in [(330, LOG_TOP + 8, 1.0, "#ff9ad0"), (375, LOG_TOP + 14, 0.7, "#ffb0dd"),
                             (1180, LOG_TOP + 16, 0.85, "#9af0ff")]:
        cap = shapes.ellipse(W, H, mx, my - 34 * s, 30 * s, 18 * s)
        cap = np.clip(cap - shapes.ellipse(W, H, mx, my - 22 * s, 34 * s, 10 * s) * 0.0, 0, 1)
        stem = shapes.capsule(W, H, (mx, my - 30 * s), (mx + 2, my), 7 * s, 9 * s)
        p.add(f"Mushroom stem {mx}", form(stem, "#efe3d0", rim=0.5, spec=0.1), group="Log")
        p.add(f"Mushroom cap {mx}", form(cap, col, key_el=30, spec=0.6, rim=0.6), group="Log")
        p.add(f"Mushroom glow {mx}", solid_layer(col, np.exp(-(np.hypot(xs - mx, ys - my + 30 * s) / (60 * s)) ** 2)
                                                 * 0.55), group="Log", blend="screen")

with p.step(8):
    feet = [shapes.ellipse(W, H, 690, LOG_TOP - 6, 58, 30), shapes.ellipse(W, H, 845, LOG_TOP - 2, 58, 30)]
    legs = [shapes.capsule(W, H, (705, 690), (695, LOG_TOP - 18), 24, 22),
            shapes.capsule(W, H, (825, 690), (840, LOG_TOP - 14), 24, 22)]
    body = shapes.ellipse(W, H, CX, 618, 138, 128)
    belly = shapes.ellipse(W, H, CX, 640, 92, 80)
    arm_l = shapes.bent_capsule(W, H, [(648, 585), (630, 640), (676, 676)], [26, 24, 22])
    arm_r = shapes.bent_capsule(W, H, [(882, 585), (902, 640), (856, 676)], [26, 24, 22])
    hand_l = shapes.ellipse(W, H, 690, 676, 30, 34, angle=-20)
    hand_r = shapes.ellipse(W, H, 842, 676, 30, 34, angle=20)
    neck = shapes.capsule(W, H, (CX, 520), (CX, 470), 46)
    head = shapes.ellipse(W, H, CX, 388, 196, 152, angle=-6)
    ear_l = shapes.ellipse(W, H, 572, 405, 30, 44, angle=-6)
    ear_r = shapes.ellipse(W, H, 958, 384, 30, 44, angle=-6)
    antenna = shapes.capsule(W, H, (800, 245), (838, 168), 5, 4)
    bulb = shapes.ellipse(W, H, 842, 156, 17, 17)
    TEAL = ("#6fdbe0", "#2f98a6")

with p.step(9):
    g = "Pip the robot"
    for i, f in enumerate(feet):
        p.add(f"Foot {i + 1}", form(f, "#2f6f78", key_el=20, spec=0.5), group=g)
    for i, lg in enumerate(legs):
        p.add(f"Leg {i + 1}", form(lg, "#8a99a8", spec=0.7, shininess=40, depth=25), group=g)
    p.add("Body", form(body, "#5cc8d0", gradient=TEAL, key_el=0, spec=0.45, depth=55), group=g)
    p.add("Belly panel", form(belly, "#f3e7c9", key_el=0, spec=0.3, depth=25, rim=0.2), group=g)
    dial = shapes.ellipse(W, H, CX - 40, 600, 13, 13)
    p.add("Belly dial", form(dial, "#f08a4b", spec=0.8, depth=10, rim=0.1), group=g)
    p.add("Neck", form(neck, "#7f8fa0", spec=0.6, depth=20), group=g)
    p.add("Ear left", form(ear_l, "#f39a4e", key_el=-10, spec=0.6, depth=25), group=g)
    p.add("Ear right", form(ear_r, "#f39a4e", key_el=-10, spec=0.6, depth=25), group=g)
    p.add("Antenna", form(antenna, "#9aa7b4", spec=0.4, depth=6, rim=0.6), group=g)
    p.add("Head", form(head, "#66d2da", gradient=("#8aeaf0", "#3aa0ae"), key_el=-30, spec=0.55, shininess=26,
                       depth=70), group=g)
    p.add("Bulb", solid_layer("#ffe07a", bulb), group=g)
    p.add("Bulb glow", solid_layer("#ffc94f", np.exp(-(np.hypot(xs - 842, ys - 156) / 70) ** 2) * 0.9), group=g,
          blend="screen")
    p.preview("robot_volumes")

with p.step(10):
    screen = shapes.ellipse(W, H, CX + 5, 398, 150, 104, angle=-6)
    scr_col = canvas.ramp(np.clip((ys - 300) / 200, 0, 1), ["#1d2c4a", "#0c1426"])
    p.add("Face screen", canvas.layer(scr_col, screen), group=g)
    gloss = shapes.ellipse(W, H, CX - 40, 335, 105, 34, angle=-10) * screen
    p.add("Screen gloss", solid_layer("#bfe8ff", cv2.GaussianBlur(gloss, (0, 0), 6) * 0.28),
          group=g, blend="screen")
    eyes = np.zeros((H, W), np.float32)
    eye_glow = np.zeros((H, W), np.float32)
    for ex, ey in [(712, 392), (836, 378)]:
        e_mask = shapes.ellipse(W, H, ex, ey, 36, 48, angle=-6)
        lid = shapes.ellipse(W, H, ex, ey + 62, 60, 30, angle=-6)          # happy lower lid
        e_mask = np.clip(e_mask - lid, 0, 1)
        eyes = np.maximum(eyes, e_mask)
        eye_glow = np.maximum(eye_glow, np.exp(-(np.hypot(xs - ex, ys - ey) / 70) ** 2))
    eye_col = canvas.ramp(np.clip((ys - 340) / 90, 0, 1), ["#e8ffff", "#7ff1ff", "#2bc4f0"])
    p.add("Eye glow", solid_layer("#56dcff", eye_glow * screen * 0.6), group=g, blend="screen")
    p.add("Eyes", canvas.layer(eye_col, eyes), group=g)
    catch = np.zeros((H, W), np.float32)
    for ex, ey in [(698, 368), (822, 354)]:
        catch = np.maximum(catch, shapes.ellipse(W, H, ex, ey, 10, 12))
        catch = np.maximum(catch, shapes.ellipse(W, H, ex + 22, ey + 22, 4, 4))
    p.add("Eye catchlights", solid_layer("#ffffff", catch), group=g)
    smile = shapes.polyline(W, H, [(752, 452), (770, 462), (790, 458), (806, 446)], 6)
    p.add("Smile", solid_layer("#8ff4ff", cv2.GaussianBlur(smile, (0, 0), 0.8)), group=g)
    blush = np.maximum(shapes.ellipse(W, H, 676, 444, 26, 12, feather=6), shapes.ellipse(W, H, 870, 430, 26, 12,
                                                                                         feather=6))
    p.add("Cheek blush", solid_layer("#ff7fb0", blush * 0.75 * screen), group=g, blend="screen")

with p.step(11):
    jx, jy = JAR
    jar = shapes.polygon(W, H, [(jx - 58, jy - 62), (jx + 58, jy - 62), (jx + 62, jy + 52), (jx + 50, jy + 70),
                                (jx - 50, jy + 70), (jx - 62, jy + 52)], smooth=True)
    lid = shapes.ellipse(W, H, jx, jy - 66, 52, 14)
    lid_band = shapes.capsule(W, H, (jx - 50, jy - 78), (jx + 50, jy - 78), 10)
    p.add("Jar warm fill", solid_layer("#ffb34a", jar * 0.35), group=g, blend="screen")
    flies = np.zeros((H, W), np.float32)
    rng = p.rng(9)
    for _ in range(14):
        fx_, fy = jx + rng.uniform(-42, 42), jy + rng.uniform(-40, 55)
        flies = np.maximum(flies, np.exp(-(np.hypot(xs - fx_, ys - fy) / rng.uniform(3, 6)) ** 2))
    p.add("Fireflies in jar", solid_layer("#fff3a0", flies * jar), group=g)
    p.add("Firefly glow in jar", solid_layer("#ffd25a", cv2.GaussianBlur(flies * jar, (0, 0), 8)
                                             * 3), group=g, blend="screen")
    edge = np.clip(jar - cv2.erode(jar, np.ones((9, 9), np.uint8)), 0, 1)
    p.add("Glass edges", solid_layer("#fff1d0", edge * 0.55), group=g, blend="screen")
    streak = shapes.capsule(W, H, (jx - 38, jy - 40), (jx - 34, jy + 40), 6) * jar
    p.add("Glass highlight", solid_layer("#ffffff", cv2.GaussianBlur(streak, (0, 0), 2) * 0.7),
          group=g, blend="screen")
    p.add("Jar lid", form(np.maximum(lid, lid_band), "#c08a4a", key_el=40, spec=0.6, depth=10), group=g)
    p.add("Hand left", form(hand_l, "#f39a4e", key_el=0, spec=0.5, depth=25), group=g)
    p.add("Hand right", form(hand_r, "#f39a4e", key_el=0, spec=0.5, depth=25), group=g)
    p.add("Arm left", form(arm_l, "#58bfb1", gradient=TEAL, spec=0.4, depth=22), group=g)
    p.add("Arm right", form(arm_r, "#58bfb1", gradient=TEAL, spec=0.4, depth=22), group=g)
    # arms behind the hands: move arm layers below the hands by re-adding hands on top (simple layer order)
    p.add("Hand left (front)", form(hand_l, "#f39a4e", key_el=0, spec=0.5, depth=25), group=g)
    p.add("Hand right (front)", form(hand_r, "#f39a4e", key_el=0, spec=0.5, depth=25), group=g)
    spill = np.exp(-(np.hypot(xs - jx, (ys - jy) * 1.15) / 260) ** 2)
    p.add("Jar light spill", solid_layer("#ffb85c", spill * 0.55), blend="soft_light")
    p.add("Jar light glow", solid_layer("#ffc76a", np.exp(-(np.hypot(xs - jx, ys - jy) / 120) ** 2) * 0.5),
          blend="screen")

with p.step(12):
    cs = shapes.ellipse(W, H, 768, LOG_TOP + 12, 210, 22, feather=12)
    p.add("Contact shadow", solid_layer("#120a18", cs * 0.65), group="Log", blend="multiply")
    p.add("Warm bounce on log", solid_layer("#ffae5c", shapes.ellipse(W, H, 768, LOG_TOP + 40, 260, 60, feather=30)
                                            * log_mask * 0.5), group="Log", blend="screen")
    p.preview("character")

with p.step(13):
    bokeh = np.zeros((H, W), np.float32)
    sharp = np.zeros((H, W), np.float32)
    rng = p.rng(13)
    for _ in range(55):
        x, y = rng.uniform(0, W), rng.uniform(300, 900)
        if abs(x - CX) < 260 and 150 < y < 800:
            continue
        r = rng.uniform(6, 20)
        bokeh = np.maximum(bokeh, shapes.ellipse(W, H, x, y, r, r, feather=2) * rng.uniform(0.3, 0.8))
    for _ in range(26):
        x, y = rng.uniform(80, W - 80), rng.uniform(160, 760)
        if abs(x - CX) < 230 and 220 < y < 780:
            continue
        sharp = np.maximum(sharp, np.exp(-(np.hypot(xs - x, ys - y) / rng.uniform(2.5, 4)) ** 2))
    p.add("Firefly bokeh (far)", solid_layer("#ffd76a", bokeh), blend="screen", opacity=0.7)
    p.add("Fireflies (near)", solid_layer("#fff2a8", sharp), blend="screen")
    p.add("Firefly halos", solid_layer("#ffc94a", cv2.GaussianBlur(sharp, (0, 0), 10) * 4),
          blend="screen", opacity=0.8)
    fg = np.zeros((H, W), np.float32)
    big = np.zeros((H, W), np.float32)
    for x, y, r in [(110, 930, 46), (1500, 880, 60), (1380, 960, 34)]:
        big = np.maximum(big, shapes.ellipse(W, H, x, y, r, r, feather=3))
    p.add("Foreground bokeh", solid_layer("#ffcf6a", big * 0.35), blend="screen")

with p.step(14):
    gl = brush.grass(W, H, top=H - 60, bottom=H + 30, density=0.004, length=(40, 140),
                     colors=["#0d1a22", "#18303a", "#24443e"], thickness=6, seed=4, perspective=False)
    corners = np.clip((np.abs(xs - CX) - 450) / 200, 0, 1)
    gl[..., 3] *= corners
    p.add("Foreground grass (defocused)", canvas.blur(gl, 5))
    p.adjust("Grade · curves", "curves", {"points": [[0, 10], [64, 58], [128, 132], [200, 214], [255, 252]]})
    p.adjust("Grade · warm/cool split", "color_balance",
             {"shadows": [-0.02, -0.02, 0.06], "highlights": [0.05, 0.02, -0.04]})
    p.adjust("Grade · vibrance", "vibrance", {"amount": 0.12})
    p.add("Vignette", finish.vignette(W, H, amount=0.45, radius=0.75), blend="multiply")
    p.add("Grain", finish.grain(W, H, amount=0.025, seed=1), blend="overlay", opacity=0.3)

with p.step(15):
    p.note("Inspect: silhouette reads (head, eyes, jar), key light from the jar under the chin, blue rim on the "
           "left edges, feet grounded on the log, fireflies frame the hero")
    p.finish()
