"""Request: "Pick a photo from the internet and edit it like a professional" -> EDIT 2: turn a sunny sepia photo
of a 1938 coupe into a rainy-night neo-noir movie poster.

Source photo: classic car "Farmer Boy" by Gabe Rodriguez, Unsplash (https://unsplash.com/photos/eLUegVAjN7s),
Unsplash License, fetched via picsum.photos id 111. Title font: Bebas Neue (SIL Open Font License),
github.com/google/fonts.

Workflow: day-for-night grade (exposure, blue balance, crushed sky) -> night sky replacement via a magic-wand
style mask -> lit shop windows -> headlights with bloom and beams -> red neon spill -> wet-asphalt
reflections -> rain -> poster typography. No generative AI.
Run: python pipelines/edit_vintage_car_noir_poster.py
"""


import cv2
import numpy as np
from _photo_edit import ROOT, PhotoEdit, download

from image_studio.paint import canvas, finish, noise, scene

photo = download("https://picsum.photos/id/111/2000/1207", "unsplash_gabe-rodriguez_classic-car.jpg")
FONTS = ROOT / "projects" / "_inputs" / "fonts"
BEBAS = FONTS / "BebasNeue-Regular.ttf"
if not BEBAS.exists():
    import requests
    FONTS.mkdir(parents=True, exist_ok=True)
    BEBAS.write_bytes(requests.get("https://raw.githubusercontent.com/google/fonts/main/ofl/bebasneue/"
                                   "BebasNeue-Regular.ttf", timeout=60).content)

e = PhotoEdit(
    "Edit a downloaded vintage car photo into a rainy night noir movie poster",
    plan=[
        "Open the photo as a locked original and duplicate a working copy",
        "Study night street references: sodium and neon colours, wet asphalt mirrors lights as long vertical streaks",
        "Day-for-night: drop exposure, cool the shadows, keep the chrome highlights as moonlight",
        "Select the bright sky with a magic-wand style flood fill and replace it with a deep night sky",
        "Light the shop windows of the building with warm interior light",
        "Switch on the headlights and parking light: hot core, bloom and soft beams",
        "Add red neon spill from the shop front onto the right side of the car",
        "Make the asphalt wet: darker, glossy sheen and long vertical reflections of every light",
        "Paint two layers of rain streaks at different depths plus a light mist",
        "Typography: film title, tagline and credit block laid out in the empty night sky",
        "Final grade: teal-and-red split tone, contrast curve, vignette and film grain",
        "Preview, inspect light sources versus reflections and text legibility; fix and export",
    ],
    photo=photo, name="Edit - Vintage car noir poster",
    credit={"title": "Classic car (Farmer Boy)", "author": "Gabe Rodriguez",
            "url": "https://unsplash.com/photos/eLUegVAjN7s", "license": "Unsplash License"}, seed=5)

W, H = e.W, e.H
img = e.photo[..., :3]
lum = canvas.luminance(img)
ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
HEAD = [(1160, 512, 62), (1585, 446, 52), (1855, 698, 46), (1890, 498, 20)]   # x, y, radius

e.step(1)
e.duplicate_original("Photo (working copy)")

e.step(2)
e.note("Night street look: light sources are the brightest, most saturated elements; wet roads reflect them as "
       "vertical streaks directly below the source; rain is visible only where backlit.")

e.step(3)
e.adjust("Night · desaturate sepia", "hue_saturation", {"saturation": -0.55})
e.adjust("Night · exposure", "exposure", {"ev": -1.55, "gamma": 0.9})
e.adjust("Night · blue balance", "color_balance",
         {"shadows": [-0.12, 0.0, 0.18], "midtones": [-0.10, 0.02, 0.14], "highlights": [-0.06, 0.04, 0.10]})

e.step(4)
bright = (cv2.GaussianBlur(lum, (0, 0), 2) > 0.74).astype(np.uint8)
n, lab = cv2.connectedComponents(bright)
sky_ids = {lab[40, 60], lab[20, 900]} - {0}
sky = np.isin(lab, list(sky_ids)).astype(np.float32)
sky = cv2.morphologyEx(sky, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
sky = np.clip(cv2.GaussianBlur(cv2.dilate(sky, np.ones((5, 5), np.uint8)), (0, 0), 2.0), 0, 1)
night = scene.sky(W, H, horizon_y=700, colors=["#05070f", "#0d1830", "#1b2d4a", "#2c3d55"],
                  sun=(300, 520), sun_color="#3a4c68", sun_glow=0.5, glow_radius=0.35)
stars = np.zeros((H, W), np.float32)
rng = e.p.rng(1)
for _ in range(260):
    x, y = rng.integers(0, W), rng.integers(0, 700)
    stars[y, x] = rng.uniform(0.3, 1.0)
stars = cv2.GaussianBlur(stars, (0, 0), 0.7) * 3
night[..., :3] = np.clip(night[..., :3] + stars[..., None] * 0.6 * (1 - ys / 700)[..., None].clip(0, 1), 0, 1)
e.add("Night sky", night)
e.mask_from_array("Night sky", sky)
e.preview("night_base")

e.step(5)
bpoly = np.array([(820, 0), (2000, 0), (2000, 360), (1700, 360), (1560, 330), (1480, 290), (1080, 280),
                  (1040, 240), (900, 200), (820, 200)], np.int32)
building = np.zeros((H, W), np.float32)
cv2.fillPoly(building, [bpoly], 1.0)
building = cv2.GaussianBlur(building, (0, 0), 3) * (1 - sky)
e.adjust("Building · into shadow", "exposure", {"ev": -1.2}, mask=building)
dark_win = np.clip((0.42 - cv2.GaussianBlur(lum, (0, 0), 1.5)) / 0.18, 0, 1)
win_mask = cv2.GaussianBlur(dark_win * building, (0, 0), 1.2)
e.add("Shop window light", canvas.solid(W, H, "#ffb35c"), blend="color_dodge", opacity=0.55)
e.mask_from_array("Shop window light", win_mask * (0.5 + 0.5 * (ys > 220)))
e.add("Shop window glow", canvas.layer(np.broadcast_to(canvas.rgb("#ff9a45"), (H, W, 3)).copy(),
                                       cv2.GaussianBlur(win_mask, (0, 0), 18) * 0.7), blend="screen")

e.step(6)
core = np.zeros((H, W), np.float32)
bloom = np.zeros((H, W), np.float32)
for hx, hy, r in HEAD:
    d = np.hypot(xs - hx, ys - hy)
    core = np.maximum(core, np.clip(1.15 - d / r, 0, 1) ** 0.7)
    bloom = np.maximum(bloom, np.exp(-(d / (r * 3.2)) ** 2))
e.add("Headlight cores", canvas.layer(np.broadcast_to(canvas.rgb("#fff4d8"), (H, W, 3)).copy(), core),
      blend="screen")
e.add("Headlight bloom", canvas.layer(np.broadcast_to(canvas.rgb("#ffd99a"), (H, W, 3)).copy(), bloom * 0.85),
      blend="screen")
beam = np.zeros((H, W), np.float32)
for hx, hy, r in HEAD[:3]:
    ang = np.arctan2(ys - hy, xs - hx)
    d = np.hypot(xs - hx, ys - hy)
    cone = np.exp(-((ang - np.deg2rad(28)) / 0.32) ** 2) * np.exp(-d / 900) * (d > r)
    beam = np.maximum(beam, cone)
e.add("Headlight beams", canvas.layer(np.broadcast_to(canvas.rgb("#ffe2b0"), (H, W, 3)).copy(),
                                      cv2.GaussianBlur(beam, (0, 0), 6) * 0.22), blend="screen")

e.step(7)
spill = np.clip((xs - 1300) / 700, 0, 1) * np.clip(1 - np.abs(ys - 650) / 650, 0, 1)
e.add("Neon spill (red)", canvas.layer(np.broadcast_to(canvas.rgb("#ff2a4f"), (H, W, 3)).copy(), spill * 0.85),
      blend="soft_light")
rim = np.clip((xs - 1450) / 550, 0, 1) * np.clip((lum - 0.45) / 0.3, 0, 1) * (1 - sky)
e.add("Neon on chrome", canvas.layer(np.broadcast_to(canvas.rgb("#ff3d6e"), (H, W, 3)).copy(), rim * 0.6),
      blend="screen")
neon = np.zeros((H, W), np.float32)
cv2.rectangle(neon, (1700, 300), (1990, 318), 1.0, -1)          # neon tube along the awning edge
e.add("Neon tube", canvas.layer(np.broadcast_to(canvas.rgb("#ff6b8a"), (H, W, 3)).copy(),
                                np.clip(cv2.GaussianBlur(neon, (0, 0), 2) * 1.5 + cv2.GaussianBlur(neon, (0, 0), 25) * 2, 0, 1)),
      blend="screen")
e.preview("lights")

e.step(8)
ground_poly = np.array([(0, 760), (150, 860), (300, 950), (560, 1080), (800, 1100), (1000, 1160), (1100, 1172),
                        (1400, 1120), (1700, 1012), (1920, 910), (1945, 870), (1915, 640), (2000, 610),
                        (2000, 1207), (0, 1207)], np.int32)
ground = np.zeros((H, W), np.float32)
cv2.fillPoly(ground, [ground_poly], 1.0)
ground = cv2.GaussianBlur(ground, (0, 0), 6)
e.adjust("Wet asphalt · darker", "curves", {"points": [[0, 0], [90, 60], [200, 170], [255, 235]]}, mask=ground)
streaks = np.zeros((H, W), np.float32)
streak_col = np.zeros((H, W, 3), np.float32)
for (hx, _hy, r), col in zip(HEAD + [(1850, 309, 30), (1760, 309, 30)],
                            ["#ffe7b8", "#ffe7b8", "#ffd9a0", "#ffd9a0", "#ff5a7a", "#ff5a7a"]):
    g = np.exp(-((xs - hx) / (r * 0.35)) ** 2) * np.exp(-np.clip(ys - 980, 0, None) / 200) * np.clip((ys - 960) / 40, 0, 1)
    streaks = np.maximum(streaks, g)
    streak_col += g[..., None] * canvas.rgb(col)
streak_col /= np.maximum(streak_col.max(axis=2, keepdims=True), 1e-3)
wob = (noise.fbm(W, H, period=14, octaves=3, seed=3) - 0.5) * 10
streaks = cv2.remap(streaks, (xs + wob).astype(np.float32), ys, cv2.INTER_LINEAR)
e.add("Wet reflections", canvas.layer(streak_col, np.clip(streaks * ground * 0.7, 0, 1)), blend="screen")
sheen = noise.fbm(W, H, period=60, octaves=4, seed=9)
e.add("Wet sheen", canvas.layer(np.broadcast_to(canvas.rgb("#5e7fa8"), (H, W, 3)).copy(),
                                np.clip((sheen - 0.45) * 2, 0, 1) * ground * 0.35), blend="screen")

e.step(9)
for k, (count, length, width, op, ang) in enumerate([(4200, 34, 1.0, 0.30, 76), (700, 80, 2.0, 0.16, 74)]):
    rain = np.zeros((H, W), np.float32)
    rng = e.p.rng(20 + k)
    pts = np.stack([rng.integers(0, W, count), rng.integers(-100, H, count)], 1)
    dx, dy = np.cos(np.deg2rad(ang)) * length, np.sin(np.deg2rad(ang)) * length
    for x, y in pts:
        cv2.line(rain, (int(x), int(y)), (int(x + dx), int(y + dy)), float(rng.uniform(0.4, 1.0)),
                 int(width), cv2.LINE_AA)
    rain = cv2.GaussianBlur(rain, (0, 0), 0.6 + k)
    backlit = 0.35 + 0.9 * cv2.GaussianBlur(bloom + win_mask * 0.5 + spill * 0.3, (0, 0), 40)
    e.add(f"Rain layer {k + 1}", canvas.layer(np.broadcast_to(canvas.rgb("#cfe0ff"), (H, W, 3)).copy(),
                                              np.clip(rain * backlit * op * 2.2, 0, 1)), blend="screen")
e.add("Mist", scene.haze(W, H, horizon_y=820, color="#4a5f80", strength=0.35, band=0.25, seed=4),
      blend="screen", opacity=0.45)

e.step(11)
e.adjust("Grade · contrast", "curves", {"points": [[0, 6], [60, 40], [128, 120], [200, 214], [255, 252]]})
e.adjust("Grade · teal shadows / warm highlights", "color_balance",
         {"shadows": [-0.06, 0.02, 0.08], "highlights": [0.06, 0.0, -0.04]})
e.add("Vignette", finish.vignette(W, H, amount=0.55, radius=0.7), blend="multiply")
e.add("Film grain", finish.grain(W, H, amount=0.05, seed=2), blend="overlay", opacity=0.45)

e.step(10)
title = e.ed.create_text_layer(e.doc, "LAST RIDE\nTO NOWHERE", x=70, y=60, font=str(BEBAS), size=190,
                               color="#f2ede4", line_spacing=0.86, name="Title")["layer_id"]
e.ed.add_layer_effect(e.doc, title, "outer_glow", {"color": "#ff3d6e", "size": 26, "opacity": 0.45})
tag = e.ed.create_text_layer(e.doc, "SOME ROADS ONLY OPEN AFTER MIDNIGHT", x=78, y=398, font=str(BEBAS), size=44,
                             color="#ff6b8a", name="Tagline")["layer_id"]
e.ed.add_layer_effect(e.doc, tag, "drop_shadow", {"color": "#000000", "opacity": 0.8})
e.ed.create_text_layer(e.doc, "A FILM SHOT ON A RAINY NIGHT  ·  STARRING THE 1938 COUPE  ·  MUSIC BY THE STREET",
                       x=80, y=1150, font=str(BEBAS), size=30, color="#b8c2d6", name="Credits")

e.step(12)
e.note("Inspect: every reflection sits under its light source; rain brightest near lights; title readable")
e.finish()
