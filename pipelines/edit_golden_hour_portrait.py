"""Request: "Pick a photo from the internet and edit it like a professional" -> EDIT 3: retouch a washed-out,
blue-cast field portrait into a warm golden-hour portrait.

Source photo: woman with daisies and sunglasses by Alexander Shustov, Unsplash
(https://unsplash.com/photos/AHBiSKaENwc), Unsplash License, fetched via picsum.photos id 64.

Workflow: dehaze/levels -> colour-cast correction -> subject selection (GrabCut, like "Select Subject") ->
golden sky behind the subject -> deeper background depth of field -> dodge & burn on the face -> warm hair rim
light -> sunset reflection painted into the sunglasses -> sun flare -> grade. No generative AI.
Run: python pipelines/edit_golden_hour_portrait.py
"""

import cv2
import numpy as np
from _photo_edit import PhotoEdit, download

from image_studio.core import fx
from image_studio.paint import canvas, finish, scene

photo = download("https://picsum.photos/id/64/2000/1333", "unsplash_alexander-shustov_portrait.jpg")

e = PhotoEdit(
    "Retouch a washed-out field portrait into a warm golden-hour portrait",
    plan=[
        "Open the photo as a locked original and duplicate a working copy",
        "Study golden-hour portrait references: low sun behind the subject, warm rim on hair, flare, rich blacks",
        "Select the subject (hair, face, daisies, shirt) with GrabCut seeded by a hand-drawn region",
        "Dehaze: reset the black point and add contrast so the image stops looking milky",
        "Correct the blue-magenta cast in hair and shadows and warm the white balance",
        "Replace the pale sky behind her with a golden-hour gradient and sun glow, masked around the subject",
        "Deepen depth of field: extra lens blur on the background only, warmer field",
        "Dodge and burn the face: lift the face gently, shape cheek and jaw shadows, keep skin natural",
        "Paint a warm rim light on hair and shoulder edges from the sun direction (top right)",
        "Paint the sunset and field reflected in the sunglasses with a glint",
        "Add sun haze and a subtle lens flare along the sun-to-centre axis",
        "Make the daisies pop with clarity and a touch of brightness",
        "Final grade: warm split tone, gentle S-curve, vignette, fine grain",
        "Preview, inspect edges around hair and flowers and skin tone; fix and export",
    ],
    photo=photo, name="Edit - Golden hour portrait",
    credit={"title": "Woman with daisies", "author": "Alexander Shustov",
            "url": "https://unsplash.com/photos/AHBiSKaENwc", "license": "Unsplash License"}, seed=8)

W, H = e.W, e.H
img = e.photo[..., :3]
ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
SUN = (1860, 260)

e.step(1)
e.duplicate_original("Photo (working copy)")

e.step(2)
e.note("Golden hour: sun low behind/side of the subject -> warm rim on hair, lifted warm haze near the sun, "
       "skin in soft reflected light; references on Unsplash 'golden hour portrait'.")

e.step(3)
u8 = (img * 255).astype(np.uint8)
gc = np.full((H, W), cv2.GC_BGD, np.uint8)
cv2.fillPoly(gc, [np.array([(700, 520), (740, 330), (860, 200), (1000, 180), (1150, 230), (1250, 420), (1290, 560),
                            (1230, 680), (1180, 760), (1220, 950), (1400, 1080), (1420, 1333), (460, 1333),
                            (520, 1000), (640, 800), (700, 700)], np.int32)], cv2.GC_PR_FGD)
cv2.fillPoly(gc, [np.array([(850, 330), (1100, 300), (1180, 560), (1100, 760), (1150, 1000), (1250, 1250),
                            (600, 1300), (700, 950), (820, 700)], np.int32)], cv2.GC_FGD)
cv2.grabCut(u8, gc, None, np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_MASK)
subject = ((gc == 1) | (gc == 3)).astype(np.float32)
subject = cv2.GaussianBlur(subject, (0, 0), 1.5)
bg = 1 - subject

e.step(4)
e.adjust("Dehaze · levels", "levels", {"in_black": 38, "in_white": 252, "gamma": 1.0})
e.adjust("Dehaze · contrast", "curves", {"points": [[0, 0], [70, 60], [140, 140], [210, 218], [255, 255]]})

e.step(5)
e.adjust("Cast · remove blue", "color_balance",
         {"shadows": [0.10, 0.02, -0.14], "midtones": [0.08, 0.02, -0.10], "highlights": [0.04, 0.0, -0.06]})
e.adjust("Cast · subject purple to peach", "color_balance",
         {"shadows": [0.0, 0.06, -0.10], "midtones": [0.0, 0.07, -0.12], "highlights": [0.0, 0.03, -0.05]}, mask=subject)
e.adjust("Cast · hair to warm brown", "hue_saturation", {"saturation": -0.35},
         mask=subject * np.clip((520 - ys) / 300, 0, 1) * np.clip((0.55 - canvas.luminance(img)) * 4, 0, 1))
e.preview("corrected")

e.step(6)
sky_region = bg * np.clip((560 - ys) / 40, 0, 1)
sky = scene.sky(W, H, horizon_y=600, colors=["#f2c48e", "#f8d59e", "#fff0cc"], sun=SUN, sun_color="#fff2cf",
                sun_glow=0.9, glow_radius=0.30)
e.add("Golden sky", sky, opacity=0.85)
e.mask_from_array("Golden sky", cv2.GaussianBlur(sky_region, (0, 0), 3))

e.step(7)
comp = e.composite()
blurred = cv2.GaussianBlur(comp, (0, 0), 7)
e.add("Background depth blur", blurred)
e.mask_from_array("Background depth blur", np.clip(cv2.erode(bg, np.ones((7, 7), np.uint8)), 0, 1))
e.adjust("Field · warm", "color_balance", {"midtones": [0.08, 0.03, -0.08], "highlights": [0.06, 0.02, -0.06]},
         mask=bg * np.clip((ys - 560) / 80, 0, 1))
e.preview("background")

e.step(8)
face = np.exp(-(((xs - 1080) / 190) ** 2 + ((ys - 600) / 230) ** 2)) * subject
e.adjust("Dodge · face", "exposure", {"ev": 0.25}, mask=face)
burn = (np.exp(-(((xs - 900) / 120) ** 2 + ((ys - 700) / 160) ** 2)) +
        np.exp(-(((xs - 1080) / 160) ** 2 + ((ys - 860) / 70) ** 2))) * subject
e.adjust("Burn · cheek and jaw shadow", "exposure", {"ev": -0.3}, mask=np.clip(burn, 0, 1))
e.adjust("Skin · warm", "color_balance", {"midtones": [0.03, 0.02, -0.03]}, mask=face)

e.step(9)
cut = canvas.layer(img, subject)
rim = fx.rim_light(canvas.to_u8(cut), light_azimuth=30, width=5, color="#ffd9a0", intensity=0.55)
rim_f = canvas.from_u8(rim)
rim_f[..., 3] *= np.clip(1.2 - np.hypot(xs - SUN[0], ys - SUN[1]) / 1500, 0, 1)
e.add("Rim light (sun)", rim_f, blend="screen")
hair_glow = np.clip(cv2.GaussianBlur(subject, (0, 0), 14) - subject, 0, 1) * (ys < 760) * (xs > 900)
e.add("Hair halo", canvas.layer(np.broadcast_to(canvas.rgb("#ffd796"), (H, W, 3)).copy(), hair_glow * 1.5),
      blend="screen", opacity=0.18)

e.step(10)
for cx, cy, rx, ry, ang in [(1040, 566, 78, 60, -4), (1204, 553, 56, 60, -4)]:
    lens = np.zeros((H, W), np.float32)
    cv2.ellipse(lens, (cx, cy), (rx, ry), ang, 0, 360, 1.0, -1, cv2.LINE_AA)
    lens = cv2.GaussianBlur(lens, (0, 0), 1.2)
    t = (ys - (cy - ry)) / (2 * ry)
    horizon = 0.55 + (xs - cx) * 0.05 / rx
    col = np.where((t < horizon)[..., None],
                   canvas.ramp(np.clip(t / horizon, 0, 1), ["#5b3a5e", "#e38a5a", "#ffd590"]),
                   canvas.ramp(np.clip((t - horizon) / (1 - horizon), 0, 1), ["#2a2a1a", "#0d0d0a"]))
    glint = np.exp(-(((xs - (cx + rx * 0.35)) / (rx * 0.18)) ** 2 + ((ys - (cy - ry * 0.45)) / (ry * 0.12)) ** 2))
    col = np.clip(col + glint[..., None] * 0.9, 0, 1)
    e.add(f"Sunglass reflection {cx}", canvas.layer(col, lens * 0.55), blend="screen")

e.step(11)
glow = scene.sky(W, H, horizon_y=H, colors=["#000000", "#000000"], sun=SUN, sun_color="#ffbe6e",
                 sun_glow=1.0, glow_radius=0.26)
e.add("Sun haze", glow, blend="screen", opacity=0.6)
flare = np.zeros((H, W, 3), np.float32)
cx, cy = W / 2, H / 2
for k, (t, r, col, a) in enumerate([(0.0, 60, "#fff6dc", 1.0), (0.45, 38, "#ffb46a", 0.22), (0.75, 22, "#ffd27a", 0.25),
                                    (1.2, 70, "#ff9a5c", 0.12), (1.55, 30, "#9fd4ff", 0.10)]):
    fx_, fy = SUN[0] + (cx - SUN[0]) * t, SUN[1] + (cy - SUN[1]) * t
    d = np.hypot(xs - fx_, ys - fy)
    ring = np.clip(1 - d / r, 0, 1) ** (0.6 if k else 2.0)
    flare += ring[..., None] * canvas.rgb(col) * a
streak = np.exp(-((ys - SUN[1]) / 5) ** 2) * np.exp(-np.abs(xs - SUN[0]) / 500) * 0.5
flare += streak[..., None] * canvas.rgb("#ffd9a0")
e.add("Lens flare", canvas.layer(np.clip(flare, 0, 1), np.clip(flare.max(axis=2), 0, 1)), blend="screen", opacity=0.8)

e.step(12)
lum = canvas.luminance(img)
petals = subject * np.clip((lum - 0.78) / 0.12, 0, 1) * (ys > 680) * (xs < 1200) * (xs > 640)
e.adjust("Daisies · pop", "curves", {"points": [[0, 0], [128, 120], [220, 238], [255, 255]]},
         mask=cv2.GaussianBlur(petals, (0, 0), 2))

e.step(13)
e.adjust("Grade · S-curve", "curves", {"points": [[0, 10], [64, 60], [128, 130], [192, 200], [255, 250]]})
e.adjust("Grade · golden split tone", "color_balance",
         {"shadows": [0.0, 0.0, 0.03], "highlights": [0.05, 0.02, -0.04]})
e.adjust("Grade · vibrance", "vibrance", {"amount": 0.05})
e.add("Vignette", finish.vignette(W, H, amount=0.35, radius=0.8), blend="multiply")
e.add("Grain", finish.grain(W, H, amount=0.03, seed=4), blend="overlay", opacity=0.35)

e.step(14)
e.note("Inspect: hair edge clean on the new sky, skin warm not orange, lens reflections follow the lens shape")
e.finish()
