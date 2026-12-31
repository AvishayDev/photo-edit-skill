"""Request: "Pick a photo from the internet and edit it like a professional" -> EDIT 1: turn a flat daytime
alpine-lake photo into an alpenglow sunset.

Source photo: "Mountain lake" by Paul E. Harrer, Unsplash (https://unsplash.com/photos/TI-B-TNYJMU),
Unsplash License (free to use and modify), fetched via picsum.photos id 235.

Photoshop-style workflow: locked original -> working copy -> sky mask built from a texture/edge analysis
(like "Select Sky") -> painted sunset sky + clouds -> alpenglow on the peak (luminosity-masked colour layer)
-> earth-shadow in the valley -> lake reflection -> lit windows -> grade. No generative AI.
Run: python pipelines/edit_alpine_lake_sunset.py
"""

import cv2
import numpy as np
from _photo_edit import PhotoEdit, download

from image_studio.paint import canvas, finish, noise, scene

photo = download("https://picsum.photos/id/235/2000/1333", "unsplash_paul-harrer_mountain-lake.jpg")

e = PhotoEdit(
    "Edit a downloaded alpine lake photo into an alpenglow sunset",
    plan=[
        "Open the photo as a locked original and duplicate a working copy",
        "Study real alpenglow references: pink-orange light only on high snow, valleys already in blue shadow",
        "Build a precise sky mask from texture and edge analysis, extended under the bright ridge halo",
        "Paint a sunset sky: violet zenith, rose middle, gold glow behind the right-hand ridge",
        "Paint sunset clouds lit from below by the low sun, then mask both into the sky region",
        "Drop the landscape into evening: exposure and cool shadow balance on the photo",
        "Add alpenglow: warm colour on the bright snow and rock, strongest high on the peak",
        "Add the earth shadow: darken and cool the lower valley and forest with a gradient mask",
        "Rebuild the lake: mirrored reflection of the new scene with ripples and a dark near shore",
        "Light the farmhouse windows and reflect them in the water",
        "Glow and haze where the sun set behind the ridge",
        "Final grade: S-curve, warm highlights / cool shadows, vignette and fine grain",
        "Preview, inspect edges, light direction and reflections; fix and export with the layered file",
    ],
    photo=photo, name="Edit - Alpine lake alpenglow",
    credit={"title": "Mountain lake", "author": "Paul E. Harrer", "url": "https://unsplash.com/photos/TI-B-TNYJMU",
            "license": "Unsplash License"}, seed=3)

W, H = e.W, e.H
img = e.photo[..., :3]
SHORE = 1240
SUN = (1820, 905)        # sun has just set behind the right-hand ridge

e.step(1)
e.duplicate_original("Photo (working copy)")

e.step(2)
e.note("Alpenglow: after sunset, peaks catch reddish/pink light from the low sun and the scattered sky while the "
       "valley lies in shadow; the blue 'earth shadow' rises in the east (Wikipedia: Alpenglow, Belt of Venus).")

e.step(3)
g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (0, 0), 1.5)
lap = cv2.GaussianBlur(np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3)), (0, 0), 2)
textured = cv2.morphologyEx((lap > 0.012).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
ridge = np.full(W, H, np.float32)
for x in range(W):
    run = np.convolve(textured[:, x], np.ones(10), "valid")
    idx = np.where(run >= 10)[0]
    ridge[x] = idx[0] if len(idx) else H
ridge = cv2.medianBlur(ridge.reshape(1, -1), 5).ravel()
yy = np.arange(H, dtype=np.float32)[:, None]
sky_mask = np.clip((ridge[None, :] + 5 - yy) / 2.5, 0, 1)          # 5 px under the halo, ~2 px soft edge
sky_mask = cv2.GaussianBlur(sky_mask, (0, 0), 0.8)
land_mask = 1 - sky_mask
# Defringe (like Photoshop's "decontaminate colours"): the photo has a bright sharpening halo along the ridge;
# pull mountain pixels from 10 px below over a thin band under the ridge.
band = np.clip((yy - ridge[None, :] + 1) / 2, 0, 1) * np.clip((ridge[None, :] + 11 - yy) / 3, 0, 1)
pulled = np.roll(e.photo, -10, axis=0)
e.add("Ridge defringe", canvas.layer(pulled[..., :3], cv2.GaussianBlur(band, (0, 0), 1.0)))
e.note(f"Sky mask: ridge found in every column, y range {int(ridge.min())}-{int(ridge.max())}")

e.step(4)
sky = scene.sky(W, H, horizon_y=880, colors=["#1b1f45", "#4b3a73", "#b45e78", "#f08a62", "#ffc681"],
                positions=[0, 0.3, 0.62, 0.85, 1.0], sun=SUN, sun_color="#ffe0a0", sun_glow=0.85, glow_radius=0.32)
e.add("Sunset sky", sky)
e.mask_from_array("Sunset sky", sky_mask)

e.step(5)
cl_hi = scene.clouds(W, H, top=20, bottom=560, coverage=0.34, period=620, color="#f59a8e", shadow="#4a2f5e",
                     light_from=SUN, softness=0.30, stretch=2.6, seed=11)
cl_lo = scene.clouds(W, H, top=420, bottom=800, coverage=0.30, period=420, color="#ffc08a", shadow="#6e3f63",
                     light_from=SUN, softness=0.25, stretch=3.2, seed=4)
cl_hi = canvas.blur(cl_hi, 2.0)
cl_lo = canvas.blur(cl_lo, 1.5)
# warmer, brighter toward the sun
d = np.hypot(np.arange(W)[None, :] - SUN[0], (yy - SUN[1]) * 1.4) / W
warm = np.exp(-d * d * 4)[..., None]
for cl in (cl_hi, cl_lo):
    cl[..., :3] = cl[..., :3] * (1 - 0.35 * warm) + canvas.rgb("#fff0b8") * 0.35 * warm
e.add("Clouds high", cl_hi, opacity=0.7)
e.mask_from_array("Clouds high", sky_mask)
e.add("Clouds low", cl_lo, opacity=0.8)
e.mask_from_array("Clouds low", sky_mask)
e.preview("sky")

e.step(6)
e.adjust("Evening · exposure", "exposure", {"ev": -1.0, "gamma": 0.92}, mask=land_mask)
e.adjust("Evening · cool shadows", "color_balance",
         {"shadows": [-0.10, -0.02, 0.14], "midtones": [-0.04, 0.0, 0.08], "highlights": [0.0, 0.0, 0.0]},
         mask=land_mask)

e.step(7)
lum = cv2.GaussianBlur(g, (0, 0), 1.0)
bright = np.clip((lum - 0.42) / 0.35, 0, 1) ** 1.2                  # snow and pale limestone
height = np.clip((1080 - yy) / 520, 0, 1) ** 0.8                      # stronger high on the mountain
glow_mask = bright * height * land_mask
e.add("Alpenglow tint", canvas.solid(W, H, "#ff8a6a"), blend="color", opacity=0.55)
e.mask_from_array("Alpenglow tint", np.clip(height * land_mask * 1.2, 0, 1) * (0.4 + 0.6 * bright))
e.add("Alpenglow colour", canvas.solid(W, H, "#ff7f5e"), blend="soft_light", opacity=0.95)
e.mask_from_array("Alpenglow colour", glow_mask)
e.add("Alpenglow light", canvas.solid(W, H, "#ff9d6b"), blend="screen", opacity=0.35)
e.mask_from_array("Alpenglow light", glow_mask ** 1.5)

e.step(8)
shadow_grad = np.clip((yy - 820) / 420, 0, 1) * np.ones((1, W), np.float32)
e.adjust("Earth shadow · darken", "exposure", {"ev": -0.6}, mask=shadow_grad * land_mask)
e.adjust("Earth shadow · blue", "color_balance", {"shadows": [-0.08, 0.0, 0.12], "midtones": [-0.06, 0.0, 0.08]},
         mask=shadow_grad * land_mask)
e.preview("alpenglow")

e.step(9)
comp = e.composite()
water_rows = np.arange(SHORE, H)
src_rows = np.clip(2 * SHORE - water_rows, 0, H - 1)
refl = comp[src_rows].copy()
# ripples: horizontal displacement that grows toward the viewer
rip = noise.fbm(W, len(water_rows), period=40, octaves=3, seed=5) - 0.5
depth = np.linspace(0.3, 1.0, len(water_rows), dtype=np.float32)[:, None]
mx = (np.arange(W)[None, :] + rip * 22 * depth).astype(np.float32)
my = (np.arange(len(water_rows))[:, None] + rip * 3).astype(np.float32) * np.ones((1, W), np.float32)
refl = cv2.remap(refl, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
refl = cv2.GaussianBlur(refl, (0, 0), 1.2)
refl[..., :3] *= 0.72                                                 # water absorbs ~ a quarter of the light
lake = canvas.blank(W, H)
lake[SHORE:] = refl
lake[SHORE:, :, 3] = np.clip((water_rows - SHORE) / 4, 0, 1)[:, None]
e.add("Lake reflection", lake, opacity=0.78)
# sky sheen reflected on the near water (the lake mirrors the bright sky above the camera)
sheen = canvas.blank(W, H)
sheen[SHORE:, :, :3] = canvas.rgb("#c97a74")
sheen[SHORE:, :, 3] = (np.linspace(0.1, 0.6, H - SHORE)[:, None] * (0.6 + 0.8 * (rip + 0.5)))
e.add("Lake sky sheen", sheen, blend="screen", opacity=0.55)

e.step(10)
windows = [(914, 1207), (914, 1218), (929, 1207), (929, 1218), (948, 1207), (948, 1218), (972, 1207),
           (986, 1207), (986, 1218), (960, 1213)]
lights = canvas.blank(W, H)
ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
a = np.zeros((H, W), np.float32)
for wx, wy in windows:
    a = np.maximum(a, np.exp(-(((xs - wx) / 2.2) ** 2 + ((ys - wy) / 2.6) ** 2)))
lights[..., :3] = canvas.rgb("#ffcf7a")
lights[..., 3] = np.clip(a * 1.4, 0, 1)
e.add("Window lights", lights)
glow = lights.copy()
glow[..., 3] = cv2.GaussianBlur(a, (0, 0), 9) * 2.2
e.add("Window glow", glow, blend="screen", opacity=0.8)
wref = canvas.blank(W, H)
wref[..., :3] = canvas.rgb("#ffb86a")
streak = np.zeros((H, W), np.float32)
for wx, wy in windows[::2]:
    ry = 2 * SHORE - wy
    streak = np.maximum(streak, np.exp(-(((xs - wx) / 2.5) ** 2 + ((ys - ry - 14) / 16) ** 2)))
wref[..., 3] = streak * (ys > SHORE) * 0.8
e.add("Window reflections", wref, blend="screen")

e.step(11)
sun_glow = scene.sky(W, H, horizon_y=H, colors=["#000000", "#000000"], sun=SUN, sun_color="#ffb26b",
                     sun_glow=0.75, glow_radius=0.22)
e.add("Sunset glow", sun_glow, blend="screen", opacity=0.55)
e.mask_from_array("Sunset glow", np.clip(sky_mask + 0.25 * land_mask, 0, 1))
haze = scene.haze(W, H, horizon_y=SHORE - 20, color="#a7708a", strength=0.35, band=0.06, seed=2)
e.add("Valley haze", haze, blend="screen", opacity=0.5)

e.step(12)
e.adjust("Grade · curves", "curves", {"points": [[0, 10], [64, 52], [128, 126], [196, 206], [255, 250]]})
e.adjust("Grade · split tone", "color_balance", {"shadows": [-0.04, 0.0, 0.06], "highlights": [0.05, 0.01, -0.03]})
e.adjust("Grade · vibrance", "vibrance", {"amount": 0.18})
e.add("Vignette", finish.vignette(W, H, amount=0.4, radius=0.75), blend="multiply")
e.add("Grain", finish.grain(W, H, amount=0.03, seed=1), blend="overlay", opacity=0.3)

e.step(13)
e.note("Inspect: no bright halo on the ridge, alpenglow only on high snow, valley in shadow, "
       "reflection lines up with the shoreline and the house")
e.finish()
