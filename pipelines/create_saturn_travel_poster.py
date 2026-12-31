"""Request: "Create an image from scratch - anything you imagine" -> CREATION 3 (flat cartoon / poster style):
a retro interplanetary travel poster, "Visit the Rings of Saturn".

Flat vector-style cartoon painted with hard-edged shapes, cel shadows, halftone and paper grain. Fonts from
github.com/google/fonts (SIL Open Font License): Bungee (title), Fredoka (copy). No generative model.
Run: python pipelines/create_saturn_travel_poster.py
"""

from pathlib import Path

import numpy as np
import requests

from image_studio.paint import canvas, finish, noise, shapes
from image_studio.pipeline import Pipeline

W, H = 1200, 1680
ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / "projects" / "_inputs" / "fonts"
FONT_URLS = {"Bungee-Regular.ttf": "ofl/bungee/Bungee-Regular.ttf",
             "Fredoka.ttf": "ofl/fredoka/Fredoka%5Bwdth,wght%5D.ttf"}
FONTS.mkdir(parents=True, exist_ok=True)
for fname, rel in FONT_URLS.items():
    if not (FONTS / fname).exists():
        (FONTS / fname).write_bytes(requests.get("https://raw.githubusercontent.com/google/fonts/main/" + rel,
                                                 timeout=60).content)
BUNGEE, FREDOKA = str(FONTS / "Bungee-Regular.ttf"), str(FONTS / "Fredoka.ttf")

PAPER = "#f3e6cc"
INK = "#1d1b3a"
SATURN = (800, 470)

p = Pipeline(
    "Flat cartoon retro travel poster: visit the rings of Saturn",
    plan=[
        "Search knowledge for advertisement layout and typography hierarchy",
        "Study mid-century travel posters: flat colour blocks, limited palette, big bold title, paper texture",
        "Download display fonts (Bungee, Fredoka) from the Google Fonts repository, check the OFL licence",
        "Define the 5:7 layout: Saturn top right, rocket and moon surface below, title band at the bottom",
        "Paint the sky in posterised bands from deep navy to warm orange with flat stars and sparkles",
        "Paint Saturn with banded flat colours, a cel-shadow crescent and rings passing behind and in front",
        "Paint small moons and a comet with flat shapes",
        "Paint the cratered moon surface in flat lilac tones with offset crater shadows",
        "Paint the retro rocket with fins, porthole, cel shading and puffy exhaust clouds",
        "Paint a cartoon astronaut waving next to the rocket, with a long flat shadow",
        "Typography: title, subtitle and footer with offset drop shadows; centre and align them",
        "Print finish: cream border, halftone dots, paper grain and slight ink misregistration",
        "Preview, check legibility at thumbnail size and colour harmony; export",
    ],
    size=(W, H), name="Create - Saturn travel poster", seed=42)

ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)


def flat(color, alpha):
    return canvas.layer(np.broadcast_to(canvas.rgb(color), (H, W, 3)).copy(), np.clip(alpha, 0, 1))


def sparkle(cx, cy, r):
    return np.clip(np.maximum(shapes.polygon(W, H, [(cx, cy - r), (cx + r * 0.22, cy), (cx, cy + r),
                                                    (cx - r * 0.22, cy)]),
                              shapes.polygon(W, H, [(cx - r, cy), (cx, cy + r * 0.22), (cx + r, cy),
                                                    (cx, cy - r * 0.22)])), 0, 1)


with p.step(1):
    p.note("Reused knowledge: techniques/product-advertisement (format first, 5-8% margins, one hero, bold "
           "headline, legibility check at small size).")
with p.step(2):
    p.note("Travel-poster language: 5-7 flat colours, simple silhouettes, strong diagonal or circle, title in a "
           "solid band, slightly misregistered ink and paper grain.")
with p.step(3):
    p.note(f"Fonts: Bungee and Fredoka (SIL OFL 1.1) from github.com/google/fonts -> {FONTS}")
with p.step(4):
    p.note(f"Canvas {W}x{H}; Saturn at {SATURN}; moon horizon ~y=1080; title band y 1290-1600")

with p.step(5):
    bands = ["#16163a", "#1f2457", "#2c3470", "#4a3f86", "#7a4a8e", "#c45e7c", "#f08a5d", "#ffc46b"]
    t = np.clip(ys / 1120, 0, 1)
    idx = np.minimum((t ** 1.3 * len(bands)).astype(int), len(bands) - 1)
    sky = np.array([canvas.rgb(c) for c in bands])[idx]
    p.add("Sky bands", canvas.layer(sky, 1.0), group="Sky")
    stars = np.zeros((H, W), np.float32)
    rng = p.rng(1)
    for _ in range(90):
        x, y, r = rng.uniform(30, W - 30), rng.uniform(30, 760), rng.uniform(1.5, 3.5)
        stars = np.maximum(stars, shapes.ellipse(W, H, x, y, r, r))
    for x, y, r in [(170, 180, 26), (420, 90, 16), (1080, 880, 18), (250, 620, 14), (560, 300, 12)]:
        stars = np.maximum(stars, sparkle(x, y, r))
    p.add("Stars", flat("#fff1c8", stars), group="Sky")

with p.step(6):
    planet = shapes.ellipse(W, H, *SATURN, 230, 230)
    stripes = ["#f4c26b", "#e9a458", "#f6d58e", "#d98c4f", "#f2c77a", "#e8b06a", "#cf7d48"]
    band_i = (((ys - SATURN[1] + 230) / 460 * 9) + 0.25 * np.sin(xs / 60)).astype(int) % len(stripes)
    planet_rgb = np.array([canvas.rgb(c) for c in stripes])[band_i]
    ring_outer = shapes.ellipse(W, H, *SATURN, 420, 96, angle=-14)
    ring_cut = shapes.ellipse(W, H, *SATURN, 300, 62, angle=-14)
    gap_o = shapes.ellipse(W, H, *SATURN, 372, 84, angle=-14)
    gap_i = shapes.ellipse(W, H, *SATURN, 360, 80, angle=-14)
    rings = np.clip(ring_outer - ring_cut, 0, 1) * (1 - np.clip(gap_o - gap_i, 0, 1))
    # rings behind the planet = the upper half of the ellipse (rotated): use the line through the centre
    ang = np.deg2rad(-14)
    above = ((ys - SATURN[1]) * np.cos(ang) - (xs - SATURN[0]) * np.sin(ang)) < 0
    ring_col = np.where((((np.hypot((xs - SATURN[0]) / 4.3, (ys - SATURN[1])) / 18).astype(int) % 2) == 0)[..., None],
                        canvas.rgb("#f7e2b0"), canvas.rgb("#e5b97e"))
    p.add("Rings (back)", canvas.layer(ring_col, rings * above), group="Saturn")
    p.add("Saturn", canvas.layer(planet_rgb, planet), group="Saturn")
    crescent = np.clip(planet - shapes.ellipse(W, H, SATURN[0] - 60, SATURN[1] - 50, 240, 240), 0, 1)
    p.add("Saturn cel shadow", flat("#7a3e5e", crescent * 0.55), group="Saturn", blend="multiply")
    ring_shadow = shapes.ellipse(W, H, SATURN[0] - 30, SATURN[1] + 26, 300, 26, angle=-14) * planet
    p.add("Ring shadow on planet", flat("#8a4a5a", ring_shadow * 0.5), group="Saturn", blend="multiply")
    shine = shapes.ellipse(W, H, SATURN[0] - 110, SATURN[1] - 120, 56, 22, angle=35) * planet
    p.add("Saturn shine", flat("#fff3d0", shine * 0.6), group="Saturn")
    p.add("Rings (front)", canvas.layer(ring_col, rings * (~above)), group="Saturn")

with p.step(7):
    for (mx, my, r, c, s) in [(260, 330, 46, "#c7d7f0", "#7d86b8"), (1060, 210, 28, "#f2a9a0", "#a8607a"),
                              (420, 520, 20, "#b8e0d2", "#5f8f9a")]:
        m = shapes.ellipse(W, H, mx, my, r, r)
        p.add(f"Moon {mx}", flat(c, m), group="Moons")
        p.add(f"Moon {mx} shadow", flat(s, np.clip(m - shapes.ellipse(W, H, mx - r * 0.35, my - r * 0.3, r, r), 0, 1)),
              group="Moons")
    tail = shapes.polygon(W, H, [(120, 70), (330, 150), (322, 166), (110, 84)], smooth=False)
    p.add("Comet tail", flat("#fff1c8", tail * np.clip((xs - 100) / 240, 0, 1) * 0.8), group="Moons")
    p.add("Comet head", flat("#ffffff", shapes.ellipse(W, H, 330, 158, 11, 11)), group="Moons")
    p.preview("sky_saturn")

with p.step(8):
    hill_far = shapes.polygon(W, H, [(-20, 1030), (200, 980), (420, 1010), (700, 960), (980, 1000),
                                     (1220, 970), (1220, 1320), (-20, 1320)], smooth=True)
    p.add("Far ridge", flat("#8c6fb0", hill_far), group="Ground")
    ground = shapes.polygon(W, H, [(-20, 1110), (260, 1070), (600, 1095), (900, 1060), (1220, 1090),
                                   (1220, 1320), (-20, 1320)], smooth=True)
    p.add("Moon surface", flat("#c4a6dc", ground), group="Ground")
    craters_d = np.zeros((H, W), np.float32)
    craters_l = np.zeros((H, W), np.float32)
    for cx, cy, rx in [(150, 1180, 70), (520, 1150, 46), (930, 1200, 90), (700, 1250, 38), (1120, 1140, 34),
                       (330, 1260, 30)]:
        ry = rx * 0.32
        craters_d = np.maximum(craters_d, shapes.ellipse(W, H, cx, cy, rx, ry))
        craters_l = np.maximum(craters_l, shapes.ellipse(W, H, cx + rx * 0.12, cy + ry * 0.25, rx * 0.86, ry * 0.7))
    p.add("Crater rims", flat("#9b7cc0", craters_d * ground), group="Ground")
    p.add("Crater floors", flat("#b493d2", craters_l * ground), group="Ground")

with p.step(9):
    rx0 = 330
    body = shapes.polygon(W, H, [(rx0, 760), (rx0 + 52, 840), (rx0 + 66, 960), (rx0 + 58, 1060), (rx0 - 58, 1060),
                                 (rx0 - 66, 960), (rx0 - 52, 840)], smooth=True)
    p.add("Rocket body", flat("#f6ecd8", body), group="Rocket")
    p.add("Rocket cel shadow", flat("#d8c3a8", body * (xs > rx0 + 12)), group="Rocket")
    nose = body * (ys < 860)
    p.add("Rocket nose", flat("#e0413f", nose), group="Rocket")
    p.add("Rocket nose shadow", flat("#b52f3a", nose * (xs > rx0 + 12)), group="Rocket")
    band = body * (ys > 1010) * (ys < 1040)
    p.add("Rocket band", flat("#e0413f", band), group="Rocket")
    fins = np.maximum(shapes.polygon(W, H, [(rx0 - 56, 980), (rx0 - 118, 1080), (rx0 - 108, 1110), (rx0 - 52, 1062)]),
                      shapes.polygon(W, H, [(rx0 + 56, 980), (rx0 + 118, 1080), (rx0 + 108, 1110), (rx0 + 52, 1062)]))
    fins = np.maximum(fins, shapes.polygon(W, H, [(rx0 - 9, 1020), (rx0 + 9, 1020), (rx0 + 7, 1112), (rx0 - 7, 1112)]))
    p.add("Rocket fins", flat("#e0413f", fins), group="Rocket")
    p.add("Rocket fins shadow", flat("#b52f3a", fins * (xs > rx0 + 2)), group="Rocket")
    port_o = shapes.ellipse(W, H, rx0, 920, 30, 30)
    port_i = shapes.ellipse(W, H, rx0, 920, 21, 21)
    p.add("Porthole ring", flat("#3f6fb0", port_o), group="Rocket")
    p.add("Porthole glass", flat("#9fe3ff", port_i), group="Rocket")
    p.add("Porthole glint", flat("#ffffff", shapes.ellipse(W, H, rx0 - 8, 912, 6, 4, angle=-30)), group="Rocket")
    puffs = np.zeros((H, W), np.float32)
    for x, y, r in [(rx0 - 70, 1108, 40), (rx0 - 10, 1120, 48), (rx0 + 60, 1110, 38), (rx0 - 130, 1118, 28),
                    (rx0 + 118, 1116, 26)]:
        puffs = np.maximum(puffs, shapes.ellipse(W, H, x, y, r, r * 0.7))
    p.add("Exhaust puffs", flat("#fbf3e6", puffs), group="Rocket")
    p.add("Exhaust puff shading", flat("#dccde6", puffs * (ys > 1124)), group="Rocket")

with p.step(10):
    ax, ay = 610, 1010                  # astronaut feet line ~ y 1110
    shadow = shapes.polygon(W, H, [(ax - 30, 1110), (ax + 30, 1110), (ax + 210, 1132), (ax + 160, 1140)])
    p.add("Astronaut shadow", flat("#8a6aa8", shadow), group="Astronaut")
    suit = shapes.polygon(W, H, [(ax - 40, 1010), (ax + 40, 1010), (ax + 44, 1080), (ax - 44, 1080)], smooth=True)
    legs = np.maximum(shapes.capsule(W, H, (ax - 20, 1070), (ax - 22, 1104), 16),
                      shapes.capsule(W, H, (ax + 20, 1070), (ax + 22, 1104), 16))
    boots = np.maximum(shapes.ellipse(W, H, ax - 24, 1108, 22, 10), shapes.ellipse(W, H, ax + 26, 1108, 22, 10))
    arm_l = shapes.capsule(W, H, (ax - 38, 1025), (ax - 62, 1075), 13)
    arm_r = shapes.bent_capsule(W, H, [(ax + 36, 1022), (ax + 66, 990), (ax + 76, 950)], [13, 12, 12])
    glove = shapes.ellipse(W, H, ax + 78, 942, 15, 15)
    pack = shapes.polygon(W, H, [(ax - 56, 1000), (ax - 34, 1000), (ax - 34, 1060), (ax - 56, 1060)], smooth=True)
    helmet = shapes.ellipse(W, H, ax, 972, 48, 46)
    visor = shapes.ellipse(W, H, ax + 8, 974, 33, 27)
    for name, m, c in [("Backpack", pack, "#9aa6c4"), ("Legs", legs, "#f4f1ea"), ("Boots", boots, "#3d3a6a"),
                       ("Suit", suit, "#f4f1ea"), ("Arm left", arm_l, "#f4f1ea"), ("Arm right", arm_r, "#f4f1ea"),
                       ("Glove", glove, "#e0413f"), ("Helmet", helmet, "#fbf9f4"), ("Visor", visor, "#2a3f8f")]:
        p.add(f"Astronaut {name.lower()}", flat(c, m), group="Astronaut")
    p.add("Astronaut suit shadow", flat("#cfc8dc", (suit + legs + arm_l + helmet).clip(0, 1) * (xs > ax + 8) *
                                         (1 - visor)), group="Astronaut")
    p.add("Visor reflection", flat("#f08a5d", np.clip(visor - shapes.ellipse(W, H, ax + 2, 990, 36, 24), 0, 1)),
          group="Astronaut")
    p.add("Visor glint", flat("#ffffff", shapes.ellipse(W, H, ax + 20, 962, 9, 5, angle=-25)), group="Astronaut")
    p.add("Chest badge", flat("#e0413f", shapes.ellipse(W, H, ax - 12, 1036, 8, 8)), group="Astronaut")
    p.preview("illustration")

with p.step(11):
    band = np.zeros((H, W), np.float32)
    band[1300:] = 1
    p.add("Title band", flat(INK, band), group="Type")
    p.add("Title band stripe", flat("#e0413f", ((ys > 1300) & (ys < 1316)).astype(np.float32)), group="Type")

    def centred(text, y, font, size, color, name, shadow=None):
        lid = p.editor.create_text_layer(p.document_id, text, x=0, y=y, font=font, size=size, color=color,
                                         align="center", name=name)["layer_id"]
        wd = p.editor.get_layer_info(p.document_id, lid)["layer"]["bounds"]["width"]
        p.editor.set_layer_properties(p.document_id, lid, x=int((W - wd) / 2))
        if shadow:
            p.editor.add_layer_effect(p.document_id, lid, "drop_shadow",
                                      {"color": shadow, "opacity": 1.0, "distance": max(4, size / 18),
                                       "direction_deg": 135.0, "size": 0.0,
                                       "blend_mode": "normal"})
        return lid

    centred("VISIT THE RINGS OF", 1335, FREDOKA, 64, "#ffc46b", "Kicker")
    centred("SATURN", 1400, BUNGEE, 196, "#f6ecd8", "Title", shadow="#e0413f")
    centred("INTERPLANETARY TOURS  ·  DEPARTURES EVERY FULL MOON", 1588, FREDOKA, 30, "#c4a6dc", "Footer")
    centred("SEE THEM BEFORE THEY'RE GONE*", 640, FREDOKA, 34, "#fff1c8", "Tagline")

with p.step(12):
    border = np.ones((H, W), np.float32)
    m = 34
    border[m:H - m, m:W - m] = 0
    dots = np.zeros((H, W), np.float32)
    cell = 9
    gx, gy = (xs % cell) - cell / 2, (ys % cell) - cell / 2
    shade = np.clip((ys - 200) / 900, 0, 1) * 0.5
    dots = (np.hypot(gx, gy) < cell * 0.5 * np.sqrt(shade)).astype(np.float32)
    p.add("Halftone", flat("#1d1b3a", dots * 0.12 * (ys < 1300)), blend="multiply")
    paper = noise.fbm(W, H, period=3, octaves=3, seed=3)
    p.add("Paper grain", flat("#e8d9bb", np.clip((paper - 0.5) * 0.5 + 0.15, 0, 1)), blend="multiply", opacity=0.5)
    blotch = noise.fbm(W, H, period=180, octaves=4, seed=8)
    p.add("Ink wear", flat("#fff8ea", np.clip((blotch - 0.62) * 0.6, 0, 0.06)), blend="screen")
    p.add("Paper border", flat(PAPER, border))
    p.adjust("Print · soften blacks", "levels", {"out_black": 14, "out_white": 250})
    p.add("Film grain", finish.grain(W, H, amount=0.04, seed=2), blend="overlay", opacity=0.3)

with p.step(13):
    p.note("Inspect: title readable at 300 px thumbnail, rings pass behind and in front of Saturn, single light "
           "from upper left on all cel shadows, margins equal")
    p.finish()
