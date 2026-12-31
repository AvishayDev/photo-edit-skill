"""Request: "Create an image from scratch - anything you imagine" -> CREATION 2 (painterly realism):
a lighthouse on a sea cliff at a stormy sunset, with the sun breaking under the storm deck.

Painted entirely with the engine (procedural sky, clouds, ocean with Fresnel + glitter, rock strata, shaded
tower, light beams, spray). Knowledge reused: environments/ocean, lighting/natural-light,
lighting/water-reflections. No photo and no generative model is used.
Run: python pipelines/create_lighthouse_storm.py
"""

import cv2
import numpy as np

from image_studio.paint import brush, canvas, finish, noise, scene, shading, shapes
from image_studio.pipeline import Pipeline

W, H = 1600, 1000
HORIZON = 585
SUN = (1170, 548)
LIGHT_AZ, LIGHT_EL = 10, 8            # low sun from the right, slightly behind -> rim/side light
LH_X, LH_BASE, LH_TOP = 372, 352, 118  # lighthouse centre, ground line and top of the dome

p = Pipeline(
    "Lighthouse on a sea cliff at a stormy sunset, painterly realism",
    plan=[
        "Search knowledge for ocean, natural light, water reflections and storm skies",
        "Research lighthouses: tower taper ~1:6, lantern room, gallery, daymark bands, keeper's cottage",
        "Research storm-sunset light: dark cloud deck, bright gap at the horizon, crepuscular rays, rain shafts",
        "Composition: horizon in the lower half, cliff and lighthouse on the left third, sun on the right third",
        "Paint the storm sky: heavy cloud deck lit from below, a glowing gap and the low sun",
        "Paint rain shafts and distant headlands in the haze",
        "Paint the ocean with perspective waves, Fresnel sky reflection and a glitter path under the sun",
        "Paint the cliff: silhouette, rock strata texture, side light from the sun, grassy top",
        "Build the lighthouse and cottage as shaded volumes with daymark bands and a glowing lantern",
        "Add the beam of the lighthouse and crepuscular rays through the clouds",
        "Paint surf and spray where waves break on the cliff base and rocks",
        "Add gulls, wet sheen and the warm rim light on cliff edges facing the sun",
        "Grade: contrast, warm highlights / cool shadows, vignette, grain",
        "Preview and inspect: horizon level, light direction consistent, scale of tower vs cliff; export",
    ],
    size=(W, H), name="Create - Lighthouse stormy sunset", seed=31)

ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)


def solid_layer(color, alpha):
    return canvas.layer(np.broadcast_to(canvas.rgb(color), (H, W, 3)).copy(), np.clip(alpha, 0, 1))


with p.step(1):
    p.note("Reused knowledge: environments/ocean (Fresnel, glitter path, horizon haze), lighting/natural-light "
           "(low sun -> warm key, long shadows, cool ambient), lighting/water-reflections.")
with p.step(2):
    p.note("Lighthouse: tapered tower, base ~1.6x top width, lantern room ~1/6 of tower height, gallery with "
           "railing just under it, dome cap with vent ball; red/white daymark bands; small keeper's cottage.")
with p.step(3):
    p.note("Storm sunset: cloud base lit orange from below near the sun, cool slate above; bright strip at "
           "the horizon; rain shafts as darker vertical curtains; rays fan from the sun through gaps.")
with p.step(4):
    p.note(f"Horizon y={HORIZON}; sun {SUN}; lighthouse x={LH_X}, base y={LH_BASE}; key light azimuth {LIGHT_AZ}")

with p.step(5):
    sky = scene.sky(W, H, horizon_y=HORIZON, colors=["#1b2130", "#3a4050", "#8b6458", "#f2a35e", "#ffd99a"],
                    positions=[0, 0.4, 0.72, 0.9, 1.0], sun=SUN, sun_color="#fff0c0", sun_glow=0.9, glow_radius=0.25)
    p.add("Sky", sky, group="Sky")
    deck_n = noise.fbm(W // 3, 260, period=70, octaves=6, seed=4)
    deck_n = cv2.resize(deck_n, (W, H), interpolation=cv2.INTER_CUBIC)
    base_line = 470 + 30 * np.sin(xs[0] / 260) + 40 * (noise.fbm(W, 1, 300, 3, seed=2)[0] - 0.5)
    thick = np.clip((base_line[None, :] - ys) / 90, 0, 1)
    deck_a = np.clip(thick * (0.55 + deck_n * 0.9), 0, 1)
    under = np.clip(1 - (base_line[None, :] - ys) / 140, 0, 1)                    # cloud base near the gap
    sunward = np.exp(-((xs - SUN[0]) / 520) ** 2)
    deck_col = canvas.ramp(np.clip(deck_n * 0.8 + 0.1, 0, 1), ["#191d28", "#2c3240", "#4a4c58"])
    lit = canvas.rgb("#ff9a52") * (under * sunward * 0.95)[..., None] + canvas.rgb("#c7765e") * (under * 0.4)[..., None]
    deck_rgb = np.clip(deck_col + lit, 0, 1)
    p.add("Storm cloud deck", canvas.layer(deck_rgb, deck_a), group="Sky")
    for k, (top, bot, cov, col, sh) in enumerate([(0, 300, 0.5, "#5b5a66", "#16181f"),
                                                   (200, 470, 0.45, "#c07a62", "#262833")]):
        band = scene.clouds(W, H, top=top, bottom=bot, coverage=cov, period=240, color=col, shadow=sh,
                            light_from=SUN, softness=0.25, stretch=2.5, seed=40 + k)
        p.add(f"Storm clouds {k + 1}", canvas.blur(band, 1.5), group="Sky", opacity=0.8)
    low = scene.clouds(W, H, top=470, bottom=575, coverage=0.4, period=260, color="#ffb070", shadow="#5a4450",
                       light_from=SUN, softness=0.2, stretch=5, seed=9)
    p.add("Low clouds at the gap", low, group="Sky", opacity=0.85)
    p.add("Sun disc", scene.sun_disc(W, H, x=SUN[0], y=SUN[1], radius=20, color="#fff6dc", halo=4), group="Sky",
          blend="screen")

with p.step(6):
    shafts = np.zeros((H, W), np.float32)
    for x0, wdt in [(1380, 90), (1480, 60), (180, 120)]:
        n = noise.fbm(W, H, period=30, octaves=3, seed=int(x0)) * 0.6 + 0.4
        tilt = x0 - (ys - 400) * 0.18
        shafts = np.maximum(shafts, np.exp(-((xs - tilt) / wdt) ** 2) * n * (ys > 430) * (ys < HORIZON + 2))
    p.add("Rain shafts", solid_layer("#3a3f50", cv2.GaussianBlur(shafts, (0, 0), 4) * 0.55), group="Sky")
    head = scene.mountains(W, H, base_y=HORIZON + 1, peak=34, roughness=0.5, color="#5a5866", light="#7d6f74",
                           light_azimuth=0, seed=3)
    head[..., 3] *= np.clip((900 - xs) / 200, 0, 1)
    p.add("Distant headlands", head, group="Sky", opacity=0.8)
    p.add("Horizon haze", scene.haze(W, H, horizon_y=HORIZON, color="#f0b27e", strength=0.5, band=0.035, seed=1),
          group="Sky", blend="screen")
    p.preview("sky")

with p.step(7):
    sea = scene.ocean(W, H, horizon_y=HORIZON, deep="#0e2430", shallow="#2d4a52", sky_color="#4a4a58",
                      horizon_color="#f4b47c", sun_x=SUN[0], sun_color="#ffd08a", glitter=1.0, wave_size=0.9,
                      choppiness=0.6, foam=0.12, seed=p.seed)
    sea[..., :3] = cv2.GaussianBlur(sea[..., :3], (0, 0), 0.9)
    p.add("Ocean", sea, group="Sea")
    path = np.exp(-((xs - SUN[0]) / (30 + (ys - HORIZON) * 0.55)) ** 2) * (ys > HORIZON) * \
        np.exp(-(ys - HORIZON) / 380)
    p.add("Sun path glow", solid_layer("#ffbf73", path * 0.55), group="Sea", blend="screen")

with p.step(8):
    top_line = [(-20, 330), (120, 326), (260, 340), (330, 352), (470, 350), (540, 360), (590, 378), (622, 410),
                (640, 470), (652, 540), (676, 600), (690, 680), (716, 760), (740, 860), (760, 1010), (-20, 1010)]
    cliff = shapes.polygon(W, H, top_line, smooth=True)
    rough = (noise.fbm(W, H, period=10, octaves=4, seed=5) - 0.5) * 2
    cliff = np.clip(cv2.remap(cliff, xs + rough * 14, ys + rough * 4, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE), 0, 1)
    cliff = cv2.GaussianBlur(cliff, (0, 0), 0.8)
    # vertical fractures (columnar rock): ridged noise stretched vertically
    frac = cv2.resize(noise.ridged(W, H // 4, period=34, octaves=5, seed=7), (W, H), interpolation=cv2.INTER_CUBIC)
    blocks = cv2.resize(noise.fbm(W // 2, H // 6, period=20, octaves=4, seed=11), (W, H),
                        interpolation=cv2.INTER_CUBIC)
    ledges = np.clip(1 - np.abs(np.sin(ys * 0.035 + blocks * 5)) * 6, 0, 1) * 0.5
    rock_t = np.clip(frac * 0.6 + blocks * 0.4 - ledges * 0.4, 0, 1)
    rock = canvas.ramp(rock_t, ["#0f1014", "#24242a", "#3b383a", "#5d5550"])
    h = shading.height_from_mask(cliff, radius=90)
    h = np.clip(h * 0.6 + frac * 0.5 + blocks * 0.3, 0, None)
    rock_lit = shading.shade(rock, cliff, azimuth=LIGHT_AZ, elevation=LIGHT_EL + 15, key_color="#ffa65e",
                             ambient_color="#566076", ambient=0.6, wrap=0.1, depth=70, height=h, occlusion=0.35)
    sunside = np.clip((xs - 380) / 300, 0, 1)
    rock_lit = rock_lit * (0.75 + 0.45 * sunside[..., None] * canvas.rgb("#ffc08a"))
    p.add("Cliff rock", canvas.layer(np.clip(rock_lit, 0, 1), cliff), group="Cliff")
    grass_top = cliff * np.clip(1 - (ys - (np.interp(xs, [p_[0] for p_ in top_line[:9]],
                                                         [p_[1] for p_ in top_line[:9]]))) / 28, 0, 1) * (xs < 740)
    p.add("Grass cap", solid_layer("#3c4a2a", grass_top * 0.95), group="Cliff")
    blades = brush.grass(W, H, top=310, bottom=380, density=0.02, length=(6, 18),
                         colors=["#2a3520", "#4d5c30", "#8a8a4a"], thickness=1.4, seed=4, perspective=False)
    blades[..., 3] *= cv2.dilate(grass_top, np.ones((15, 3), np.uint8)) * (xs < 720)
    p.add("Grass blades", blades, group="Cliff")
    p.preview("cliff")

with p.step(9):
    g = "Lighthouse"
    tower = shapes.polygon(W, H, [(LH_X - 30, LH_BASE), (LH_X - 19, 175), (LH_X + 19, 175), (LH_X + 30, LH_BASE)])
    bands = ((np.floor((ys - 175) / 36) % 2) == 1).astype(np.float32)
    tower_col = np.where(bands[..., None] > 0, canvas.rgb("#b8322c"), canvas.rgb("#ece6dc"))
    tower_lit = shading.shade(tower_col, tower, azimuth=LIGHT_AZ, elevation=LIGHT_EL, key_color="#ffbf80",
                              ambient_color="#5a6078", ambient=0.55, wrap=0.4, depth=24, occlusion=0.15, rim=0.4,
                              rim_color="#ffd29a")
    p.add("Tower", canvas.layer(tower_lit, tower), group=g)
    gallery = shapes.polygon(W, H, [(LH_X - 30, 176), (LH_X + 30, 176), (LH_X + 30, 168), (LH_X - 30, 168)])
    p.add("Gallery", solid_layer("#1c1c22", gallery), group=g)
    rail = np.zeros((H, W), np.float32)
    for x in range(LH_X - 28, LH_X + 30, 6):
        rail = np.maximum(rail, shapes.polyline(W, H, [(x, 168), (x, 156)], 1.2))
    rail = np.maximum(rail, shapes.polyline(W, H, [(LH_X - 29, 156), (LH_X + 29, 156)], 2))
    p.add("Railing", solid_layer("#18181c", rail), group=g)
    lantern = shapes.polygon(W, H, [(LH_X - 17, 168), (LH_X + 17, 168), (LH_X + 17, 138), (LH_X - 17, 138)])
    p.add("Lantern glass", solid_layer("#ffe9a8", lantern), group=g)
    mull = np.zeros((H, W), np.float32)
    for x in (LH_X - 8, LH_X, LH_X + 8):
        mull = np.maximum(mull, shapes.polyline(W, H, [(x, 168), (x, 138)], 1.4))
    p.add("Lantern frame", solid_layer("#2a2420", mull * lantern), group=g)
    dome = shapes.ellipse(W, H, LH_X, 138, 21, 16) * (ys <= 138)
    p.add("Dome", canvas.layer(shading.shade(np.broadcast_to(canvas.rgb("#7a1f1c"), (H, W, 3)).copy(), dome,
                                             azimuth=LIGHT_AZ, elevation=20, key_color="#ffb070",
                                             ambient_color="#4a5068", ambient=0.5, depth=12, specular=0.4), dome),
          group=g)
    p.add("Vent ball", solid_layer("#1a1a1e", np.maximum(shapes.ellipse(W, H, LH_X, 118, 4, 4),
                                                         shapes.polyline(W, H, [(LH_X, 122), (LH_X, 112)], 1.5))),
          group=g)
    house = shapes.polygon(W, H, [(LH_X + 34, LH_BASE + 2), (LH_X + 34, 318), (LH_X + 118, 318),
                                  (LH_X + 118, LH_BASE + 6)])
    roof = shapes.polygon(W, H, [(LH_X + 28, 320), (LH_X + 76, 290), (LH_X + 124, 320)])
    p.add("Cottage", canvas.layer(shading.shade(np.broadcast_to(canvas.rgb("#d9d0c2"), (H, W, 3)).copy(), house,
                                                azimuth=LIGHT_AZ, elevation=LIGHT_EL, key_color="#ffbf80",
                                                ambient_color="#5a6078", ambient=0.5, depth=6, occlusion=0.1), house),
          group=g)
    p.add("Cottage roof", solid_layer("#2d2a30", roof), group=g)
    win = np.maximum(shapes.polygon(W, H, [(LH_X + 52, 326), (LH_X + 64, 326), (LH_X + 64, 340), (LH_X + 52, 340)]),
                     shapes.polygon(W, H, [(LH_X + 88, 326), (LH_X + 100, 326), (LH_X + 100, 340),
                                           (LH_X + 88, 340)]))
    p.add("Cottage windows", solid_layer("#ffc46a", win), group=g)
    p.add("Lantern glow", solid_layer("#ffdf8a", np.exp(-(np.hypot(xs - LH_X, ys - 153) / 55) ** 2)), group=g,
          blend="screen")
    shadow = shapes.polygon(W, H, [(LH_X - 30, LH_BASE), (LH_X + 30, LH_BASE), (LH_X - 200, LH_BASE + 14),
                                   (LH_X - 240, LH_BASE + 8)], feather=4)
    p.add("Tower cast shadow", solid_layer("#0e0c12", shadow * 0.5 * cliff), group=g, blend="multiply")

with p.step(10):
    beam = np.zeros((H, W), np.float32)
    ang = np.arctan2(ys - 153, xs - LH_X)
    d = np.hypot(xs - LH_X, ys - 153)
    for a0, spread, strength in [(np.deg2rad(-176), 0.07, 0.9), (np.deg2rad(-8), 0.05, 0.45)]:
        da = np.angle(np.exp(1j * (ang - a0)))
        beam = np.maximum(beam, np.exp(-(da / spread) ** 2) * np.exp(-d / 900) * strength * (d > 18))
    beam *= 0.6 + 0.4 * noise.fbm(W, H, period=80, octaves=3, seed=12)
    p.add("Lighthouse beams", solid_layer("#fff0c0", cv2.GaussianBlur(beam, (0, 0), 3) * 0.8), blend="screen")
    p.add("Crepuscular rays", scene.light_rays(W, H, origin=SUN, color="#ffcf8a", count=11, intensity=0.32,
                                               spread=80, angle=-90, length=1.0, seed=p.seed), blend="screen")

with p.step(11):
    spray = np.zeros((H, W), np.float32)
    rng = p.rng(2)
    for x, y, r in [(745, 900, 46), (770, 850, 34), (730, 960, 60), (705, 660, 22), (1262, 718, 14),
                    (1300, 724, 12)]:
        for _ in range(10):
            bx, by = x + rng.normal(0, r * 0.6), y - abs(rng.normal(0, r * 0.7))
            spray = np.maximum(spray, shapes.blob(W, H, bx, by, r * rng.uniform(0.2, 0.45), 0.4,
                                                  seed=int(rng.integers(1e6)), feather=3) * rng.uniform(0.4, 0.9))
    rocks = np.maximum(shapes.blob(W, H, 1270, 726, 22, 0.35, seed=3, squash=0.6),
                       shapes.blob(W, H, 1305, 730, 13, 0.3, seed=5, squash=0.6))
    rocks *= (ys < 732)
    p.add("Sea rocks", canvas.layer(shading.shade(np.broadcast_to(canvas.rgb("#2a2628"), (H, W, 3)).copy(), rocks,
                                                  azimuth=LIGHT_AZ, elevation=10, key_color="#ff9e5a",
                                                  ambient_color="#4a5068", ambient=0.5, depth=20), rocks),
          group="Sea")
    foam = cv2.GaussianBlur(spray, (0, 0), 6)
    p.add("Spray", solid_layer("#e6ddd4", foam * 0.55), group="Sea")
    p.add("Spray backlight", solid_layer("#ffc07a", cv2.GaussianBlur(spray, (0, 0), 20) * 0.5), group="Sea",
          blend="screen")
    surf = np.clip((noise.fbm(W, H, period=24, octaves=4, seed=8) - 0.45) * 3, 0, 1)
    edge = cv2.GaussianBlur(cliff, (0, 0), 25) * (1 - cliff) * (ys > HORIZON + 40)
    p.add("Surf at cliff base", solid_layer("#e9e3da", surf * edge * 1.4), group="Sea")

with p.step(12):
    rim = cv2.GaussianBlur(np.clip(cliff - cv2.erode(cliff, np.ones((7, 7), np.uint8)), 0, 1), (0, 0), 1.5)
    rim_side = np.clip((xs - 520) / 120, 0, 1) * (ys < 820)
    p.add("Cliff rim light", solid_layer("#ffb46a", rim * rim_side * 0.6), blend="screen")
    gulls = np.zeros((H, W), np.float32)
    for gx, gy, s in [(980, 300, 1.0), (1040, 330, 0.8), (1100, 280, 0.6), (620, 220, 0.7)]:
        gulls = np.maximum(gulls, shapes.polyline(W, H, [(gx - 14 * s, gy - 4 * s), (gx - 6 * s, gy - 7 * s),
                                                         (gx, gy), (gx + 6 * s, gy - 7 * s), (gx + 14 * s, gy - 4 * s)],
                                                  2.2 * s))
    p.add("Gulls", solid_layer("#16161c", gulls))

with p.step(13):
    p.adjust("Grade · curves", "curves", {"points": [[0, 6], [64, 50], [128, 126], [196, 210], [255, 252]]})
    p.adjust("Grade · split tone", "color_balance", {"shadows": [-0.06, -0.01, 0.07], "highlights": [0.06, 0.02, -0.05]})
    p.adjust("Grade · vibrance", "vibrance", {"amount": 0.1})
    p.add("Vignette", finish.vignette(W, H, amount=0.5, radius=0.72), blend="multiply")
    p.add("Grain", finish.grain(W, H, amount=0.03, seed=3), blend="overlay", opacity=0.35)

with p.step(14):
    p.note("Inspect: horizon level and continuous behind the cliff; all lit edges face the sun (right); "
           "lighthouse scale vs cottage door; spray and glitter consistent with the low sun")
    p.finish()
