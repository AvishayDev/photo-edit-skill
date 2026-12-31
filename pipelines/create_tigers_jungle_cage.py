"""Request: "Create two realistic tigers in a cage, and the cage is in the jungle." (version 2, photoreal)

Version 1 read as a composite: grey overcast light, flat tones, painted-looking bars, no foreground. Version 2
is rebuilt the way a retoucher would. Everything is matched to the measured look of real "tigers in jungle"
wildlife photos (knowledge/looks/jungle-wildlife-photo.json): low-key greens around a warm, sunlit subject.

* One sun. Light comes from the upper left, behind the cage, through a canopy:
  - dappled sun flecks are laid out in world space on the ground (so they foreshorten correctly);
  - the same canopy flecks light the tigers, the bars and the vines;
  - the bars cast sun shadows that show only where sun reaches the ground;
  - each tiger blocks the flecks behind it.
* One lens. A depth map of the plate drives a lens blur focused on the tigers (5.3 m). The foreground
  monstera leaves are thrown far out of focus, as in a real long-lens wildlife photo.
* Real materials. The bar rust comes from a photo of a rusty door, and the vine leaves are harvested from a
  photo of a climbing plant (image_studio.compose.elements). Nothing is drawn as a flat shape.
* Finish. A reference-look match, clarity, a vignette, grain and a final crop.

Sources (all CC0, WordPress Photo Directory):
  jungle trail with ferns  https://wordpress.org/photos/photo/5966b14c6d/
  tiger walking            https://wordpress.org/photos/photo/505622783d/
  tiger lying              https://wordpress.org/photos/photo/2516602bb2/
  climbing vine            https://wordpress.org/photos/photo/956af40a9e/
  monstera leaves          https://wordpress.org/photos/photo/39369ebac8/
  rusty door (bar rust)    https://wordpress.org/photos/photo/53469945f6/

Run:    python pipelines/create_tigers_jungle_cage.py
Output: projects/two-tigers-in-a-jungle-cage*/exports/ (PNG, JPEG, layered ORA)
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _photo_edit import INPUTS, ROOT, PhotoEdit, download  # noqa: E402

from image_studio.compose import cutout, depth, detail, elements, light, look  # noqa: E402
from image_studio.paint import brush, canvas, finish, noise  # noqa: E402

SRC = {
    "jungle": ("https://pd.w.org/2026/12/5966b14c6d65dfe81.47247570.jpg", "wp-cc0_jungle-trail-ferns.jpg"),
    "walk": ("https://pd.w.org/2022/03/505622783d51dc893.78814438.jpeg", "wp-cc0_tiger-walking.jpg"),
    "lie": ("https://pd.w.org/2024/03/2516602bb29c08da0.74950620.jpg", "wp-cc0_tiger-lying.jpg"),
    "vines": ("https://pd.w.org/2026/11/956af40a9e7b9947.71537614.jpg", "wp-cc0_vines.jpg"),
    "monstera": ("https://pd.w.org/2026/04/39369ebac83893758.55426941.jpg", "wp-cc0_monstera.jpg"),
    "rust": ("https://pd.w.org/2026/02/53469945f6639df71.97621227.jpg", "wp-cc0_rusty-door.jpg"),
}
LOOK = ROOT / "knowledge" / "looks" / "jungle-wildlife-photo.json"

# ---- camera measured on the plate (3024x4032 phone photo, landscape crop of its lower half) -------------
CROP_Y0 = 2016
W, H = 3024, 2016
VP = (1350.0, 714.0)                 # vanishing point of the trail = horizon at eye level
F = 2912.0                           # focal length in px (26 mm equivalent on the 4032 px side)
CAM_H = 1.6                          # camera height in metres

# ---- cage (metres; X right, Y up, Z away from the camera) ------------------------------------------------
X0, X1 = -1.75, 1.95
Z0, Z1 = 4.4, 6.6
TOP = 2.1
PITCH = 0.25
R_BAR = 0.016
DOOR = (-0.25, 0.75)

# ---- lens and sun ----------------------------------------------------------------------------------------
FOCUS = 5.3                          # focus on the tigers
APERTURE = 70.0                      # blur px per 1/m of defocus (long lens, wide open)
SUN_TRAVEL = np.array([0.62, -0.72, -0.30])          # direction sunlight travels (world)
SUN_TRAVEL /= np.linalg.norm(SUN_TRAVEL)
SUN_SCREEN = (-0.72, -0.62, 0.30)                    # toward the sun in screen space (x right, y down, z to camera)
SUN_RGB = np.array([1.0, 0.80, 0.52], np.float32)    # warm late-morning sun
SHADE_RGB = np.array([0.58, 0.72, 0.62], np.float32) # green skylight under the canopy


def proj(x: float, y: float, z: float) -> tuple[float, float]:
    return VP[0] + F * x / z, VP[1] + F * (CAM_H - y) / z


def ppm(z: float) -> float:
    return F / z


def rgb_of(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    return img[..., :3]


YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)


def ground_coords() -> tuple[np.ndarray, np.ndarray]:
    """World X, Z of the ground plane under each pixel (inverse projection; large Z above the horizon)."""
    Zg = F * CAM_H / np.maximum(YY - VP[1], 2.0)
    Xg = (XX - VP[0]) * Zg / F
    return Xg, Zg


def world_dapple(Xg: np.ndarray, Zg: np.ndarray, seed: int = 1) -> np.ndarray:
    """Sun flecks fixed to the ground: a dapple texture on a 3.5 cm world grid, sampled per pixel. They
    foreshorten with distance like real flecks, and fade out where the texture would be undersampled."""
    cell = 0.035
    tex = light.dapple_mask(int(16 / cell), int(20 / cell), scale=8, coverage=0.42, softness=1.2, seed=seed)
    mx = ((Xg + 8) / cell).astype(np.float32)
    my = (Zg / cell).astype(np.float32)
    d = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return d * canvas.smoothstep(16.0, 9.0, Zg) + 0.2 * (1 - canvas.smoothstep(16.0, 9.0, Zg))



def canopy_on(alpha: np.ndarray, seed: int, coverage: float = 0.45) -> np.ndarray:
    """Sun flecks falling on an upright subject (tiger, bars, vines): a screen-space dapple."""
    d = light.dapple_mask(W, H, scale=55, coverage=coverage, softness=4, seed=seed)
    return d * alpha


# ---------------------------------------------------------------------------------------------------------
# steel
# ---------------------------------------------------------------------------------------------------------
class Steel:
    """Shaded round or flat bars (painter's order) in one RGBA layer. Each bar is a lit cylinder: a rust
    texture from a real photo, green sky ambient, a warm sun key with canopy flecks, and a small specular."""

    def __init__(self, rust_tex: np.ndarray, sun_mask: np.ndarray, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.rust = rust_tex
        self.sun = sun_mask
        self.rgb = np.zeros((H, W, 3), np.float32)
        self.a = np.zeros((H, W), np.float32)
        self.segments: list[tuple[tuple, tuple, float]] = []
        Ls = np.asarray(SUN_SCREEN, np.float32)
        self.L = Ls / np.linalg.norm(Ls)

    def bar(self, p0, p1, r: float = R_BAR, flat: bool = False):
        self.segments.append((p0, p1, r))
        a2, b2 = np.array(proj(*p0)), np.array(proj(*p1))
        r0, r1 = r * ppm(p0[2]), r * ppm(p1[2])
        rmax = max(r0, r1) + 2
        x_lo, x_hi = int(max(0, min(a2[0], b2[0]) - rmax)), int(min(W, max(a2[0], b2[0]) + rmax + 1))
        y_lo, y_hi = int(max(0, min(a2[1], b2[1]) - rmax)), int(min(H, max(a2[1], b2[1]) + rmax + 1))
        if x_hi <= x_lo or y_hi <= y_lo:
            return
        yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi].astype(np.float32)
        d = b2 - a2
        L = max(np.hypot(*d), 1e-3)
        t = d / L
        nrm = np.array([-t[1], t[0]])
        qx, qy = xx - a2[0], yy - a2[1]
        along = qx * t[0] + qy * t[1]
        rr = r0 + (r1 - r0) * np.clip(along / L, 0, 1)
        perp = qx * nrm[0] + qy * nrm[1]
        cov = np.clip(rr - np.abs(perp) + 0.5, 0, 1) * np.clip(along + 0.5, 0, 1) * np.clip(L - along + 0.5, 0, 1)
        if cov.max() <= 0:
            return
        u = np.clip(perp / np.maximum(rr, 0.5), -1, 1) * (0.35 if flat else 1.0)
        nz = np.sqrt(1 - u * u)
        N = np.stack([u * nrm[0], u * nrm[1], nz], -1)
        diff = np.clip(N @ self.L, 0, 1)
        hv = self.L + np.array([0, 0, 1.0], np.float32)
        spec = np.clip(N @ (hv / np.linalg.norm(hv)), 0, 1) ** 30
        sl = (slice(y_lo, y_hi), slice(x_lo, x_hi))
        base = self.rust[sl] * (1 + self.rng.normal(0, 0.06))
        sun = self.sun[sl][..., None]
        sky = (0.30 + 0.22 * (-N[..., 1] * 0.5 + 0.5) + 0.12 * nz)[..., None]           # skylight from above
        col = base * (sky * SHADE_RGB * 1.15 + diff[..., None] * sun * SUN_RGB * 2.3)
        col = col + (spec * 0.35)[..., None] * (0.25 + sun) * SUN_RGB
        self.rgb[sl] = self.rgb[sl] * (1 - cov[..., None]) + col * cov[..., None]
        self.a[sl] = self.a[sl] + cov * (1 - self.a[sl])

    def vertical(self, x, z, r=R_BAR, y0=0.02, y1=TOP):
        self.bar((x, y0, z), (x, y1, z), r)

    def rail_x(self, y, z, xa, xb, r=0.025, flat=True):
        self.bar((xa, y, z), (xb, y, z), r, flat)

    def rail_z(self, x, y, za, zb, r=0.025, flat=True):
        self.bar((x, y, za), (x, y, zb), r, flat)

    def rgba(self, blur: float = 0.0) -> np.ndarray:
        out = np.dstack([np.clip(self.rgb, 0, 1), self.a]).astype(np.float32)
        return depth.lens_blur(out, blur) if blur > 0.4 else out


def bar_shadow_lines(segments, below: np.ndarray) -> np.ndarray:
    """Sun shadows of the bars on the ground: each segment's endpoints are pushed along the sun ray to the
    ground plane and drawn there, with a penumbra that grows with the distance from the bar."""
    m = np.zeros((H, W), np.float32)
    for p0, p1, r in segments:
        g = []
        for p in (p0, p1):
            s = p[1] / -SUN_TRAVEL[1]
            g.append((p[0] + s * SUN_TRAVEL[0], 0.0, max(p[2] + s * SUN_TRAVEL[2], 1.0)))
        a, b = proj(*g[0]), proj(*g[1])
        w = max(1, int(2 * r * ppm(min(g[0][2], g[1][2])) * 0.9))
        cv2.line(m, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 1.0, w, cv2.LINE_AA)
    return np.clip(canvas.blur(m, 2.2), 0, 1) * below


# ---------------------------------------------------------------------------------------------------------
REQUEST = "Create two realistic tigers in a cage, and the cage is in the jungle"
PLAN = [
    "Search the pattern library and knowledge base for tiger, jungle, compositing and photoreal lighting lessons",
    "Study real 'tigers in jungle' photos: measure their look (low-key greens, warm sunlit subject, contrast, chroma)",
    "Research CC0 photos: a lush fern-lined jungle trail plate, two tigers, a climbing vine, monstera and rusty steel",
    "Measure the plate camera (vanishing point, eye level, focal length, camera height) and build its depth map",
    "Give the plate one lens and one look: depth-of-field blur by depth, then match it to the reference look",
    "Light the scene with one sun through the canopy: green shade everywhere, dappled warm flecks in world space",
    "Cut out both tigers with fur-aware mattes and place them to scale on the ground plane inside the cage",
    "Paint the cage in perspective with real rust texture, sun-lit cylinders and sun shadows of the bars on the ground",
    "Relight the tigers to the scene: warm key with canopy flecks, green shade, light wrap, contact and cast shadows",
    "Ground everything: occlusion under rails and bodies, sparse litter and grass over the paws",
    "Harvest vine leaves from a photo and grow vines over the cage roof and bars, lit by the same sun",
    "Add atmosphere and framing: light shafts through the canopy, out-of-focus monstera leaves in the foreground",
    "Finish like a photo: reference-look match, clarity, vignette, sensor grain; preview, inspect and fix",
    "Crop to the final frame, export PNG/JPEG and layered ORA, credit sources and save the lessons",
]


def main() -> None:
    paths = {k: download(u, n) for k, (u, n) in SRC.items()}
    plate_path = INPUTS / "wp-cc0_jungle-trail-ferns_crop.jpg"
    full = cv2.imread(str(paths["jungle"]))
    cv2.imwrite(str(plate_path), full[CROP_Y0:CROP_Y0 + H, :W], [cv2.IMWRITE_JPEG_QUALITY, 97])
    target = look.Look.load(LOOK)

    e = PhotoEdit(REQUEST, PLAN, plate_path, name="Two tigers in a jungle cage", seed=7,
                  credit={"jungle": "https://wordpress.org/photos/photo/5966b14c6d/ (CC0)",
                          "tiger walking": "https://wordpress.org/photos/photo/505622783d/ (CC0)",
                          "tiger lying": "https://wordpress.org/photos/photo/2516602bb2/ (CC0)",
                          "vine": "https://wordpress.org/photos/photo/956af40a9e/ (CC0)",
                          "monstera": "https://wordpress.org/photos/photo/39369ebac8/ (CC0)",
                          "rusty door": "https://wordpress.org/photos/photo/53469945f6/ (CC0)"})
    plate = e.photo[..., :3]

    e.step(1, "reused: subjects/animals/tiger, techniques/caged-animal-composite, seamless-compositing")
    e.step(2, "look: " + "; ".join(target.notes))
    e.note("Reference look (measured on the user's screenshot): " + "; ".join(target.notes))
    e.step(3, "6 CC0 photos from the WordPress Photo Directory")

    # ---- camera and depth --------------------------------------------------------------------------------
    e.step(4)
    Xg, Zg = ground_coords()
    below = canvas.smoothstep(VP[1] + 4, VP[1] + 40, YY)
    side = np.clip(F * 2.4 / np.maximum(np.abs(XX - VP[0]), 1.0), 1.5, 40.0)     # plants lining the trail
    dmap = np.where(YY > VP[1] + 3, np.minimum(Zg, side), side).astype(np.float32)
    dmap = np.clip(canvas.blur(dmap, 6), 1.5, 40.0)
    e.note(f"VP {VP}, focal {F:.0f}px, camera {CAM_H} m; focus {FOCUS} m; "
           f"plate blur {depth.coc_px(40, FOCUS, aperture_px=APERTURE):.1f}px far, "
           f"{depth.coc_px(3.6, FOCUS, aperture_px=APERTURE):.1f}px at the frame bottom")

    e.step(5)
    dof = depth.depth_blur(plate, dmap, FOCUS, aperture_px=APERTURE, levels=6, max_radius=12)
    e.add("Plate - depth of field", canvas.layer(dof, 1.0))
    graded = look.match_look(dof, target, strength=0.6, tone=0.55)
    e.add("Plate - reference look", canvas.layer(graded, 1.0))

    # ---- tigers (cut now: their shadows shape the sun on the ground) ------------------------------------------
    e.step(7)
    k = 0.7737
    walk = cutout.cut_subject(cv2.imread(str(paths["walk"])), (300, 160, 1085, 660), key="green", scale=0.323,
                              bg_polys=[[(705, 440), (800, 430), (800, 560), (700, 560)],
                                        [(0, 655), (1200, 655), (1200, 800), (0, 800)],
                                        [(630, 600), (760, 580), (760, 640), (630, 650)],
                                        [(int(800 * k), int(530 * k)), (int(1000 * k), int(500 * k)),
                                         (int(1050 * k), int(745 * k)), (int(790 * k), int(765 * k))],
                                        [(452, 448), (502, 433), (501, 588), (444, 595)],
                                        [(696, 576), (1098, 568), (1098, 665), (696, 665)],
                                        [(417, 618), (510, 611), (696, 603), (696, 665), (417, 665)]],
                              fg_polys=[[(420, 230), (900, 160), (930, 300), (500, 360)],
                                        [(866, 433), (890, 433), (859, 541), (843, 541)],
                                        [(959, 402), (982, 402), (982, 526), (963, 526)],
                                        [(820, 541), (880, 541), (880, 558), (820, 558)],
                                        [(952, 534), (990, 534), (990, 544), (952, 544)]])
    walk = walk[:, ::-1].copy()
    lie = cutout.cut_subject(cv2.imread(str(paths["lie"])), (12, 240, 1050, 785), key="green", scale=0.457,
                             bg_polys=[[(936, 277), (993, 277), (993, 358), (944, 358)],
                                       [(801, 630), (911, 626), (911, 675), (801, 675)]],
                             fg_polys=[[(300, 380), (700, 340), (850, 450), (600, 560), (350, 520)]])
    z_walk, z_lie = 5.9, 5.05
    gw = VP[1] + F * CAM_H / z_walk
    gl = VP[1] + F * CAM_H / z_lie
    walk_full = canvas.place(walk, W, H, 470, int(gw - cutout.bottom_row(walk[..., 3])))
    lie_full = canvas.place(lie, W, H, 1230, int(gl - cutout.bottom_row(lie[..., 3])))
    walk_full = depth.lens_blur(walk_full, depth.coc_px(z_walk, FOCUS, aperture_px=APERTURE))
    lie_full = depth.lens_blur(lie_full, depth.coc_px(z_lie, FOCUS, aperture_px=APERTURE))
    wa, la = walk_full[..., 3], lie_full[..., 3]
    e.note(f"walker Z={z_walk} m ({ppm(z_walk):.0f} px/m), lying tiger Z={z_lie} m ({ppm(z_lie):.0f} px/m)")

    # ---- the sun ------------------------------------------------------------------------------------------------
    e.step(6)
    rust_src = cv2.imread(str(paths["rust"]))
    h_, w_ = rust_src.shape[:2]
    rcrop = rust_src[int(h_ * 0.45):int(h_ * 0.95), int(w_ * 0.36):int(w_ * 0.68)]
    rcrop = cv2.resize(rcrop, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
    rt = np.concatenate([rcrop, rcrop[:, ::-1]], 1)
    rt = np.concatenate([rt, rt[::-1]], 0)
    rt = np.tile(rt, (H // rt.shape[0] + 1, W // rt.shape[1] + 1, 1))[:H, :W]
    rust_tex = cv2.cvtColor(rt, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    rust_tex = np.clip(rust_tex, 0, 0.62) * np.array([0.78, 0.72, 0.70], np.float32)    # tame paint flecks
    iron = np.array([0.16, 0.14, 0.13], np.float32)
    rust_tex = iron + (rust_tex - iron) * 0.75

    cluster = cv2.resize(canvas.smoothstep(0.38, 0.64, noise.fbm(W // 4, H // 4, 150, 4, seed=31)), (W, H))
    screen_sun = light.dapple_mask(W, H, scale=70, coverage=0.32, softness=3, seed=5) * (0.35 + 0.65 * cluster)
    ground_sun = world_dapple(Xg, Zg) * (0.3 + 0.7 * cluster)
    sun = screen_sun + (ground_sun - screen_sun) * canvas.smoothstep(VP[1] + 20, VP[1] + 220, YY)

    # build the cage geometry first: its bar shadows take sun off the ground
    back = Steel(rust_tex, screen_sun, 1)
    for x in np.arange(X0, X1 + 1e-6, 0.3):
        back.vertical(x, Z1)
    for y in (0.05, 1.15, TOP):
        back.rail_x(y, Z1, X0, X1, r=0.03)
    side_st = Steel(rust_tex, screen_sun, 2)
    for z in np.arange(Z1, Z0 - 1e-6, -0.44):
        side_st.vertical(X0, z)
        side_st.vertical(X1, z)
    for y in (0.05, 1.15, TOP):
        side_st.rail_z(X0, y, Z0, Z1, r=0.03)
        side_st.rail_z(X1, y, Z0, Z1, r=0.03)
    for x in np.arange(X0 + 0.6, X1 - 0.3, 0.6):                         # open roof grid, round bars
        side_st.rail_z(x, TOP, Z0, Z1, r=0.013, flat=False)
    for z in (Z1 - 0.73, Z1 - 1.46):
        side_st.rail_x(TOP, z, X0, X1, r=0.013, flat=False)
    front = Steel(rust_tex, screen_sun, 3)
    for x in np.arange(X0, X1 + 1e-6, PITCH):
        if DOOR[0] + 0.05 < x < DOOR[1] - 0.05:
            continue
        front.vertical(x, Z0)
    for y in (0.06, 1.15):
        front.rail_x(y, Z0, X0, DOOR[0], r=0.026)
        front.rail_x(y, Z0, DOOR[1], X1, r=0.026)
    front.rail_x(TOP, Z0, X0, X1, r=0.03)
    zd = Z0 - 0.02
    for x in np.arange(DOOR[0] + PITCH, DOOR[1] - 0.01, PITCH):
        front.vertical(x, zd, y0=0.12, y1=1.85)
    for y in (0.12, 1.05, 1.85):
        front.rail_x(y, zd, DOOR[0] + 0.03, DOOR[1] - 0.03, r=0.024)
    for x in (DOOR[0], DOOR[1]):
        front.bar((x, 0.0, Z0), (x, TOP, Z0), 0.028, flat=True)
    for y in (0.35, 1.6):
        front.bar((DOOR[0] - 0.01, y - 0.06, zd - 0.01), (DOOR[0] - 0.01, y + 0.06, zd - 0.01), 0.03)
    for x in (X0, X1):
        front.bar((x, 0.0, Z0), (x, TOP + 0.03, Z0), 0.038, flat=True)

    bars_sh = bar_shadow_lines(back.segments + side_st.segments + front.segments, below)
    tiger_sh = np.maximum(light.contact_shadow(wa, gw, squash=0.22, blur=16, offset=(170, 22)),
                          light.contact_shadow(la, gl, squash=0.3, blur=18, offset=(120, 26)))
    roof = np.zeros((H, W), np.float32)              # the vine-covered roof shades part of the floor
    cv2.fillPoly(roof, [np.int32([proj(X0 + 0.9, 0, Z0 - 0.5), proj(X1 + 0.6, 0, Z0 - 0.5),
                                  proj(X1 + 0.9, 0, Z1 - 0.4), proj(X0 + 1.2, 0, Z1 - 0.4)])], 1.0)
    sun = sun * (1 - bars_sh * 0.92) * (1 - tiger_sh * 0.95 * below) * (1 - canvas.blur(roof, 40) * 0.25)

    L0 = canvas.luminance(graded)
    leafy = 0.45 + 0.55 * canvas.smoothstep(-0.04, 0.07, L0 - canvas.blur(L0, 20))
    leafy = leafy + (1 - leafy) * below                                     # the ground takes sun evenly
    e.add("Canopy shade", canvas.layer(np.zeros((H, W, 3)) + SHADE_RGB * 0.7, np.clip((1 - sun) * 0.45, 0, 1)),
          blend="multiply")
    e.add("Sun flecks", canvas.layer(np.clip(graded * SUN_RGB * 2.1, 0, 1), np.clip(sun * 0.85 * leafy, 0, 1)))
    e.note("sun from the upper left behind the cage through the canopy; flecks are world-space on the ground")

    # ---- back of the cage ---------------------------------------------------------------------------------------
    e.step(8, "floor occlusion, back panel")
    floor = np.zeros((H, W), np.float32)
    cv2.fillPoly(floor, [np.int32([proj(X0, 0, Z0), proj(X1, 0, Z0), proj(X1, 0, Z1), proj(X0, 0, Z1)])], 1.0)
    e.add("Cage - floor occlusion", canvas.layer(np.zeros((H, W, 3)) + [0.2, 0.22, 0.16],
                                                 canvas.blur(cv2.erode(floor, np.ones((25, 25), np.uint8)), 22) * 0.18),
          blend="multiply")
    occ = np.zeros((H, W), np.float32)

    def ground_line(xa, za, xb, zb, width_m=0.10, strength=1.0):
        pa, pb = proj(xa, 0, za), proj(xb, 0, zb)
        wpx = max(3, int(width_m * ppm(min(za, zb))))
        cv2.line(occ, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), strength, wpx, cv2.LINE_AA)

    ground_line(X0, Z1, X1, Z1)
    ground_line(X0, Z0, X0, Z1)
    ground_line(X1, Z0, X1, Z1)
    e.add("Cage - ground occlusion (back, sides)", canvas.layer(np.zeros((H, W, 3)) + [0.07, 0.07, 0.05],
                                                                canvas.blur(occ, 9) * 0.7))
    e.add("Cage - back panel", back.rgba(blur=depth.coc_px(Z1, FOCUS, aperture_px=APERTURE)))

    # ---- tiger 1 ------------------------------------------------------------------------------------------------
    e.step(9, "walking tiger")
    e.add("Tiger 1 - contact shadow", canvas.layer(np.zeros((H, W, 3)) + [0.08, 0.07, 0.04],
                                                   light.contact_shadow(wa, gw, squash=0.18, blur=10) * 0.85),
          blend="multiply")
    e.add("Tiger 1 (walking)", walk_full)
    e.adjust("Tiger 1 - tone", "curves", {"points": [[0, 4], [64, 50], [128, 118], [192, 188], [255, 246]]},
             on="Tiger 1 (walking)")
    e.adjust("Tiger 1 - saturation", "hue_saturation", {"saturation": -0.12}, on="Tiger 1 (walking)")
    key1 = light.relight(wa, SUN_SCREEN, roundness=40, wrap=0.35) * (0.35 + 0.65 * canopy_on(np.ones_like(wa), 41, 0.55))
    t1 = walk_full[..., :3]
    e.add("Tiger 1 - sun key", canvas.layer(np.clip(t1 * SUN_RGB * 1.75, 0, 1), np.clip(key1 * 0.75, 0, 1)), clipped=True)
    e.add("Tiger 1 - canopy shade", canvas.layer(np.zeros((H, W, 3)) + SHADE_RGB * 0.8,
                                                 np.clip((1 - key1) * wa * 0.3, 0, 1)), blend="multiply", clipped=True)
    e.add("Tiger 1 - light wrap", light.light_wrap(wa, graded, width=5, strength=0.55), blend="screen", opacity=0.45)

    e.step(8, "side panels and roof")
    e.add("Cage - sides and roof", side_st.rgba(blur=1.2))

    # ---- tiger 2 ------------------------------------------------------------------------------------------------
    e.step(9, "lying tiger")
    e.add("Tiger 2 - contact shadow", canvas.layer(np.zeros((H, W, 3)) + [0.08, 0.07, 0.04],
                                                   np.clip(light.contact_shadow(la, gl - 8, squash=0.3, blur=16,
                                                                                core_depth=120) * 1.05, 0, 0.9)),
          blend="multiply")
    e.add("Tiger 2 (lying)", lie_full)
    e.adjust("Tiger 2 - tone", "curves", {"points": [[0, 4], [64, 56], [128, 124], [192, 186], [255, 240]]},
             on="Tiger 2 (lying)")
    e.adjust("Tiger 2 - jungle ambient", "color_balance",
             {"shadows": [-0.02, 0.02, 0.0], "midtones": [0.02, 0.0, -0.03]}, on="Tiger 2 (lying)")
    key2 = light.relight(la, SUN_SCREEN, roundness=55, wrap=0.4) * (0.4 + 0.6 * canopy_on(np.ones_like(la), 42, 0.55))
    t2 = lie_full[..., :3]
    e.add("Tiger 2 - sun key", canvas.layer(np.clip(t2 * SUN_RGB * 1.6, 0, 1), np.clip(key2 * 0.6, 0, 1)), clipped=True)
    e.add("Tiger 2 - canopy shade", canvas.layer(np.zeros((H, W, 3)) + SHADE_RGB * 0.8,
                                                 np.clip((1 - key2) * la * 0.25, 0, 1)), blend="multiply", clipped=True)
    e.add("Tiger 2 - light wrap", light.light_wrap(la, graded, width=6, strength=0.5), blend="screen", opacity=0.4)

    e.step(10, "litter over the paws")
    tufts = np.zeros((H, W, 4), np.float32)
    rng = e.p.rng(3)
    for alpha, gy, dens in ((la, gl, 0.004), (wa, gw, 0.0025)):
        cols = np.where(alpha.max(axis=0) > 0.5)[0]
        x_lo, x_hi = int(cols.min()), int(cols.max())
        g = brush.grass(x_hi - x_lo + 120, 200, 120, 195, density=dens, length=(8, 30),
                        colors=("#2a2416", "#3d3a22", "#4f5a2a", "#6a5f3c"), lean=18, thickness=1.4,
                        seed=int(rng.integers(1e6)))
        gfull = canvas.place(g, W, H, x_lo - 60, int(gy - 200 + 30))
        a_ = alpha > 0.4
        bottom = np.where(a_.any(0), H - 1 - np.argmax(a_[::-1], axis=0), 0).astype(np.float32)
        keep = canvas.smoothstep(40, 8, np.abs(YY - bottom[None, :])) * (bottom[None, :] > 0)
        gfull[..., 3] *= np.clip(canvas.blur(keep.astype(np.float32), 5) * 1.4, 0, 1)
        tufts = canvas.over(tufts, gfull)
    e.add("Litter over the paws", tufts, opacity=0.8)

    # ---- front of the cage --------------------------------------------------------------------------------------
    e.step(8, "front panel")
    occ[:] = 0
    ground_line(X0, Z0, X1, Z0, width_m=0.16)
    e.add("Cage - ground occlusion (front)", canvas.layer(np.zeros((H, W, 3)) + [0.06, 0.06, 0.04],
                                                          np.clip(canvas.blur(occ, 14), 0, 0.85)))
    e.add("Cage - front panel and door", front.rgba(blur=depth.coc_px(Z0, FOCUS, aperture_px=APERTURE)))

    e.step(8, "padlock")
    cx, cy = proj(DOOR[1] - 0.01, 1.05, zd - 0.03)
    s = ppm(Z0)
    hasp = Steel(rust_tex, screen_sun, 7)
    hasp.bar((DOOR[1] - 0.07, 1.05, zd - 0.025), (DOOR[1] + 0.05, 1.05, zd - 0.025), 0.022, flat=True)
    lock = hasp.rgba()
    body = np.zeros((H, W), np.float32)
    bw, bh = int(0.085 * s), int(0.095 * s)
    bx, by = int(cx - bw / 2), int(cy + 0.035 * s)
    cv2.rectangle(body, (bx, by), (bx + bw, by + bh), 1.0, -1, cv2.LINE_AA)
    shackle = np.zeros((H, W), np.float32)
    cv2.ellipse(shackle, (int(cx), by), (int(bw * 0.32), int(bh * 0.45)), 0, 180, 360, 1.0,
                max(2, int(0.011 * s)), cv2.LINE_AA)
    shade_l = np.clip(1.15 - (XX - bx) / max(bw, 1) * 0.6 - (YY - by) / max(bh, 1) * 0.35, 0.3, 1.2)
    lock = canvas.over(lock, canvas.layer(np.array([0.42, 0.42, 0.40]) * shade_l[..., None], canvas.blur(shackle, 0.8)))
    lock = canvas.over(lock, canvas.layer(rust_tex * 0.9 * shade_l[..., None] * 1.4, canvas.blur(body, 0.8)))
    hole = np.zeros((H, W), np.float32)
    cv2.circle(hole, (int(cx), int(by + bh * 0.62)), max(2, int(0.007 * s)), 1.0, -1, cv2.LINE_AA)
    lock = canvas.over(lock, canvas.layer(np.zeros((H, W, 3)) + 0.04, hole))
    e.add("Padlock", depth.lens_blur(lock, 2.0))

    # ---- vines --------------------------------------------------------------------------------------------------
    e.step(11)
    vsrc = cv2.cvtColor(cv2.imread(str(paths["vines"])), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    vsrc = cv2.resize(vsrc, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    sprites = elements.harvest_sprites(vsrc, elements.leaf_mask(vsrc), min_area=500, max_area=9000,
                                       min_solidity=0.72, max_count=80)
    sprites = [sp for sp in sprites
               if sp[..., 1][sp[..., 3] > 0.5].mean() > max(sp[..., 0][sp[..., 3] > 0.5].mean(),
                                                            sp[..., 2][sp[..., 3] > 0.5].mean()) + 0.06][:16]
    e.note(f"harvested {len(sprites)} vine leaves from the climbing-plant photo")
    vines = np.zeros((H, W, 4), np.float32)
    rng = e.p.rng(9)
    top_y = proj(0, TOP, Z0)[1]
    for start_x, n_hang in ((proj(X0, 0, Z0)[0] + 10, 4), (proj(X1, 0, Z0)[0] - 320, 4), (proj(0.9, 0, Z0)[0], 2)):
        for _ in range(n_hang):
            x = start_x + rng.uniform(0, 300)
            length = rng.uniform(160, 520)
            pts = [(x, top_y)] + [(x + rng.normal(0, 12) + np.sin(j * 1.3) * 14, top_y + length * j / 6)
                                  for j in range(1, 7)]
            brush.stroke(vines, pts, "#3a3a20", size=5, size_end=2.5, hardness=0.7)
            elements.scatter_along(vines, sprites, pts, spacing=24, scale=(0.9, 1.5), jitter=6, angle_spread=40,
                                   hang=110, scale_along=(1.0, 0.7), seed=int(rng.integers(1e6)))
    for cxl in (proj(X0, 0, Z0)[0] + 80, proj(X1, 0, Z0)[0] - 160, proj(0.2, 0, Z0)[0]):
        path = [(cxl - 220, top_y + 4), (cxl, top_y - 6), (cxl + 240, top_y + 6)]
        elements.scatter_along(vines, sprites, path, spacing=14, scale=(0.9, 1.5), jitter=14, angle_spread=70,
                               hang=90, seed=int(rng.integers(1e6)))
    va = vines[..., 3]
    vsun = canopy_on(va, 51, 0.4)
    lit = look.match_look(np.clip(vines[..., :3], 0, 1), target, strength=0.9, tone=0.0, chroma=0.9) * 0.72
    lit = lit * (SHADE_RGB * 0.85 + SUN_RGB * vsun[..., None] * 1.1)
    vines = np.dstack([np.clip(lit, 0, 1), va])
    vblur = depth.lens_blur(vines, depth.coc_px(Z0 - 0.05, FOCUS, aperture_px=APERTURE))
    e.add("Vine - shadow on the bars", canvas.layer(np.zeros((H, W, 3)) + 0.06,
                                                    canvas.blur(np.roll(va, 10, 0), 6) * 0.4
                                                    * np.maximum(front.a, side_st.a)), blend="multiply")
    e.add("Vines (harvested leaves)", vblur)

    # ---- atmosphere and framing ---------------------------------------------------------------------------------
    e.step(12, "light shafts")
    gaps = canvas.smoothstep(0.55, 0.8, L0) * canvas.smoothstep(VP[1] + 120, VP[1] - 260, YY)
    shafts = light.light_shafts(W, H, (-500, -900), gaps=gaps, length=0.85, samples=56)
    shafts = shafts * canvas.smoothstep(H, VP[1] - 100, YY)
    e.add("Light shafts", canvas.layer(np.zeros((H, W, 3)) + SUN_RGB * 0.9, np.clip(shafts * 0.28, 0, 1)),
          blend="screen")

    e.step(12, "out-of-focus monstera in the foreground")
    mon = cv2.cvtColor(cv2.imread(str(paths["monstera"])), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    mon = cv2.resize(mon, (W, int(W * mon.shape[0] / mon.shape[1])), interpolation=cv2.INTER_AREA)[:H]
    mon = np.pad(mon, ((0, H - mon.shape[0]), (0, 0), (0, 0)), mode="edge")
    mm = elements.leaf_mask(mon, dark_gap=0.25)
    fg = np.zeros((H, W, 4), np.float32)
    for corner, img_, m_ in ((0, mon, mm), (W, mon[:, ::-1], mm[:, ::-1])):
        reach = canvas.smoothstep(0.0, 0.25, 1.0 - np.hypot((XX - corner) / 900, (YY - H) / 620))
        piece = np.dstack([img_ * SHADE_RGB * 0.62, cv2.GaussianBlur(m_, (0, 0), 2) * reach])
        fg = canvas.over(fg, piece)
    fg = depth.lens_blur(fg, 16)
    e.add("Foreground monstera (out of focus)", fg)

    # ---- finish -------------------------------------------------------------------------------------------------
    e.step(13, "photo finish")
    comp = rgb_of(e.composite())
    res = look.analyze_look([comp])
    e.note("Result look before the finish: " + "; ".join(res.notes))
    matched = look.match_look(comp, target, strength=0.35)
    e.add("Finish - reference look", canvas.layer(matched, 1.0), opacity=0.7)
    e.add("Finish - clarity (high pass)", canvas.layer(detail.high_pass(matched, 18, 1.3), 1.0), blend="overlay",
          opacity=0.35)
    e.add("Vignette", finish.vignette(W, H, amount=0.42, radius=0.78, softness=0.6), blend="multiply")
    e.add("Grain", finish.grain(W, H, amount=0.035, seed=3), blend="overlay", opacity=0.35)
    e.preview("composite")
    final = rgb_of(e.composite())
    e.note("Result look after the finish: " + "; ".join(look.analyze_look([final]).notes))

    e.step(14, "crop and export")
    e.ed.crop_image(e.doc, 140, 170, W - 280, H - 250)
    e.note("Limitations: the tigers come from two photos with different cameras; bars are painted; "
           "the lying tiger was shot from a higher angle than the plate.")
    e.finish()


if __name__ == "__main__":
    main()
