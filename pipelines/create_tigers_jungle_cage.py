"""Request: "Create two realistic tigers in a cage, and the cage is in the jungle."

Photoshop-style photo composite (no image generator). A painted tiger cannot look photographic
(see knowledge/subjects/animals/tiger.md, Limitations), so the tigers and the jungle come from CC0 photos.
The work is done the way a retoucher would do it:

* The jungle plate is opened as a locked Original layer.
* Both tigers are cut out with soft fur-aware masks, scaled to the plate's ground plane and colour-matched.
* The steel cage is painted in true one-point perspective. Its vanishing point and camera height are
  measured from the plate, and every bar is a shaded, rusted cylinder.
* Shadows, light wrap, vines, grass, humid haze and the grade tie it together.

Sources (all CC0, WordPress Photo Directory):
  jungle trail  https://wordpress.org/photos/photo/3856b152f8/
  tiger walking https://wordpress.org/photos/photo/505622783d/
  tiger lying   https://wordpress.org/photos/photo/2516602bb2/

Run:    python pipelines/create_tigers_jungle_cage.py
Output: projects/create---two-tigers-in-a-jungle-cage*/exports/ (PNG, JPEG, layered ORA)
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _photo_edit import INPUTS, PhotoEdit, download  # noqa: E402

from image_studio.paint import brush, canvas, finish, noise  # noqa: E402

SRC = {
    "jungle": ("https://pd.w.org/2026/12/3856b152f81354405.79236217.jpg", "wp-cc0_jungle-trail.jpg"),
    "walk": ("https://pd.w.org/2022/03/505622783d51dc893.78814438.jpeg", "wp-cc0_tiger-walking.jpg"),
    "lie": ("https://pd.w.org/2024/03/2516602bb29c08da0.74950620.jpg", "wp-cc0_tiger-lying.jpg"),
}

# ---- camera measured on the plate (full-res 3024x4032 phone photo, ~26 mm equivalent) -------------
CROP_Y0 = 1500                      # landscape crop of the portrait plate
W, H = 3024, 2016
VP = (1620.0, 2160.0 - CROP_Y0)     # vanishing point of the trail = horizon at eye level
F = 2912.0                          # focal length in px (4032 px long side ~ 36 mm, 26 mm lens)
CAM_H = 1.5                         # camera height in metres (trail width check: ~3 m at the bottom)

# ---- cage (metres; X right, Y up, Z away from the camera) ---------------------------------------
X0, X1 = -1.5, 1.5
Z0, Z1 = 4.2, 6.4
TOP = 2.1
PITCH = 0.25                        # front bar spacing
R_BAR = 0.022                       # bar radius
DOOR = (-0.25, 0.75)                # door opening in X on the front face (on the bar grid)
LIGHT = np.array([-0.32, -0.86, 0.40])   # overcast sky: from above, a little left and front
LIGHT /= np.linalg.norm(LIGHT)
HAZE = np.array([0.74, 0.79, 0.74], np.float32)


def proj(x: float, y: float, z: float) -> tuple[float, float]:
    return VP[0] + F * x / z, VP[1] + F * (CAM_H - y) / z


def ppm(z: float) -> float:
    return F / z


# ---------------------------------------------------------------------------------------------------
# cut-outs
# ---------------------------------------------------------------------------------------------------
def guided(guide: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    k = (2 * r + 1, 2 * r + 1)
    mI, mp = cv2.blur(guide, k), cv2.blur(p, k)
    a = (cv2.blur(guide * p, k) - mI * mp) / (cv2.blur(guide * guide, k) - mI * mI + eps)
    b = mp - a * mI
    return cv2.blur(a, k) * guide + cv2.blur(b, k)


def cut_tiger(path: Path, rect, bg_polys=(), fg_polys=(), scale: float = 1.0) -> np.ndarray:
    """GrabCut on a 1200 px proxy (rect + hint polygons), then a fur-aware edge: guided filter on a
    'not green' guide, a green key (grass is never tiger) and despill. Returns float RGBA at ``scale``."""
    img = cv2.imread(str(path))
    s = 1200 / img.shape[1]
    sm = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    gc = np.full(sm.shape[:2], cv2.GC_BGD, np.uint8)
    x0, y0, x1, y1 = rect
    gc[y0:y1, x0:x1] = cv2.GC_PR_FGD
    for poly in bg_polys:
        cv2.fillPoly(gc, [np.int32(poly)], cv2.GC_BGD)
    for poly in fg_polys:
        cv2.fillPoly(gc, [np.int32(poly)], cv2.GC_FGD)
    cv2.grabCut(sm, gc, None, np.zeros((1, 65)), np.zeros((1, 65)), 8, cv2.GC_INIT_WITH_MASK)
    m = ((gc == 1) | (gc == 3)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    m = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    inv = m.copy()
    cv2.floodFill(inv, np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8), (0, 0), 1)
    m = np.maximum(m, (inv == 0).astype(np.uint8)).astype(np.float32)
    big = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mm = cv2.resize(m, (big.shape[1], big.shape[0]), interpolation=cv2.INTER_LINEAR)
    f = big.astype(np.float32) / 255                       # BGR
    gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    notgreen = np.clip(0.5 + (f[..., 2] - f[..., 1]) * 2.0 + (f[..., 0] - f[..., 1]) * 0.8, 0, 1)
    a = np.clip(guided(0.6 * notgreen + 0.4 * gray, mm, 4, 1e-3), 0, 1)
    hard = (mm > 0.5).astype(np.uint8)
    band = cv2.dilate(hard, np.ones((9, 9))) - cv2.erode(hard, np.ones((9, 9)))
    alpha = np.clip((np.where(band > 0, a, mm) - 0.08) / 0.84, 0, 1)
    key = cv2.GaussianBlur(np.clip((f[..., 1] - np.maximum(f[..., 2], f[..., 0]) - 0.02) / 0.06, 0, 1), (0, 0), 1)
    alpha = cv2.morphologyEx(alpha * (1 - key), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # grass blades in front of the belly punch holes into the matte: close them and inpaint the fur
    solid = cv2.morphologyEx((alpha > 0.5).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    inv = solid.copy()
    cv2.floodFill(inv, np.zeros((inv.shape[0] + 2, inv.shape[1] + 2), np.uint8), (0, 0), 1)
    holes = ((inv == 0) | (solid > 0)) & (alpha < 0.6) & (mm > 0.5)
    holes = cv2.erode(holes.astype(np.uint8), np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(holes)                 # only blade-sized holes; big
    holes = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] < 250]).astype(np.uint8)  # gaps are real
    big = cv2.inpaint(big, cv2.dilate(holes, np.ones((3, 3), np.uint8)), 6, cv2.INPAINT_TELEA)
    f = big.astype(np.float32) / 255
    alpha = np.maximum(alpha, cv2.GaussianBlur(holes.astype(np.float32), (0, 0), 1.2))
    f[..., 1] = np.minimum(f[..., 1], np.maximum(f[..., 2], f[..., 0]))      # despill
    return np.dstack([f[..., ::-1], alpha]).astype(np.float32)


def place(rgba: np.ndarray, x: int, y: int) -> np.ndarray:
    return canvas.place(rgba, W, H, int(x), int(y))


def ground_row(alpha: np.ndarray) -> int:
    rows = np.where(alpha.max(axis=1) > 0.5)[0]
    return int(rows[-1])


# ---------------------------------------------------------------------------------------------------
# steel
# ---------------------------------------------------------------------------------------------------
RUST = noise.fbm(W, H, 46, 5, seed=11)
RUST_FINE = noise.fbm(W, H, 7, 3, seed=12)
STREAK = cv2.resize(noise.fbm(W // 8, H, 30, 3, seed=13), (W, H))     # vertical rust runs


class Steel:
    """Accumulates shaded bars (painter's order) into an RGBA layer."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.rgb = np.zeros((H, W, 3), np.float32)
        self.a = np.zeros((H, W), np.float32)

    def bar(self, p0, p1, z0: float, z1: float, r: float = R_BAR, flat: bool = False, wet: float = 1.0,
            fog: float = 0.0):
        """A round (or flat strap) bar between 3D points p0 and p1 (x, y, z), shaded as metal."""
        a2 = np.array(proj(*p0))
        b2 = np.array(proj(*p1))
        r0, r1 = r * ppm(z0), r * ppm(z1)
        rmax = max(r0, r1) + 2
        x_lo = int(max(0, min(a2[0], b2[0]) - rmax))
        x_hi = int(min(W, max(a2[0], b2[0]) + rmax + 1))
        y_lo = int(max(0, min(a2[1], b2[1]) - rmax))
        y_hi = int(min(H, max(a2[1], b2[1]) + rmax + 1))
        if x_hi <= x_lo or y_hi <= y_lo:
            return
        yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi].astype(np.float32)
        d = b2 - a2
        L = max(np.hypot(*d), 1e-3)
        t = d / L
        nrm = np.array([-t[1], t[0]])
        qx, qy = xx - a2[0], yy - a2[1]
        along = qx * t[0] + qy * t[1]
        s = np.clip(along / L, 0, 1)
        rr = r0 + (r1 - r0) * s
        perp = qx * nrm[0] + qy * nrm[1]
        cov = np.clip(rr - np.abs(perp) + 0.5, 0, 1) * np.clip(along + 0.5, 0, 1) * np.clip(L - along + 0.5, 0, 1)
        if cov.max() <= 0:
            return
        u = np.clip(perp / np.maximum(rr, 0.5), -1, 1)
        if flat:
            u = u * 0.35
        nz = np.sqrt(1 - u * u)
        N = np.stack([u * nrm[0], u * nrm[1], nz], -1)
        diff = np.clip(N @ LIGHT, 0, 1)
        hv = LIGHT + np.array([0, 0, 1.0])
        hv /= np.linalg.norm(hv)
        spec = np.clip(N @ hv, 0, 1) ** 40
        sl = (slice(y_lo, y_hi), slice(x_lo, x_hi))
        bias = self.rng.normal(0, 0.08)                                  # every bar rusts differently
        rust = canvas.smoothstep(0.42, 0.85, RUST[sl] * 0.7 + RUST_FINE[sl] * 0.3 + (STREAK[sl] - 0.5) * 0.5 + bias)
        iron = np.array([0.125, 0.12, 0.115])
        brown = np.array([0.25, 0.155, 0.095])
        orange = np.array([0.40, 0.22, 0.11])
        base = iron + (brown - iron) * rust[..., None]
        base = base + (orange - base) * (canvas.smoothstep(0.7, 0.95, RUST_FINE[sl]) * rust)[..., None] * 0.6
        ambient = 0.30 + 0.25 * (-N[..., 1] * 0.5 + 0.5)                  # sky above, ground below
        col = base * (ambient + 0.95 * diff)[..., None] + (spec * 0.45 * wet * (1 - rust * 0.8))[..., None]
        col = col + np.array([0.06, 0.08, 0.05]) * ((1 - nz) * 0.6)[..., None]   # green jungle bounce at the rims
        if fog:
            col = col + (HAZE - col) * fog
        self.rgb[sl] = self.rgb[sl] * (1 - cov[..., None]) + col * cov[..., None]
        self.a[sl] = self.a[sl] + cov * (1 - self.a[sl])

    def rgba(self) -> np.ndarray:
        return np.dstack([self.rgb, self.a]).astype(np.float32)


def fog_at(z: float) -> float:
    return float(np.clip((z - 4.0) / 30.0, 0, 0.12))


def panel_vertical(st: Steel, x: float, z: float, r: float = R_BAR, y0: float = 0.05, y1: float = TOP):
    st.bar((x, y0, z), (x, y1, z), z, z, r, fog=fog_at(z))


def rail_x(st: Steel, y: float, z: float, xa: float, xb: float, r: float = 0.025, flat: bool = True):
    st.bar((xa, y, z), (xb, y, z), z, z, r, flat=flat, fog=fog_at(z))


def rail_z(st: Steel, x: float, y: float, za: float, zb: float, r: float = 0.025, flat: bool = True):
    st.bar((x, y, za), (x, y, zb), za, zb, r, flat=flat, fog=fog_at(za))


# ---------------------------------------------------------------------------------------------------
REQUEST = "Create two realistic tigers in a cage, and the cage is in the jungle"
PLAN = [
    "Search the pattern library and knowledge base for tiger, fur, forest and compositing lessons",
    "Research CC0 jungle and tiger photos and choose tigers whose light and camera angle can be matched",
    "Measure the jungle plate: vanishing point, eye level, camera height and pixels-per-metre on the ground",
    "Crop the jungle plate to a landscape frame and keep it as a locked Original layer",
    "Cut out both tigers with soft fur-aware masks (GrabCut, guided edge, green key and despill)",
    "Scale and place the tigers on the ground plane inside the cage: walker at the back left, lying tiger front right",
    "Match the tigers to the plate's soft overcast light with clipped adjustment layers",
    "Ground the tigers: contact shadows, ambient occlusion and grass over the cut edges",
    "Paint the cage in perspective: back panel, side panels and roof bars behind or beside the tigers",
    "Paint the front panel in front of the tigers: rusted round bars, frame, door, hinges, padlock and chain",
    "Ground the cage: occlusion under the rails and plants growing through the bars",
    "Integrate with the jungle: light wrap on the fur, vines on the roof, humid haze in depth",
    "Grade the whole image, add vignette and grain; render previews, inspect and fix defects",
    "Export PNG/JPEG and the layered ORA, credit the sources, save the lessons to the knowledge base",
]


def main() -> None:
    paths = {k: download(u, n) for k, (u, n) in SRC.items()}
    plate_path = INPUTS / "wp-cc0_jungle-trail_crop.jpg"
    full = cv2.imread(str(paths["jungle"]))
    cv2.imwrite(str(plate_path), full[CROP_Y0:CROP_Y0 + H, :W], [cv2.IMWRITE_JPEG_QUALITY, 97])

    e = PhotoEdit(REQUEST, PLAN, plate_path, name="Two tigers in a jungle cage", seed=5,
                  credit={"jungle": "https://wordpress.org/photos/photo/3856b152f8/ (CC0)",
                          "tiger walking": "https://wordpress.org/photos/photo/505622783d/ (CC0)",
                          "tiger lying": "https://wordpress.org/photos/photo/2516602bb2/ (CC0)"})
    plate = e.photo[..., :3]

    e.step(1, "reused knowledge: subjects/animals/tiger, materials/fur, techniques/seamless-compositing")
    e.note("Knowledge says a painted tiger cannot pass as a photo: tigers are composited from CC0 photos")
    e.step(2)
    e.note("Walking tiger: overcast zoo photo, eye-level, complete body and tail. Lying tiger: full body, "
           "sunlit, higher camera - needs its contrast and sun warmth reduced")
    e.step(3)
    e.note(f"Trail vanishing point {VP}, focal {F:.0f}px, camera height {CAM_H} m (trail ~3 m wide at frame bottom)")
    e.step(4, "plate cropped y 1500..3516 of the 3024x4032 photo")

    # ---- tigers -----------------------------------------------------------------------------------
    e.step(5)
    k = 0.7737
    walk = cut_tiger(paths["walk"], (300, 160, 1085, 660),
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
                               [(952, 534), (990, 534), (990, 544), (952, 544)]], scale=0.334)
    walk = walk[:, ::-1].copy()                                     # walks to the right, toward the other tiger
    lie = cut_tiger(paths["lie"], (12, 240, 1050, 785),
                    bg_polys=[[(936, 277), (993, 277), (993, 358), (944, 358)],
                              [(801, 630), (911, 626), (911, 675), (801, 675)]],
                    fg_polys=[[(300, 380), (700, 340), (850, 450), (600, 560), (350, 520)]], scale=0.466)

    e.step(6)
    z_walk, z_lie = 5.7, 4.95
    gw = VP[1] + F * CAM_H / z_walk                                  # ground line under the walker
    gl = VP[1] + F * CAM_H / z_lie + 40                              # lying tiger's front paws (nearer)
    wx, wy = 600, int(gw - ground_row(walk[..., 3]))
    lx, ly = 1310, int(gl - ground_row(lie[..., 3]))
    walk_full, lie_full = place(walk, wx, wy), place(lie, lx, ly)
    e.note(f"walker at Z={z_walk} m ({ppm(z_walk):.0f} px/m, ground y {gw:.0f}); "
           f"lying tiger at Z={z_lie} m ({ppm(z_lie):.0f} px/m)")

    # ---- back of the cage (behind both tigers) ------------------------------------------------------
    e.step(9, "back panel")
    occ = np.zeros((H, W), np.float32)

    def ground_line(xa, za, xb, zb, width_m=0.10, strength=1.0):
        pa, pb = proj(xa, 0, za), proj(xb, 0, zb)
        wpx = max(3, int(width_m * ppm(min(za, zb))))
        cv2.line(occ, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), strength, wpx, cv2.LINE_AA)

    ground_line(X0, Z1, X1, Z1)
    ground_line(X0, Z0, X0, Z1)
    ground_line(X1, Z0, X1, Z1)
    occ_back = canvas.blur(occ, 9) * 0.75
    e.add("Cage - ground occlusion (back, sides)", canvas.layer(np.zeros((H, W, 3)) + [0.08, 0.07, 0.05], occ_back))

    floor = np.zeros((H, W), np.float32)                                  # roof + vines shade the cage floor
    cv2.fillPoly(floor, [np.int32([proj(X0, 0, Z0), proj(X1, 0, Z0), proj(X1, 0, Z1), proj(X0, 0, Z1)])], 1.0)
    e.add("Cage - floor occlusion", canvas.layer(np.zeros((H, W, 3)) + [0.10, 0.10, 0.08], canvas.blur(cv2.erode(floor, np.ones((25, 25), np.uint8)), 22) * 0.2),
          blend="multiply")
    back = Steel(1)
    for x in np.arange(X0, X1 + 1e-6, 0.3):
        panel_vertical(back, x, Z1)
    for y in (0.05, 1.15, TOP):
        rail_x(back, y, Z1, X0, X1, r=0.03)
    e.add("Cage - back panel", back.rgba())

    # walker
    e.step(8, "walker shadow")
    wa = walk_full[..., 3]

    def contact(alpha, ground_y, squash=0.18, blur=10, depth=50):
        ys = np.arange(H, dtype=np.float32)[:, None]
        near = np.clip(1 - (ground_y - ys) / depth, 0, 1) * alpha            # the part of the body near the ground
        mapy = (ground_y + (ys - ground_y) / squash).astype(np.float32)
        mapx = np.repeat(np.arange(W, dtype=np.float32)[None], H, 0)
        flat = cv2.remap(alpha, mapx, np.repeat(mapy, W, 1), cv2.INTER_LINEAR, borderValue=0)
        return np.clip(canvas.blur(flat, blur) * 0.55 + canvas.blur(near, 4) * 0.8, 0, 1)

    sw = contact(wa, gw)
    e.add("Tiger 1 - contact shadow", canvas.layer(np.zeros((H, W, 3)) + [0.06, 0.05, 0.03], sw * 0.85),
          blend="multiply")
    e.step(6, "walker layer")
    e.add("Tiger 1 (walking)", walk_full)
    e.mask_from_array("Tiger 1 (walking)", np.ones((H, W)))              # editable mask for later refinement
    e.step(7, "match the walker to the plate")
    e.adjust("Tiger 1 - tone", "curves", {"points": [[0, 8], [64, 58], [128, 118], [192, 186], [255, 240]]},
             on="Tiger 1 (walking)")
    e.adjust("Tiger 1 - saturation", "hue_saturation", {"saturation": -0.32}, on="Tiger 1 (walking)")
    e.adjust("Tiger 1 - jungle ambient", "color_balance",
             {"shadows": [-0.03, 0.04, 0.02], "midtones": [-0.02, 0.02, 0.0]}, on="Tiger 1 (walking)")

    # sides and roof (beside / above the tigers)
    e.step(9, "side panels and roof")
    side = Steel(2)
    zs = np.arange(Z1, Z0 - 1e-6, -0.44)
    for z in zs:                                                         # far to near
        panel_vertical(side, X0, z)
        panel_vertical(side, X1, z)
    for y in (0.05, 1.15, TOP):
        rail_z(side, X0, y, Z0, Z1, r=0.03)
        rail_z(side, X1, y, Z0, Z1, r=0.03)
    for x in np.arange(X0, X1 + 1e-6, 0.5):
        rail_z(side, x, TOP, Z0, Z1, r=0.018, flat=False)
    for z in np.arange(Z1, Z0 - 1e-6, -0.55):
        rail_x(side, TOP, z, X0, X1, r=0.025)
    e.add("Cage - sides and roof", side.rgba())

    # lying tiger
    e.step(8, "lying tiger shadow")
    la = lie_full[..., 3]
    sl = contact(la, gl - 10, squash=0.3, blur=18, depth=140)
    e.add("Tiger 2 - contact shadow", canvas.layer(np.zeros((H, W, 3)) + [0.06, 0.05, 0.03], np.clip(sl * 1.1, 0, 0.9)),
          blend="multiply")
    e.step(6, "lying tiger layer")
    e.add("Tiger 2 (lying)", lie_full)
    e.mask_from_array("Tiger 2 (lying)", np.ones((H, W)))
    e.step(7, "take the sun out of the lying tiger")
    e.adjust("Tiger 2 - tone", "curves", {"points": [[0, 4], [64, 44], [128, 98], [192, 160], [255, 218]]},
             on="Tiger 2 (lying)")
    e.adjust("Tiger 2 - saturation", "hue_saturation", {"saturation": -0.12}, on="Tiger 2 (lying)")
    e.adjust("Tiger 2 - jungle ambient", "color_balance",
             {"shadows": [-0.03, 0.03, 0.01], "midtones": [0.03, 0.0, -0.04], "highlights": [0.0, 0.0, -0.03]},
             on="Tiger 2 (lying)")

    e.step(8, "grass over the cut edges")
    rng = e.p.rng(3)
    tufts = np.zeros((H, W, 4), np.float32)
    for name, alpha, gy in (("lie", la, gl), ("walk", wa, gw)):
        cols = np.where(alpha.max(axis=0) > 0.5)[0]
        x_lo, x_hi = int(cols.min()), int(cols.max())
        g = brush.grass(x_hi - x_lo + 160, 260, 120, 250, density=0.010 if name == "lie" else 0.006,
                        length=(18, 70) if name == "lie" else (12, 48),
                        colors=("#24361a", "#3f5a24", "#6f7f3a", "#8b8452"), lean=12, thickness=1.6,
                        seed=int(rng.integers(1e6)))
        # keep the tufts where the tiger touches the ground
        bottom = np.zeros(W, np.float32)
        for x in range(x_lo, x_hi):
            ys = np.where(alpha[:, x] > 0.4)[0]
            bottom[x] = ys[-1] if len(ys) else 0
        gfull = place(g, x_lo - 80, int(gy - 250 + 40))
        yy = np.arange(H, dtype=np.float32)[:, None]
        keep = canvas.smoothstep(60, 10, np.abs(yy - bottom[None, :])) * (bottom[None, :] > 0)
        keep = canvas.blur(keep.astype(np.float32), 6)
        gfull[..., 3] *= np.clip(keep * 1.6, 0, 1)
        tufts = canvas.over(tufts, gfull)
    e.add("Grass over the paws", tufts)

    # light wrap: the blurred plate bleeds onto the fur edges
    e.step(12, "light wrap")
    env = canvas.blur(plate, 18)
    wrap = np.zeros((H, W), np.float32)
    for a in (wa, la):
        inner = canvas.blur(a, 5)
        wrap = np.maximum(wrap, np.clip(a - inner * 0.0, 0, 1) * np.clip(1 - inner, 0, 1) * 2.2)
    e.add("Light wrap (fur edges)", canvas.layer(env, np.clip(wrap, 0, 0.6)), blend="screen", opacity=0.45)

    # ---- front of the cage ------------------------------------------------------------------------
    e.step(11, "ground occlusion under the front rail")
    occ[:] = 0
    ground_line(X0, Z0, X1, Z0, width_m=0.16)
    e.add("Cage - ground occlusion (front)",
          canvas.layer(np.zeros((H, W, 3)) + [0.07, 0.06, 0.04], np.clip(canvas.blur(occ, 14) * 1.1, 0, 0.92)))

    e.step(10, "front panel, frame and door")
    front = Steel(3)
    for x in np.arange(X0, X1 + 1e-6, PITCH):
        if DOOR[0] + 0.05 < x < DOOR[1] - 0.05:
            continue
        panel_vertical(front, x, Z0, r=R_BAR)
    for y in (0.06, 1.15):
        rail_x(front, y, Z0, X0, DOOR[0], r=0.035)
        rail_x(front, y, Z0, DOOR[1], X1, r=0.035)
    rail_x(front, TOP, Z0, X0, X1, r=0.04)
    rail_x(front, 0.06, Z0, DOOR[0], DOOR[1], r=0.035)
    # door: its own frame, standing 2 cm proud of the front
    zd = Z0 - 0.02
    for x in np.arange(DOOR[0] + PITCH, DOOR[1] - 0.01, PITCH):
        panel_vertical(front, x, zd, r=R_BAR, y0=0.12, y1=1.85)
    for y in (0.12, 1.05, 1.85):
        rail_x(front, y, zd, DOOR[0] + 0.03, DOOR[1] - 0.03, r=0.032)
    for x in (DOOR[0] + 0.03, DOOR[1] - 0.03):
        front.bar((x, 0.12, zd), (x, 1.85, zd), zd, zd, 0.032, flat=True)
    for x in (DOOR[0], DOOR[1]):                                         # door posts of the cage
        front.bar((x, 0.0, Z0), (x, TOP, Z0), Z0, Z0, 0.035, flat=True)
    for y in (0.35, 1.6):                                                # hinges
        front.bar((DOOR[0] - 0.01, y - 0.06, zd - 0.01), (DOOR[0] - 0.01, y + 0.06, zd - 0.01), zd, zd, 0.03)
    for x in (X0, X1):                                                   # square corner posts
        front.bar((x, 0.0, Z0), (x, TOP + 0.03, Z0), Z0, Z0, 0.05, flat=True)
    e.add("Cage - front panel and door", front.rgba())

    # padlock and chain on the latch side of the door
    e.step(10, "padlock and chain")
    lock = np.zeros((H, W, 4), np.float32)
    cx, cy = proj(DOOR[1] - 0.01, 1.05, zd - 0.03)
    s = ppm(Z0)
    hasp = Steel(7)                                                      # latch: a staple welded on the post
    hasp.bar((DOOR[1] - 0.07, 1.05, zd - 0.025), (DOOR[1] + 0.05, 1.05, zd - 0.025), zd, zd, 0.022, flat=True)
    lock = canvas.over(lock, hasp.rgba())
    body = np.zeros((H, W), np.float32)
    bw, bh = int(0.085 * s), int(0.095 * s)
    bx, by = int(cx - bw / 2), int(cy + 0.035 * s)
    cv2.rectangle(body, (bx, by), (bx + bw, by + bh), 1.0, -1, cv2.LINE_AA)
    shackle = np.zeros((H, W), np.float32)
    cv2.ellipse(shackle, (int(cx), by), (int(bw * 0.32), int(bh * 0.45)), 0, 180, 360, 1.0, max(2, int(0.011 * s)),
                cv2.LINE_AA)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    shade = np.clip(1.15 - (xx - bx) / max(bw, 1) * 0.6 - (yy - by) / max(bh, 1) * 0.35, 0.3, 1.2)
    brass = np.array([0.40, 0.31, 0.16]) * shade[..., None] * (0.75 + 0.5 * RUST_FINE[..., None])
    steel_c = np.array([0.45, 0.45, 0.44]) * shade[..., None]
    lock = canvas.over(lock, canvas.layer(steel_c, canvas.blur(shackle, 0.6)))
    lock = canvas.over(lock, canvas.layer(brass, canvas.blur(body, 0.6)))
    hole = np.zeros((H, W), np.float32)
    cv2.circle(hole, (int(cx), int(by + bh * 0.62)), max(2, int(0.007 * s)), 1.0, -1, cv2.LINE_AA)
    lock = canvas.over(lock, canvas.layer(np.zeros((H, W, 3)) + 0.04, hole))
    e.add("Padlock and chain", lock)
    e.add("Padlock - shadow on the door",
          canvas.layer(np.zeros((H, W, 3)) + 0.05, canvas.blur(np.roll(np.roll(body, 6, 0), 5, 1), 5) * 0.5),
          blend="multiply")

    # ---- jungle integration --------------------------------------------------------------------------
    e.step(12, "vines and leaves on the roof and corners")
    vines = np.zeros((H, W, 4), np.float32)
    rng = e.p.rng(9)
    leaf_cols = ["#1c2e14", "#283f1a", "#3a5524", "#4d6a2e", "#647f38"]
    top_y = proj(0, TOP, Z0)[1]

    def leaf(img, x, y, size, ang, col):
        """One leaf painted in a local patch (ellipse blade + lighter midrib, lit from above)."""
        r = int(size) + 3
        x0, y0 = int(x) - r, int(y) - r
        if x0 < 0 or y0 < 0 or x0 + 2 * r >= W or y0 + 2 * r >= H:
            return img
        m = np.zeros((2 * r, 2 * r), np.float32)
        tt = np.linspace(-1, 1, 24)
        wdt = size * 0.38 * (1 - tt ** 2) * (1 + 0.25 * tt)            # pointed tip, round base
        ca, sa = np.cos(np.radians(ang)), np.sin(np.radians(ang))
        pts = [(r + size * t * ca - w * sa, r + size * t * sa + w * ca) for t, w in zip(tt, wdt)]
        pts += [(r + size * t * ca + w * sa, r + size * t * sa - w * ca) for t, w in zip(tt[::-1], wdt[::-1])]
        cv2.fillPoly(m, [np.int32(np.round(np.array(pts) * 4))], 1.0, cv2.LINE_AA, shift=2)
        c = canvas.rgb(col) * (0.8 + 0.4 * rng.random())
        grad = np.linspace(1.15, 0.8, 2 * r, dtype=np.float32)[:, None, None]
        vein = np.zeros_like(m)
        dx, dy = np.cos(np.radians(ang)) * size, np.sin(np.radians(ang)) * size
        cv2.line(vein, (int(r - dx), int(r - dy)), (int(r + dx), int(r + dy)), 1.0, 1, cv2.LINE_AA)
        rgb_ = np.clip(c * grad + c * 0.35 * (vein * m)[..., None], 0, 1)
        sl = (slice(y0, y0 + 2 * r), slice(x0, x0 + 2 * r))
        img[sl] = canvas.over(img[sl], canvas.layer(rgb_, m))
        return img

    for start_x, n_hang in ((proj(X0, 0, Z0)[0] + 20, 2), (proj(X1, 0, Z0)[0] - 120, 2)):
        for _ in range(n_hang):
            x = start_x + rng.uniform(0, 260)
            length = rng.uniform(100, 300)
            pts = [(x, top_y)]
            for j in range(1, 6):
                pts.append((x + rng.normal(0, 14) + np.sin(j) * 10, top_y + length * j / 5))
            brush.stroke(vines, pts, "#2b3a1c", size=6, size_end=3.0, hardness=0.7)
            for j in range(int(length / 38)):
                ty = top_y + 20 + j * 38 + rng.uniform(-8, 8)
                tx = np.interp(ty, [p[1] for p in pts], [p[0] for p in pts])
                side_ = 1 if j % 2 else -1
                vines = leaf(vines, tx + side_ * 20, ty, rng.uniform(18, 30), 60 + side_ * 40 + rng.normal(0, 15),
                             leaf_cols[int(rng.integers(len(leaf_cols)))])
    # creeper along the top rail
    for cxl in (proj(X0, 0, Z0)[0] + 60, proj(X1, 0, Z0)[0] - 90):        # creeper clumps on the top corners
        for _ in range(22):
            x = cxl + rng.normal(0, 70)
            vines = leaf(vines, x, top_y + rng.normal(-4, 14), rng.uniform(22, 40), rng.uniform(0, 180),
                         leaf_cols[int(rng.integers(3))])
    e.add("Vines on the cage", vines)
    e.add("Vines - shadow on the bars", canvas.layer(np.zeros((H, W, 3)) + 0.05,
                                                     canvas.blur(np.roll(vines[..., 3], 8, 0), 6) * 0.35),
          blend="multiply")

    e.step(11, "plants growing through the front rail")
    fy = proj(0, 0, Z0)[1]
    fg = brush.grass(W, 330, 150, 320, density=0.004, length=(20, 80),
                     colors=("#1b2a12", "#2f4a1c", "#4f6b2a", "#7a8a45", "#8c7a4a"), lean=14, thickness=2.0,
                     seed=21)
    fgf = place(fg, 0, int(fy - 270))
    xx_ = np.arange(W, dtype=np.float32)
    patch = canvas.smoothstep(0.6, 0.8, noise.fbm(W, 1, 260, 3, seed=4)[0])  # clumps, not a lawn
    fgf[..., 3] *= patch[None, :]
    fgf[..., 3] *= (xx_ > proj(X0, 0, Z0)[0] - 300)[None, :]
    e.add("Grass through the front rail", fgf)

    e.step(12, "humid haze in depth")
    yy = np.arange(H, dtype=np.float32)[:, None]
    hz = np.clip(1 - np.abs(yy - VP[1] + 260) / 600, 0, 1) ** 1.5 * 0.08
    hz = hz * np.ones((1, W), np.float32)
    hz *= 1 - canvas.blur(np.maximum(wa, la), 20) * 0.85                # keep the subjects crisp
    e.add("Humid haze", canvas.layer(np.zeros((H, W, 3)) + HAZE, hz), blend="screen")

    # ---- grade ----------------------------------------------------------------------------------------
    e.step(13, "grade")
    e.adjust("Grade - contrast", "curves", {"points": [[0, 6], [60, 52], [128, 128], [196, 202], [255, 250]]})
    e.adjust("Grade - jungle colour", "color_balance",
             {"shadows": [-0.03, 0.02, 0.03], "highlights": [0.03, 0.01, -0.03]})
    e.adjust("Grade - vibrance", "vibrance", {"amount": -0.06})
    e.add("Vignette", finish.vignette(W, H, amount=0.38, radius=0.8, softness=0.6), blend="multiply")
    e.add("Grain", finish.grain(W, H, amount=0.03, seed=3), blend="overlay", opacity=0.3)
    e.preview("composite")

    e.step(14)
    e.note("Limitations: the lying tiger was shot from a higher angle than the plate; bars are painted.")
    e.finish()


if __name__ == "__main__":
    main()
