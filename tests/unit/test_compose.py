import cv2
import numpy as np

from image_studio.compose import cutout, depth, detail, elements, light, look


def _scene(h=200, w=300):
    """Green 'foliage' background with an orange ellipse subject."""
    rng = np.random.default_rng(0)
    img = np.zeros((h, w, 3), np.float32)
    img[...] = (0.15, 0.45, 0.12)
    img += rng.normal(0, 0.02, img.shape).astype(np.float32)
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (w // 2, h // 2), (70, 45), 0, 0, 360, 1, -1)
    img[m > 0] = (0.85, 0.5, 0.15)
    return np.clip(img, 0, 1), m.astype(np.float32)


def test_cut_subject_finds_ellipse():
    img, m = _scene()
    rgba = cutout.cut_subject(img, (60, 40, 240, 160), proxy=300, key="green")
    a = rgba[..., 3] > 0.5
    iou = (a & (m > 0)).sum() / (a | (m > 0)).sum()
    assert iou > 0.9
    assert cutout.bottom_row(rgba[..., 3]) in range(140, 150)
    crop, (x0, y0) = cutout.trim(rgba)
    assert crop.shape[0] < 110 and x0 > 70


def test_despill_and_key():
    rgb = np.array([[[0.2, 0.8, 0.1], [0.9, 0.9, 0.9]]], np.float32)
    assert cutout.key_amount(rgb, "green")[0, 0] == 1 and cutout.key_amount(rgb, "green")[0, 1] == 0
    d = cutout.despill(rgb, "green")
    assert np.isclose(d[0, 0, 1], 0.2) and np.allclose(d[0, 1], 0.9)


def test_look_roundtrip_and_match(tmp_path):
    rng = np.random.default_rng(1)
    dark_green = np.clip(rng.normal(0.15, 0.05, (64, 64, 3)) * np.array([0.7, 1.0, 0.6]), 0, 1).astype(np.float32)
    bright_grey = np.clip(rng.normal(0.6, 0.1, (64, 64, 3)), 0, 1).astype(np.float32)
    target = look.analyze_look([dark_green])
    assert target.l_pcts[3] < 30 and target.zone_ab["midtones"][0] < 0
    out = look.match_look(bright_grey, target)
    after = look.analyze_look([out])
    assert abs(after.l_pcts[3] - target.l_pcts[3]) < 5
    target.save(tmp_path / "l.json", title="t")
    assert look.Look.load(tmp_path / "l.json").l_pcts == target.l_pcts
    assert look.describe(target)


def test_light_helpers():
    d = light.dapple_mask(120, 80, scale=20, coverage=0.3, seed=2)
    assert d.shape == (80, 120) and 0.15 < (d > 0.5).mean() < 0.45
    sh = light.light_shafts(120, 80, (60, -20), samples=16)
    assert sh.shape == (80, 120) and sh.max() <= 1.0001
    m = np.zeros((80, 120), np.float32)
    cv2.ellipse(m, (60, 40), (35, 22), 0, 0, 360, 1, -1)
    bg = np.ones((80, 120, 3), np.float32)
    wrap = light.light_wrap(m, bg, width=3)
    assert wrap[40, 60, 3] < 0.05 and wrap[..., 3].max() > 0.1
    cs = light.contact_shadow(m, ground_y=float(np.where(m.max(1) > 0)[0][-1]))
    assert cs.max() > 0.3
    r = light.relight(m, (1, 0, 0.5), roundness=10)
    ys, xs = np.where(m > 0)
    cy = int(ys.mean())
    assert r[cy, xs.max() - 3] > r[cy, xs.min() + 3]
    assert light.rim_mask(m, (1, 0)).max() > 0


def test_depth_helpers():
    assert depth.coc_px(5, 5) == 0 and depth.coc_px(1, 5, aperture_px=10) == 8
    img = np.zeros((40, 40, 4), np.float32)
    img[18:22, 18:22] = 1
    b = depth.lens_blur(img, 5)
    assert b[..., 3].max() < 1 and np.allclose(b[20, 20, :3], 1, atol=1e-3)
    dm = depth.plane_depth(60, 40, 20, 500, 1.6)
    assert dm[59, 0] < dm[30, 0]
    rgb = np.random.default_rng(0).random((60, 40, 3)).astype(np.float32)
    out = depth.depth_blur(rgb, dm, focus_m=dm[59, 0], aperture_px=20, max_radius=6)
    assert out.shape == rgb.shape
    hz = depth.aerial(rgb, dm, (0.5, 0.6, 0.7))
    assert np.abs(hz[0] - 0.6).mean() < np.abs(rgb[0] - 0.6).mean()


def test_detail_helpers():
    rng = np.random.default_rng(3)
    clean = np.full((64, 64, 3), 0.5, np.float32)
    noisy = np.clip(clean + rng.normal(0, 0.05, clean.shape), 0, 1).astype(np.float32)
    assert detail.noise_level(noisy) > detail.noise_level(clean) + 0.02
    m = detail.match_grain(clean, noisy)
    assert abs(detail.noise_level(m) - detail.noise_level(noisy)) < 0.02
    img, _ = _scene(80, 200)
    assert detail.sharpness(detail.sharpen(img, 1.0)) > detail.sharpness(img)
    assert detail.clarity(img).shape == img.shape and detail.high_pass(img).shape == img.shape


def test_harvest_and_scatter():
    rgb = np.zeros((100, 160, 3), np.float32)
    mask = np.zeros((100, 160), np.float32)
    for i, cx in enumerate((30, 80, 130)):
        cv2.ellipse(mask, (cx, 50), (18, 9), 20 * i, 0, 360, 1, -1)
    rgb[mask > 0] = (0.2, 0.6, 0.2)
    sprites = elements.harvest_sprites(rgb, mask, min_area=100)
    assert len(sprites) == 3 and sprites[0].shape[-1] == 4
    lm = elements.leaf_mask(np.dstack([rgb[..., 0] + 0.05, rgb[..., 1] + 0.05, rgb[..., 2] + 0.05]))
    assert lm[50, 80] == 1
    canvas = np.zeros((200, 300, 4), np.float32)
    elements.scatter_along(canvas, sprites, [(20, 20), (280, 180)], spacing=25, seed=1)
    assert canvas[..., 3].sum() > 1000
    before = canvas[..., 3].sum()
    elements.stamp(canvas, sprites[0], 150, 100, scale=2, angle=45, flip=True)
    assert canvas[..., 3].sum() >= before
