"""Extract subjects and elements from photos with edges that survive compositing.

``cut_subject`` is the work-horse:
1. GrabCut on a ~1200 px proxy, seeded with a rectangle plus optional background/foreground polygons. Use
   the polygons for rocks or ledges that share the subject's colours.
2. Keep the largest component and fill enclosed holes.
3. Upscale the matte and refine its edge with a guided filter, so fur and hair keep soft, partial alpha.
4. Optionally key out a background hue (grass is never a tiger, sky is never a hat) and despill it.
5. Optionally inpaint blade-sized holes (grass in front of a belly). Big holes are real gaps and are kept.

Inputs are uint8 BGR (as from ``cv2.imread``) or float RGB; the result is float RGBA (straight alpha).
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

Poly = Sequence[Sequence[float]]


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Edge-aware smoothing of ``src`` that follows the edges of ``guide`` (He et al. guided filter)."""
    guide = guide.astype(np.float32)
    src = src.astype(np.float32)
    k = (2 * radius + 1, 2 * radius + 1)
    mi, mp = cv2.blur(guide, k), cv2.blur(src, k)
    a = (cv2.blur(guide * src, k) - mi * mp) / (cv2.blur(guide * guide, k) - mi * mi + eps)
    b = mp - a * mi
    return cv2.blur(a, k) * guide + cv2.blur(b, k)


def _to_bgr_u8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    return cv2.cvtColor(np.clip(img[..., :3] * 255 + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    m = (mask > 0.5).astype(np.uint8)
    inv = m.copy()
    cv2.floodFill(inv, np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8), (0, 0), 1)
    return np.maximum(m, (inv == 0).astype(np.uint8)).astype(np.float32)


def key_amount(rgb: np.ndarray, key: str | None) -> np.ndarray:
    """How strongly each pixel belongs to a background hue: 'green' foliage/grass, 'blue' sky,
    'bright' a white or overcast sky, None for nothing."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    if key == "green":
        return np.clip((g - np.maximum(r, b) - 0.02) / 0.06, 0, 1)
    if key == "blue":
        return np.clip((b - np.maximum(r, g) - 0.03) / 0.08, 0, 1)
    if key == "bright":
        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
        sat = np.max(rgb, -1) - np.min(rgb, -1)
        return np.clip((lum - 0.78) / 0.12, 0, 1) * np.clip(1 - sat / 0.25, 0, 1)
    return np.zeros(rgb.shape[:2], np.float32)


def despill(rgb: np.ndarray, key: str | None) -> np.ndarray:
    """Remove the key colour's spill. Clamp to the max of the other two channels, never to one channel:
    clamping green to red turns white fur purple."""
    out = rgb.copy()
    if key == "green":
        out[..., 1] = np.minimum(out[..., 1], np.maximum(out[..., 0], out[..., 2]))
    elif key == "blue":
        out[..., 2] = np.minimum(out[..., 2], np.maximum(out[..., 0], out[..., 1]))
    return out


def cut_subject(img: np.ndarray, rect: tuple[int, int, int, int], *, bg_polys: Sequence[Poly] = (),
                fg_polys: Sequence[Poly] = (), scale: float = 1.0, proxy: int = 1200, key: str | None = None,
                fill_small_holes: int = 250, edge_radius: int = 4, iterations: int = 8) -> np.ndarray:
    """Cut a subject out of a photo.

    ``rect`` and the polygons are given in proxy coordinates: the image resized to ``proxy`` px wide.
    ``scale`` is the output scale relative to the source photo. Returns float RGBA (straight alpha).
    """
    bgr = _to_bgr_u8(img)
    s = proxy / bgr.shape[1]
    sm = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    gc = np.full(sm.shape[:2], cv2.GC_BGD, np.uint8)
    x0, y0, x1, y1 = (int(v) for v in rect)
    gc[y0:y1, x0:x1] = cv2.GC_PR_FGD
    for poly in bg_polys:
        cv2.fillPoly(gc, [np.int32(poly)], cv2.GC_BGD)
    for poly in fg_polys:
        cv2.fillPoly(gc, [np.int32(poly)], cv2.GC_FGD)
    cv2.grabCut(sm, gc, None, np.zeros((1, 65)), np.zeros((1, 65)), iterations, cv2.GC_INIT_WITH_MASK)
    m = ((gc == 1) | (gc == 3)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        m = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    m = fill_holes(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))

    big = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else bgr.copy()
    mm = cv2.resize(m, (big.shape[1], big.shape[0]), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(big, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    k = key_amount(rgb, key)
    guide = 0.6 * (1 - k) + 0.4 * gray if key else gray
    a = np.clip(guided_filter(guide, mm, edge_radius, 1e-3), 0, 1)
    hard = (mm > 0.5).astype(np.uint8)
    band = cv2.dilate(hard, np.ones((9, 9))) - cv2.erode(hard, np.ones((9, 9)))
    alpha = np.clip((np.where(band > 0, a, mm) - 0.08) / 0.84, 0, 1)
    if key:
        alpha = alpha * (1 - cv2.GaussianBlur(k, (0, 0), 1.0))
        alpha = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if fill_small_holes > 0:
        solid = cv2.morphologyEx((alpha > 0.5).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        holes = ((fill_holes(solid) > 0) & (alpha < 0.6) & (mm > 0.5)).astype(np.uint8)
        holes = cv2.erode(holes, np.ones((3, 3), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(holes)
        holes = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] < fill_small_holes]).astype(np.uint8)
        if holes.any():
            big = cv2.inpaint(big, cv2.dilate(holes, np.ones((3, 3), np.uint8)), 6, cv2.INPAINT_TELEA)
            rgb = cv2.cvtColor(big, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            alpha = np.maximum(alpha, cv2.GaussianBlur(holes.astype(np.float32), (0, 0), 1.2))
    rgb = despill(rgb, key)
    return np.dstack([rgb, alpha]).astype(np.float32)


def cut_by_key(img: np.ndarray, key: str, *, softness: float = 1.0, choke: int = 0) -> np.ndarray:
    """Pull an element off a plain background (sky, white backdrop) with a colour key."""
    bgr = _to_bgr_u8(img)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    alpha = 1 - key_amount(rgb, key)
    if choke:
        alpha = cv2.erode(alpha, np.ones((2 * choke + 1, 2 * choke + 1), np.uint8))
    alpha = cv2.GaussianBlur(alpha, (0, 0), softness) if softness > 0 else alpha
    return np.dstack([despill(rgb, key), alpha]).astype(np.float32)


def bottom_row(alpha: np.ndarray, threshold: float = 0.5) -> int:
    """Lowest row of a cut-out: the row that touches the ground."""
    rows = np.where(alpha.max(axis=1) > threshold)[0]
    return int(rows[-1]) if len(rows) else alpha.shape[0] - 1


def trim(rgba: np.ndarray, pad: int = 4) -> tuple[np.ndarray, tuple[int, int]]:
    """Crop an RGBA cut-out to its alpha bounding box; returns (crop, (x0, y0))."""
    ys, xs = np.where(rgba[..., 3] > 0.02)
    if not len(xs):
        return rgba, (0, 0)
    x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    x1, y1 = min(rgba.shape[1], xs.max() + pad + 1), min(rgba.shape[0], ys.max() + pad + 1)
    return rgba[y0:y1, x0:x1].copy(), (int(x0), int(y0))
