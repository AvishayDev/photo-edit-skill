"""Harvest elements from photos and reuse them like a Photoshop custom brush.

You rarely find the exact prop you need as a clean asset. A retoucher instead takes it from any photo that
contains it:
* a hat from a beach crowd;
* leaves from a garden close-up;
* a padlock from a door.

``harvest_sprites`` splits a photo region into separate pieces (each leaf, each stone) by a segmentation
mask. ``stamp`` and ``scatter_along`` place them with rotation, scale, flipping and per-sprite colour jitter,
for vines, ground litter, flower beds or crowds of the same object. For one specific element (a hat, a
prop), cut it with ``cutout.cut_subject`` instead and then ``stamp`` it.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np


def leaf_mask(rgb: np.ndarray, *, min_green: float = 0.03, dark_gap: float = 0.35) -> np.ndarray:
    """Segment foliage into separate leaves: green, and brighter than the shadowed gaps between leaves.
    The gaps are found with a local-mean threshold."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    green = (g - np.maximum(r, b)) > -min_green
    bright = lum > cv2.GaussianBlur(lum, (0, 0), 25) * (1 - dark_gap) + 0.02
    m = cv2.morphologyEx((green & bright).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return m.astype(np.float32)


def harvest_sprites(rgb: np.ndarray, mask: np.ndarray, *, min_area: int = 400, max_area: int | None = None,
                    min_solidity: float = 0.6, max_count: int = 60, feather: float = 1.0, pad: int = 3
                    ) -> list[np.ndarray]:
    """Split ``mask`` into connected pieces and return them as RGBA sprites (largest first).
    Thin and ragged pieces are dropped (solidity = area / convex hull area)."""
    m = (mask > 0.5).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    out = []
    for i in np.argsort(-st[1:, cv2.CC_STAT_AREA]) + 1:
        area = st[i, cv2.CC_STAT_AREA]
        if area < min_area or (max_area and area > max_area):
            continue
        x, y, w, h = st[i, :4]
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(m.shape[1], x + w + pad), min(m.shape[0], y + h + pad)
        piece = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
        cnts, _ = cv2.findContours(piece, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
        if area / max(cv2.contourArea(hull), 1) < min_solidity:
            continue
        a = cv2.GaussianBlur(piece.astype(np.float32), (0, 0), feather) if feather > 0 else piece.astype(np.float32)
        out.append(np.dstack([rgb[y0:y1, x0:x1, :3], a]).astype(np.float32))
        if len(out) >= max_count:
            break
    return out


def transform_sprite(sprite: np.ndarray, *, scale: float = 1.0, angle: float = 0.0, flip: bool = False
                     ) -> np.ndarray:
    s = sprite[:, ::-1] if flip else sprite
    h, w = s.shape[:2]
    diag = int(np.ceil(np.hypot(h, w) * scale)) + 4
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[0, 2] += diag / 2 - w / 2
    M[1, 2] += diag / 2 - h / 2
    pm = s.astype(np.float32).copy()
    pm[..., :3] *= pm[..., 3:4]
    out = cv2.warpAffine(pm, M, (diag, diag), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    out[..., :3] /= np.maximum(out[..., 3:4], 1e-5)
    return out.astype(np.float32)


def stamp(canvas_rgba: np.ndarray, sprite: np.ndarray, x: float, y: float, *, scale: float = 1.0,
          angle: float = 0.0, flip: bool = False, tint: Sequence[float] = (1, 1, 1), opacity: float = 1.0
          ) -> np.ndarray:
    """Composite one transformed sprite centred at (x, y) into ``canvas_rgba`` in place (over)."""
    t = transform_sprite(sprite, scale=scale, angle=angle, flip=flip)
    t[..., :3] *= np.asarray(tint, np.float32)
    h, w = t.shape[:2]
    H, W = canvas_rgba.shape[:2]
    x0, y0 = int(round(x - w / 2)), int(round(y - h / 2))
    dx0, dy0, dx1, dy1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if dx1 <= dx0 or dy1 <= dy0:
        return canvas_rgba
    src = t[dy0 - y0:dy1 - y0, dx0 - x0:dx1 - x0]
    dst = canvas_rgba[dy0:dy1, dx0:dx1]
    sa = np.clip(src[..., 3:4] * opacity, 0, 1)
    da = dst[..., 3:4]
    oa = sa + da * (1 - sa)
    rgb = (src[..., :3] * sa + dst[..., :3] * da * (1 - sa)) / np.maximum(oa, 1e-6)
    canvas_rgba[dy0:dy1, dx0:dx1] = np.concatenate([rgb, oa], -1)
    return canvas_rgba


def scatter_along(canvas_rgba: np.ndarray, sprites: Sequence[np.ndarray], path: Sequence[Sequence[float]], *,
                  spacing: float = 30.0, scale: tuple[float, float] = (0.5, 1.0), jitter: float = 10.0,
                  angle_spread: float = 40.0, hang: float = 90.0, tint_jitter: float = 0.12,
                  scale_along: tuple[float, float] = (1.0, 1.0), seed: int = 0) -> np.ndarray:
    """Stamp sprites along a polyline: vines, garlands, litter lines. ``hang`` is the mean leaf angle
    relative to the path direction (90 = perpendicular); sides alternate."""
    rng = np.random.default_rng(seed)
    pts = np.asarray(path, np.float32)
    cum = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    total = float(cum[-1])
    n = max(1, int(total / spacing))
    for i in range(n):
        d = (i + rng.uniform(0, 1)) * total / n
        x, y = np.interp(d, cum, pts[:, 0]), np.interp(d, cum, pts[:, 1])
        k = min(int(np.searchsorted(cum, d)), len(pts) - 1)
        k0 = max(k - 1, 0)
        ang_path = np.degrees(np.arctan2(pts[k, 1] - pts[k0, 1], pts[k, 0] - pts[k0, 0] + 1e-6))
        side = 1 if i % 2 else -1
        ang = -(ang_path + side * hang + rng.normal(0, angle_spread / 2))
        s = rng.uniform(*scale) * np.interp(d / max(total, 1e-6), [0, 1], scale_along)
        tint = np.clip(1 + rng.normal(0, tint_jitter, 3) * np.array([0.6, 1.0, 0.6]), 0.6, 1.4)
        stamp(canvas_rgba, sprites[int(rng.integers(len(sprites)))], x + rng.normal(0, jitter),
              y + rng.normal(0, jitter), scale=s, angle=ang, flip=bool(rng.integers(2)), tint=tint)
    return canvas_rgba
