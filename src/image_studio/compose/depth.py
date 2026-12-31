"""Depth cues that make separate pieces share one camera.

* Depth of field: a real lens focused on the subject blurs both the foreground leaves and the far jungle.
  Blur every layer by its distance from the focus plane (circle of confusion ~ |1/d - 1/d_focus|).
* Aerial perspective: distance lowers contrast and shifts colour toward the haze or sky colour.
"""

from __future__ import annotations

import cv2
import numpy as np


def coc_px(distance_m: float, focus_m: float, *, aperture_px: float = 40.0) -> float:
    """Blur radius in px of something at ``distance_m`` when the lens focuses at ``focus_m``.
    ``aperture_px`` sets how shallow the depth of field is: a blur of aperture_px * |1/d - 1/f| m^-1."""
    return float(aperture_px * abs(1.0 / max(distance_m, 1e-3) - 1.0 / max(focus_m, 1e-3)))


def lens_blur(img: np.ndarray, radius: float) -> np.ndarray:
    """Disc-shaped (bokeh-like) blur. Premultiplies RGBA, so edges do not darken."""
    if radius < 0.4:
        return img.copy()
    r = int(np.ceil(radius))
    k = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
    cv2.circle(k, (r, r), max(1, int(round(radius))), 1.0, -1, cv2.LINE_AA)
    k /= k.sum()
    if img.shape[-1] == 4:
        pm = img.astype(np.float32).copy()
        pm[..., :3] *= pm[..., 3:4]
        b = cv2.filter2D(pm, -1, k, borderType=cv2.BORDER_REFLECT)
        b[..., :3] /= np.maximum(b[..., 3:4], 1e-5)
        return b.astype(np.float32)
    return cv2.filter2D(img.astype(np.float32), -1, k, borderType=cv2.BORDER_REFLECT)


def depth_blur(img: np.ndarray, depth: np.ndarray, focus_m: float, *, aperture_px: float = 40.0,
               levels: int = 6, max_radius: float = 24.0) -> np.ndarray:
    """Variable blur by a per-pixel depth map (metres). Blends a stack of disc blurs by the
    circle-of-confusion radius."""
    coc = np.clip(aperture_px * np.abs(1 / np.maximum(depth, 1e-3) - 1 / focus_m), 0, max_radius)
    radii = np.linspace(0, float(coc.max()), levels)
    out = np.zeros_like(img, dtype=np.float32)
    idx = np.interp(coc, radii, np.arange(levels)) if coc.max() > 0 else np.zeros_like(coc)
    lo = np.floor(idx).astype(int)
    t = (idx - lo)[..., None]
    hi = np.minimum(lo + 1, levels - 1)
    for i, r in enumerate(radii):
        w = ((lo == i)[..., None] * (1 - t)) + ((hi == i)[..., None] * t)
        if w.max() > 0:
            out += lens_blur(img, r) * w
    return out


def aerial(img: np.ndarray, depth: np.ndarray, haze_rgb, *, half_distance: float = 60.0,
           max_amount: float = 0.5) -> np.ndarray:
    """Mix toward ``haze_rgb`` with distance: amount = max * (1 - 2^(-d / half_distance))."""
    amt = max_amount * (1 - np.power(2.0, -depth / half_distance))
    out = img.copy()
    out[..., :3] = img[..., :3] + (np.asarray(haze_rgb, np.float32) - img[..., :3]) * amt[..., None]
    return out


def plane_depth(height: int, width: int, horizon_y: float, focal_px: float, camera_h: float,
                far: float = 200.0) -> np.ndarray:
    """Depth of a flat ground plane below the horizon (and ``far`` above it)."""
    ys = np.arange(height, dtype=np.float32)[:, None]
    d = focal_px * camera_h / np.maximum(ys - horizon_y, 1e-3)
    d = np.where(ys > horizon_y + 1, d, far)
    return np.repeat(np.minimum(d, far), width, 1).astype(np.float32)
