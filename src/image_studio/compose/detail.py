"""Give pieces from different cameras the same "lens": sharpness, local contrast and grain.

Typical mismatches:
* A phone plate is noisy and soft at 100%, while a DSLR subject is crisp and clean.
* An over-processed (HDR) source has halos and crunchy local contrast.

Measure with ``sharpness``, ``noise_level`` and ``local_contrast``. Then soften or sharpen and add matched
grain to the cleaner piece, and finish the whole image with one global clarity, sharpen and grain pass.
"""

from __future__ import annotations

import cv2
import numpy as np


def _lum(rgb: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)


def sharpness(rgb: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Variance of the Laplacian (higher = crisper)."""
    lap = cv2.Laplacian(_lum(rgb), cv2.CV_32F)
    return float(lap[mask > 0.5].var() if mask is not None else lap.var())


def noise_level(rgb: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Robust noise sigma from the median absolute deviation of a fine high-pass."""
    L = _lum(rgb)
    hp = L - cv2.GaussianBlur(L, (0, 0), 1.0)
    v = hp[mask > 0.5] if mask is not None else hp.ravel()
    return float(np.median(np.abs(v - np.median(v))) * 1.4826)


def local_contrast(rgb: np.ndarray, radius: float = 8.0) -> float:
    L = _lum(rgb)
    return float(np.std(L - cv2.GaussianBlur(L, (0, 0), radius)))


def clarity(rgb: np.ndarray, amount: float = 0.25, radius: float = 20.0, mask: np.ndarray | None = None) -> np.ndarray:
    """Midtone local contrast (Lightroom-style "clarity"): large-radius unsharp mask on luminance,
    weighted to spare deep shadows and highlights."""
    L = _lum(rgb)
    detail_ = L - cv2.GaussianBlur(L, (0, 0), radius)
    w = 4 * L * (1 - L)
    if mask is not None:
        w = w * mask
    gain = (L + detail_ * amount * w) / np.maximum(L, 1e-4)
    return np.clip(rgb[..., :3] * gain[..., None], 0, 1)


def high_pass(rgb: np.ndarray, radius: float = 18.0, gain: float = 1.2) -> np.ndarray:
    """Grey-centred high-pass of the luminance: put it on an overlay layer for non-destructive clarity."""
    L = _lum(rgb)
    hp = np.clip(0.5 + (L - cv2.GaussianBlur(L, (0, 0), radius)) * gain, 0, 1)
    return np.repeat(hp[..., None], 3, 2)


def sharpen(rgb: np.ndarray, amount: float = 0.5, radius: float = 1.0, threshold: float = 0.01) -> np.ndarray:
    """Unsharp mask with a threshold (no sharpening of noise and flat areas)."""
    d = rgb[..., :3] - cv2.GaussianBlur(rgb[..., :3], (0, 0), radius)
    m = (np.abs(_lum(d)) > threshold).astype(np.float32)[..., None]
    return np.clip(rgb[..., :3] + d * amount * m, 0, 1)


def add_grain(rgb: np.ndarray, sigma: float, *, size: float = 1.0, mono: float = 0.7, seed: int = 0,
              mask: np.ndarray | None = None) -> np.ndarray:
    """Luminance-weighted film or sensor grain of standard deviation ``sigma`` (0..1 units). Grain is
    strongest in the midtones, like a sensor."""
    rng = np.random.default_rng(seed)
    h, w = rgb.shape[:2]
    g = rng.normal(0, 1, (h, w, 3)).astype(np.float32)
    g = g * (1 - mono) + g[..., :1] * mono
    if size > 1:
        g = cv2.GaussianBlur(g, (0, 0), size * 0.5) * size
    L = _lum(rgb)[..., None]
    g = g * sigma * (0.5 + 2 * L * (1 - L))
    if mask is not None:
        g = g * mask[..., None]
    return np.clip(rgb[..., :3] + g, 0, 1)


def match_grain(piece: np.ndarray, plate: np.ndarray, *, piece_mask: np.ndarray | None = None,
                seed: int = 0) -> np.ndarray:
    """Add grain to ``piece`` until its noise level equals the plate's."""
    add = float(np.sqrt(max(noise_level(plate) ** 2 - noise_level(piece, piece_mask) ** 2, 0)))
    return add_grain(piece, add, seed=seed) if add > 1e-4 else piece[..., :3].copy()
