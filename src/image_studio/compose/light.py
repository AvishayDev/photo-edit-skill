"""Light that ties a composite together: one sun, one sky, the same shadows on everything.

* ``dapple_mask``: sun flecks through a canopy (bright irregular blobs with soft penumbras). Apply the same
  mask to the ground, the subjects and the props, so all of them sit under the same leaves.
* ``light_shafts``: volumetric rays from a sun position through gaps in a canopy mask.
* ``light_wrap``: background light bleeding over a subject's edge, the cue that kills the cut-out look.
* ``contact_shadow``: a dark core where the subject touches the ground plus a soft ambient-occlusion skirt.
* ``relight``: shade a cut-out with a pseudo-normal from its silhouette, so a new key and rim light can be
  added that match the scene.
"""

from __future__ import annotations

import cv2
import numpy as np

from image_studio.paint import noise


def dapple_mask(width: int, height: int, *, scale: float = 90.0, coverage: float = 0.35, softness: float = 3.0,
                stretch: tuple[float, float] = (1.0, 1.0), seed: int = 0) -> np.ndarray:
    """Sun-fleck mask (0 shade .. 1 sun). ``scale`` is the fleck size in px; on a receding ground plane use
    ``stretch=(1, 0.4)`` to squash flecks vertically. ``coverage`` is the sunlit fraction."""
    sw, sh = max(8, int(width / stretch[0])), max(8, int(height / stretch[1]))
    n = 0.65 * noise.fbm(sw, sh, scale, 4, seed=seed) + 0.35 * noise.fbm(sw, sh, scale / 3, 3, seed=seed + 1)
    n = cv2.resize(n, (width, height), interpolation=cv2.INTER_LINEAR)
    thr = np.percentile(n, 100 * (1 - coverage))
    m = np.clip((n - thr) / 0.035, 0, 1)
    return cv2.GaussianBlur(m, (0, 0), softness).astype(np.float32) if softness > 0 else m.astype(np.float32)


def light_shafts(width: int, height: int, origin: tuple[float, float], *, gaps: np.ndarray | None = None,
                 length: float = 0.9, decay: float = 0.965, samples: int = 64, seed: int = 0) -> np.ndarray:
    """Radial-blur ("god rays") from ``origin`` through a gaps mask (1 where the sky shows through the
    canopy). Without ``gaps``, a noise canopy is used. Returns a 0..1 intensity map."""
    if gaps is None:
        g = noise.fbm(width // 4, height // 4, 40, 4, seed=seed)
        gaps = cv2.resize(np.clip((g - 0.62) / 0.1, 0, 1), (width, height))
    small = 4
    gw, gh = width // small, height // small
    src = cv2.resize(gaps.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
    ox, oy = origin[0] / small, origin[1] / small
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    acc = np.zeros_like(src)
    w = 1.0
    for i in range(samples):
        t = 1 - length * i / samples
        acc += cv2.remap(src, ox + (xx - ox) * t, oy + (yy - oy) * t, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT) * w
        w *= decay
    acc /= max(acc.max(), 1e-6)
    return np.clip(cv2.resize(acc, (width, height), interpolation=cv2.INTER_CUBIC), 0, 1).astype(np.float32)


def light_wrap(alpha: np.ndarray, background: np.ndarray, *, width: float = 6.0, strength: float = 0.6) -> np.ndarray:
    """RGBA layer (blend: screen or normal at low opacity) carrying the blurred background onto the inner
    edge of a subject. ``background`` is float RGB of the plate behind the subject."""
    inner = cv2.GaussianBlur(alpha, (0, 0), width)
    edge = np.clip(alpha * (1 - inner) * 2.2, 0, 1) * strength
    env = cv2.GaussianBlur(background[..., :3], (0, 0), width * 3)
    return np.dstack([env, edge]).astype(np.float32)


def contact_shadow(alpha: np.ndarray, ground_y: float, *, squash: float = 0.2, blur: float = 12.0,
                   core_depth: float = 60.0, core_blur: float = 4.0, offset: tuple[float, float] = (0, 0)
                   ) -> np.ndarray:
    """Shadow mask for a subject standing or lying on a ground plane at row ``ground_y``: the silhouette
    flattened onto the ground (soft ambient occlusion) plus a tight dark core along the contact."""
    H, W = alpha.shape
    ys = np.arange(H, dtype=np.float32)[:, None]
    near = np.clip(1 - (ground_y - ys) / core_depth, 0, 1) * alpha
    mapy = np.repeat((ground_y + (ys - ground_y - offset[1]) / squash).astype(np.float32), W, 1)
    mapx = np.repeat(np.arange(W, dtype=np.float32)[None] - offset[0], H, 0)
    flat = cv2.remap(alpha.astype(np.float32), mapx, mapy, cv2.INTER_LINEAR, borderValue=0)
    soft = cv2.GaussianBlur(flat, (0, 0), blur)
    return np.clip(soft * 0.6 + cv2.GaussianBlur(near, (0, 0), core_blur) * 0.9, 0, 1).astype(np.float32)


def pseudo_normals(alpha: np.ndarray, *, roundness: float = 25.0) -> np.ndarray:
    """Normals from a silhouette: the distance to the edge, used as height (a rounded body)."""
    a = (alpha > 0.5).astype(np.uint8)
    d = np.clip(cv2.distanceTransform(a, cv2.DIST_L2, 5).astype(np.float32) / roundness, 0, 1)
    h = cv2.GaussianBlur(np.sqrt(d * (2 - d)), (0, 0), 3)
    gx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3)
    n = np.dstack([-gx * 6, -gy * 6, np.ones_like(h)])
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def relight(alpha: np.ndarray, light_dir: tuple[float, float, float], *, roundness: float = 25.0,
            wrap: float = 0.3) -> np.ndarray:
    """0..1 shading term for a cut-out lit from ``light_dir`` (x right, y down, z toward the camera). Use it
    as the mask of a warm key-light layer (screen or soft light) and its inverse for a shade layer."""
    n = pseudo_normals(alpha, roundness=roundness)
    L = np.asarray(light_dir, np.float32)
    L = L / np.linalg.norm(L)
    return (np.clip((n @ L + wrap) / (1 + wrap), 0, 1) * alpha).astype(np.float32)


def rim_mask(alpha: np.ndarray, light_dir_2d: tuple[float, float], *, width: float = 4.0) -> np.ndarray:
    """Thin rim on the silhouette edge facing a back light (2D screen direction the light comes FROM)."""
    edge = np.clip(alpha - cv2.GaussianBlur(alpha, (0, 0), width), 0, 1)
    dx, dy = light_dir_2d
    shifted = np.roll(np.roll(alpha, int(round(dy * width)), 0), int(round(dx * width)), 1)
    return np.clip(edge * 3 * (1 - shifted), 0, 1).astype(np.float32)
