"""Measure the "look" of reference photos and match a composite to it.

A look is what you notice before you notice the subject:
* the tone curve: black point, median and white point;
* the colour of shadows, midtones and highlights (a green-teal jungle shade under warm sun);
* the amount of chroma;
* local contrast.

``analyze_look`` measures these on any number of reference images, for example the thumbnails of an image
search for the user's subject. ``match_look`` moves an image toward them with a monotone tone curve,
zone-weighted colour shifts in Lab, and a chroma scale. Apply it at partial strength, then judge by eye.
Store measured looks in ``knowledge/looks/<name>.json`` (``Look.save`` / ``Look.load``) to reuse them.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

PCTS = (2, 10, 25, 50, 75, 90, 98)


@dataclass
class Look:
    l_pcts: list[float]                         # Lab L (0..100) at PCTS
    zone_ab: dict[str, list[float]]             # mean (a, b) in shadows / midtones / highlights
    chroma: float                               # mean Lab chroma
    chroma_zone: dict[str, float]
    local_contrast: float                       # std of L minus its 8 px blur
    warmth: float                               # highlights b minus shadows b (+ = warm key over cool shade)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Look:
        return cls(**{k: d[k] for k in ("l_pcts", "zone_ab", "chroma", "chroma_zone", "local_contrast", "warmth")},
                   notes=d.get("notes", []))

    def save(self, path, *, title: str = "", sources: list | None = None) -> None:
        """Store a measured look in the knowledge base (``knowledge/looks/<name>.json``)."""
        Path(path).write_text(json.dumps({"title": title, "sources": sources or [], **self.to_dict()}, indent=1),
                              encoding="utf-8")

    @classmethod
    def load(cls, path) -> Look:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.clip(rgb[..., :3], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)


def _zones(L: np.ndarray, lo: float, hi: float) -> dict[str, np.ndarray]:
    sh = np.clip((hi - L) / max(hi - lo, 1e-3), 0, 1) ** 2
    hl = np.clip((L - lo) / max(hi - lo, 1e-3), 0, 1) ** 2
    mid = np.clip(1 - sh - hl, 0, 1)
    return {"shadows": sh, "midtones": mid, "highlights": hl}


def analyze_look(images: Iterable[np.ndarray], mask: np.ndarray | None = None) -> Look:
    """Measure the look of one or more float RGB images (0..1). The stats are pooled over all of them."""
    Ls, As, Bs, lcs = [], [], [], []
    for img in images:
        img = img[..., :3].astype(np.float32)
        if img.max() > 1.5:
            img = img / 255.0
        s = 900 / max(img.shape[:2])
        m = mask
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        lab = _lab(img)
        sel = np.ones(img.shape[:2], bool) if m is None else cv2.resize(m.astype(np.float32), img.shape[1::-1]) > 0.5
        Ls.append(lab[..., 0][sel])
        As.append(lab[..., 1][sel])
        Bs.append(lab[..., 2][sel])
        L = lab[..., 0]
        lcs.append(float(np.std(L - cv2.GaussianBlur(L, (0, 0), 8))))
    L = np.concatenate(Ls)
    A = np.concatenate(As)
    B = np.concatenate(Bs)
    p = np.percentile(L, PCTS)
    z = _zones(L, p[1], p[5])
    zone_ab = {k: [float((A * w).sum() / max(w.sum(), 1e-6)), float((B * w).sum() / max(w.sum(), 1e-6))]
               for k, w in z.items()}
    C = np.hypot(A, B)
    chroma_zone = {k: float((C * w).sum() / max(w.sum(), 1e-6)) for k, w in z.items()}
    look = Look(l_pcts=[float(v) for v in p], zone_ab=zone_ab, chroma=float(C.mean()), chroma_zone=chroma_zone,
                local_contrast=float(np.mean(lcs)),
                warmth=zone_ab["highlights"][1] - zone_ab["shadows"][1])
    look.notes = describe(look)
    return look


def describe(look: Look) -> list[str]:
    """Plain-language reading of a look, for the plan and the report."""
    out = []
    p = look.l_pcts
    out.append(f"black point L{p[0]:.0f}, median L{p[3]:.0f}, white point L{p[6]:.0f}"
               + (" - low-key" if p[3] < 40 else " - high-key" if p[3] > 62 else ""))
    sh, hl = look.zone_ab["shadows"], look.zone_ab["highlights"]

    def hue(ab):
        a, b = ab
        if abs(a) < 2 and abs(b) < 2:
            return "neutral"
        name = ("green" if a < -3 else "magenta" if a > 3 else "") + ("-yellow" if b > 6 else "-blue" if b < -4 else "")
        return name.strip("-") or "slightly tinted"

    out.append(f"shadows {hue(sh)} (a{sh[0]:+.1f} b{sh[1]:+.1f}), highlights {hue(hl)} (a{hl[0]:+.1f} b{hl[1]:+.1f})")
    out.append(f"chroma {look.chroma:.1f} ({'rich' if look.chroma > 28 else 'muted' if look.chroma < 15 else 'moderate'}),"
               f" local contrast {look.local_contrast:.1f}, warmth {look.warmth:+.1f}")
    return out


def match_look(rgb: np.ndarray, target: Look, *, strength: float = 1.0, tone: float = 1.0, color: float = 1.0,
               chroma: float = 1.0, mask: np.ndarray | None = None, source: Look | None = None) -> np.ndarray:
    """Move ``rgb`` (float 0..1) toward ``target``. ``source`` defaults to the image's own look (computed
    inside ``mask`` if given). Returns float RGB. Each component can be scaled separately."""
    img = np.clip(rgb[..., :3], 0, 1).astype(np.float32)
    src = source or analyze_look([img], mask)
    lab = _lab(img)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    # 1. tone: monotone curve through the percentile pairs
    xs = np.maximum.accumulate(np.array([0.0] + src.l_pcts + [100.0]) + np.arange(len(PCTS) + 2) * 1e-3)
    ys = np.maximum.accumulate(np.array([0.0] + target.l_pcts + [100.0]))
    L2 = L + (np.interp(L, xs, ys) - L) * tone * strength
    # 2. zone colour shifts
    z = _zones(L2, target.l_pcts[1], target.l_pcts[5])
    dA = sum(w * (target.zone_ab[k][0] - src.zone_ab[k][0]) for k, w in z.items())
    dB = sum(w * (target.zone_ab[k][1] - src.zone_ab[k][1]) for k, w in z.items())
    A2 = A + dA * color * strength
    B2 = B + dB * color * strength
    # 3. chroma
    ratio = np.clip(target.chroma / max(src.chroma, 1e-3), 0.6, 1.6)
    ratio = 1 + (ratio - 1) * chroma * strength
    out = cv2.cvtColor(np.dstack([np.clip(L2, 0, 100), A2 * ratio, B2 * ratio]).astype(np.float32),
                       cv2.COLOR_LAB2RGB)
    return np.clip(out, 0, 1)


def load_reference_tiles(path: str, boxes: Iterable[tuple[int, int, int, int]]) -> list[np.ndarray]:
    """Cut reference tiles out of one screenshot (for example an image-search grid the user shared).
    ``boxes`` are (x0, y0, x1, y1). Returns float RGB tiles."""
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    return [img[y0:y1, x0:x1] for x0, y0, x1, y1 in boxes]
