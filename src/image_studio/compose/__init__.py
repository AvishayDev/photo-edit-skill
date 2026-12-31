"""Photoreal compositing toolkit: the things a retoucher does to make pieces from different photos read as one
photograph. Use it when a request asks for realism and convincing subjects must come from licensed photos
(see ``skills/image-studio/references/realism-playbook.md``).

Conventions match :mod:`image_studio.paint`:
* RGB is float32 in 0..1, (H, W, 3).
* RGBA is straight alpha, (H, W, 4).
* Masks are float32 in 0..1, (H, W).

Modules:
    cutout    subject and element extraction: GrabCut with hints, fur-aware edge, colour key, despill and
              hole fill
    look      measure a reference set's look (tone curve, zone colours, chroma, contrast, warmth) and
              match a composite to it
    light     dappled sun, light shafts, light wrap, contact and ambient-occlusion shadows, relighting a
              cut-out to a scene key
    depth     depth-of-field blur by depth, aerial perspective and haze
    detail    clarity (local contrast), sharpening and matched grain, so pasted pieces share one "lens"
    elements  harvest sprites (leaves, hats, props) from photos, and scatter or stamp them like a custom
              brush
"""

from image_studio.compose import cutout, depth, detail, elements, light, look

__all__ = ["cutout", "depth", "detail", "elements", "light", "look"]
