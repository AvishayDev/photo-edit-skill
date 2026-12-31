---
title: Cel-shaded cartoon with ink outlines
category: techniques
tags: [cartoon, cel shading, toon, outline, ink, comic, character, cat, flat colour]
aliases: [toon shading, cartoon style, inked cartoon]
confidence: medium
reviewed: 2026-12-31
sources: []
related: [techniques/stylized-3d-character]
---
## Painting recipe (pipelines/create_cartoon_fishing_cat.py)

- One `toon()` layer per shape: flat base; hard shadow = mask minus a copy shifted ~12% of the
  shape size TOWARD the light (shadow lands on the far side); small highlight ellipse on the lit
  side; ink ring outside the mask from a distance transform (anti-aliased), 5 px hero / 3-3.5 px
  background, dark plum ink rather than black.
- Draw back to front so each shape's ink overlaps its neighbours; tiny interior details (glints,
  blush, spots) without outlines.
- Readability: big eyes with two catchlights looking at the action, a diagonal (fishing rod) leading
  to the gag, action lines and splash crown with droplets.
- Grounding in water: re-paint the water over the hull below a wavy waterline + a light waterline
  stroke + a wobbly darker reflection.
