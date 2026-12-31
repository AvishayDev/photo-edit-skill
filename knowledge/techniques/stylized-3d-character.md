---
title: Stylized 3D-animation character from shape masks
category: techniques
tags: [character, cartoon, 3d animation, pixar style, robot, cute, appeal, shading, rim light, bokeh]
aliases: [animated movie character, cgi look, cute character]
confidence: medium
reviewed: 2026-12-31
sources: []
related: [lighting/natural-light]
---
## Painting recipe (used in pipelines/create_firefly_robot.py)

- Appeal: head ~45% of the figure, eyes ~1/3 of the face width, slight head tilt, all volumes
  rounded, no sharp corners; happy eyes = oval minus a lower "lid" ellipse; catchlights (one big,
  one small) make them alive; cheek blush as screen pink.
- Each part is a mask -> `shading.height_from_mask` + `shading.shade` (ambient 0.55, wrap 0.5,
  specular 0.3-0.6) with a top->bottom colour gradient; add a cool rim from the back light computed
  from the normals (edge^1.6 x facing-the-rim-light).
- A practical light (jar, lantern) as the key: light from below (negative elevation) on the head,
  plus a soft_light warm spill and a screen glow around it.
- Depth: blur the background 4-7 px, bokeh discs behind, a few sharp glowing points in front, keep
  bokeh OFF the face.
- Ground the character: multiply contact-shadow ellipse + warm bounce on the surface.

## Failure modes

- Foreground grass wall hiding the subject's base: keep defocused foreground to the corners.
- Warm spill + violet ambient turns teal paint green: pick a bluer base teal.
