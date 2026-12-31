---
title: Day-for-night conversion (night street, rain, neon)
category: techniques
tags: [night, day for night, rain, neon, headlights, wet asphalt, reflections, poster, noir]
aliases: [night conversion, rainy night]
confidence: medium
reviewed: 2026-12-31
sources: []
related: [techniques/cinematic-color-grading, lighting/water-reflections]
---
## Editing recipe (used in pipelines/edit_vintage_car_noir_poster.py)

1. Desaturate (-0.55), exposure -1.5 EV, color_balance toward blue in all ranges; chrome
   highlights survive and read as moonlight.
2. Bright sky: threshold blurred luminance > 0.74, keep components touching seed points, dilate +
   feather, paint a dark gradient sky with stars into it.
3. Buildings: hand polygon mask (stay above the car!) -> extra -1.2 EV; dark window rectangles
   (luminance < 0.42 inside the building mask) get a warm `color_dodge` fill + blurred screen glow.
4. Lights: hot core (screen) + bloom (exp falloff, r x 3.2) + faint beams (<= 0.22 opacity).
5. Wet road: curves darken masked to the ground; reflections = narrow vertical gaussian streaks
   below each light, starting at the ground line, slight fbm wobble (<= 10 px).
6. Rain: thousands of short anti-aliased lines at ~75 deg, two depths; modulate alpha by
   "backlit" (blurred light map) - rain is only visible where lit.
7. Typography last, above the grade, with outer glow / drop shadow for legibility.

## Failure modes

- A rectangular "building" mask that overlaps the subject paints orange windows onto it.
- Wide wobbly streaks read as paint blobs, not reflections.
