---
title: Caged animals in a scene (photo composite + painted cage)
category: techniques
tags: [cage, bars, composite, tiger, animal, perspective, rust, metal, jungle, grabcut, fur]
aliases: [animal in a cage, zoo cage, prison bars, bars in front of subject]
confidence: medium
reviewed: 2026-12-31
sources:
  - url: https://wordpress.org/photos/photo/3856b152f8/
    title: Rainforest trail, Costa Rica (WordPress Photo Directory)
    license: CC0 1.0
    supports: [jungle plate, overcast light, trail vanishing point]
  - url: https://wordpress.org/photos/photo/505622783d/
    title: Tiger walking at the edge of a pool (WordPress Photo Directory)
    license: CC0 1.0
    supports: [walking tiger, overcast light, eye-level camera]
  - url: https://wordpress.org/photos/photo/2516602bb2/
    title: Bengal tiger lying on the grass (WordPress Photo Directory)
    license: CC0 1.0
    supports: [lying tiger, sunlit, higher camera]
related: [subjects/animals/tiger, techniques/seamless-compositing, materials/fur, environments/forest]
---
## Editing recipe (used in pipelines/create_tigers_jungle_cage.py)

1. **Measure the plate first.** Find the vanishing point (on a trail or path), estimate the focal
   length (phone main camera: f ≈ long side × 26/36 px) and the camera height. Check it: at the
   bottom of the frame, a 3 m trail should match f·h/dy. Then `proj(X,Y,Z) = vp + f·(X, h−Y)/Z`
   gives every bar, every shadow line and the ground row for each animal.
2. **Size the cage to the animals.** For two tigers use about 3.0 × 2.2 × 2.1 m, with the front face
   at about 4.2 m. A 3.6 m cage at 4.6 m made the tigers too small and buried them behind the bars.
3. **Bars that do not hide the subject.**
   - Front bars: 0.25 m pitch, 2.2 cm radius.
   - Back and side panels: sparser (0.3 to 0.44 m). Overlapping panels at the same pitch make a
     moiré-like clutter.
   - Door bars: keep them on the same grid as the front bars.
   - Placement: move the animals until both faces sit between bars, with no head behind another body.
4. **Steel shading per pixel.**
   - Shape: cylinder normal across the bar, overcast key from above, ambient brighter on top, a narrow
     specular stripe and a faint green bounce at the rims.
   - Rust: fbm mixes dark iron (0.125) with brown (0.25, 0.155, 0.095) and a little orange. Give each
     bar its own rust bias. Saturated orange rust everywhere reads as paint.
5. **Depth order.** Order the layers back to front:
   back panel → walker → side panels and roof → front animal → front panel. Ground occlusion lines go
   under every rail, plus a weak floor occlusion under the roof.
6. **Fur cut-out from grass.**
   - Run GrabCut on a 1200 px proxy, using rectangle and polygon hints for rocks or ledges of a
     similar colour.
   - Refine the edge with a guided filter on a "not green" guide, then apply a green key and despill.
     For despill, clamp G to max(R, B), not to R: clamping to R turns white fur purple.
   - Grass blades in front of the belly punch holes in the matte. Inpaint only small holes (area under
     250 px). Big holes are real gaps between legs, and inpainting them smears grey.
7. **Match light.** A sunlit source in an overcast plate needs darker mids (curve 128→98), warm-neutral
   highlights (not cool, which turns the white belly blue) and a big soft contact shadow.

## Failure modes

- Haze spread across the floor washes out the ground: keep it near the horizon at 0.08 or less.
- Painted vines made of small ellipses look like confetti. Use few pointed leaves, in clumps, in
  dark, low-saturation greens.
- A uniform grass strip along the front rail looks fake. Use sparse clumps from a thresholded fbm.

## Limitations

- The camera angles of the two source photos differ (the lying tiger was shot from higher up). At
  4–5 m behind bars this passes, but up close it would not.
