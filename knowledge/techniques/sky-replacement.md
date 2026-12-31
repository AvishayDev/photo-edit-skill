---
title: Sky replacement with a ridge-line mask
category: techniques
tags: [sky, sky replacement, select sky, mask, sunset, alpenglow, defringe, halo, landscape]
aliases: [replace sky, select sky, day to sunset]
confidence: medium
reviewed: 2026-12-31
sources:
  - url: https://en.wikipedia.org/wiki/Alpenglow
    title: Alpenglow (Wikipedia)
    license: CC BY-SA 4.0
    supports: [warm light only on high snow after sunset, valley in shadow]
related: [lighting/natural-light, techniques/layer-masking, techniques/cinematic-color-grading]
---
## Editing recipe (used in pipelines/edit_alpine_lake_sunset.py)

1. Sky mask: sky is smooth, land is textured. Blur luminance (sigma 1.5), take |Laplacian| blurred
   (sigma 2); "textured" = lap > 0.012. Per column, the ridge is the first row where 10 consecutive
   pixels are textured; median-filter the ridge (5 px). Do NOT add a luminance test - dark sky corners
   (vignettes) get misclassified as land.
2. Extend the mask ~5 px below the ridge with a 2 px soft edge, then **defringe**: copy the photo from
   10 px lower over a 1..11 px band under the ridge. Removes the bright sharpening halo that otherwise
   glows against a darker new sky.
3. Paint the sky + clouds (blur clouds 1.5-2 px, coverage ~0.3, softness 0.25-0.3 - lower softness
   looks smeared/streaky). Mask with the sky matte.
4. Land into evening: exposure -1 EV + cool color_balance masked to land.
5. Alpenglow: `color` blend layer (~0.55) + `soft_light` layer masked by brightness x height falloff.
6. Earth shadow: vertical-gradient-masked exposure -0.6 and blue balance on the lower valley.
7. Water: mirror the new composite about the shoreline, ripple with fbm remap, x0.72 brightness.
8. Keep the sun glow on land at ~25% or forests turn yellow-green.

## Failure modes

- Smeared "brushed" clouds (softness too low, stretch too high).
- Mountain still daylight-bright under a dusk sky -> drop land exposure more than feels natural.
