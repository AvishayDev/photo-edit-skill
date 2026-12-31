---
title: Desert sand dunes (geometry, light, rendering)
category: environments
tags: [desert, dunes, sand, sahara, golden hour, realistic, landscape, terrain, camel]
aliases: [sand dunes, erg]
confidence: medium
reviewed: 2026-12-31
sources:
  - url: https://www.encyclopedia.com/science/encyclopedias-almanacs-transcripts-and-maps/dune-0
    title: Dune (Encyclopedia.com)
    license: proprietary (facts only)
    supports: [windward slope 10-12 deg, brink, slip face]
  - url: https://www.flickr.com/photos/greatsanddunesnpp/39428290505
    title: Great Sand Dunes NPS - slip face angle
    license: public domain (US NPS)
    supports: [slip face ~34 deg, ripples on windward side]
  - url: https://openaccess.city.ac.uk/id/eprint/12538/9/Pelletier_et_al-2015-Journal_of_Geophysical_Research-_Earth_Surface_(published)-2-25.pdf
    title: Pelletier et al. 2015, JGR Earth Surface
    license: CC BY
    supports: [critical angle 34 deg, repose 32 deg]
related: [lighting/natural-light]
---
## Visual observations

- Asymmetric profile: long windward slope (10-12 deg), sharp brink, steep slip face (32-34 deg).
- Low sun: slip faces facing away from the sun fall into blue-violet sky-lit shadow; the brink is a
  hard light/shadow line; crests wander and split, never straight parallel lines.
- Ripples (~0.1-0.3 m) only on windward slopes; invisible beyond ~20-30 m.
- Strong warm aerial haze toward the horizon; distant dunes nearly the haze colour.

## Painting recipe (pipelines/create_sahara_dunes.py) - reached near-photographic quality

1. Height field (1.6 m cells): sawtooth profile `s<0.8: (s/0.8)^1.25 else (1-(s-0.8)/0.2)^1.6`
   along a wind axis, coordinate-warped by 3 noise scales (sinuous crests), two dune scales
   (230 m / 30 m and 75 m / 6 m), amplitude modulation clip(0.95+1.2*(n-0.5), 0.35, 1.6).
2. Light in world space: sun diffuse x ray-marched shadows (34 geometric steps to 420 m, soft
   penumbra), sky ambient by normal.y x occlusion, warm bounce; build 4 blur mips.
3. Voxel-space camera: march geometric distances, project heights, running min = occlusion,
   per-column searchsorted gives the nearest visible distance per pixel; sample the lit map by mip.
   **Render 2x and downsample**, or crest silhouettes stair-step.
4. Camera ON a dune top (local max + 8 m) - from a trough you only see one slope. Scout several
   camera positions at half size and pick the composition.
5. Fog 1-exp(-d/2300) to a warm haze colour; any horizon dust band must be weighted by distance or it
   streaks across near dunes rising above the horizon.
6. Figures for scale: put them on an occlusion edge (crest) at ~100-200 m; thin jointed legs.
