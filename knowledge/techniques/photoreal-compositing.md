---
title: Photoreal compositing (one sun, one lens, one look)
category: techniques
tags: [photoreal, realistic, composite, lighting, dapple, depth of field, look match, light wrap, harvest, elements, grain, jungle]
aliases: [make it look real, realistic photo, photo-real, blend pieces, real photo look]
confidence: medium
reviewed: 2026-12-31
sources:
  - url: https://wordpress.org/photos/photo/5966b14c6d/
    title: Jungle trail lined with ferns (WordPress Photo Directory)
    license: CC0 1.0
    supports: [plate, camera model, depth of field example]
  - url: https://wordpress.org/photos/photo/956af40a9e/
    title: Climbing vine on a wall (WordPress Photo Directory)
    license: CC0 1.0
    supports: [harvested leaf sprites]
  - url: https://wordpress.org/photos/photo/39369ebac8/
    title: Monstera leaves (WordPress Photo Directory)
    license: CC0 1.0
    supports: [out-of-focus foreground framing]
  - url: https://wordpress.org/photos/photo/53469945f6/
    title: Rusty steel door (WordPress Photo Directory)
    license: CC0 1.0
    supports: [rust albedo for painted bars]
related: [techniques/caged-animal-composite, techniques/seamless-compositing, subjects/animals/tiger]
---
## Visual observations

Real wildlife-in-jungle photos have a measurable look (`knowledge/looks/jungle-wildlife-photo.json`,
measured on image-search thumbnails, study only):
- **Low-key:** median L about 15, black point L3, white point L93.
- **Colour:** near-neutral shadows, green-yellow highlights.
- **Warmth +15:** a warm sunlit animal against cool green shade.
- **Moderate chroma:** about 15.
- **Light:** sun comes through the canopy as flecks, so pieces are lit in patches, not evenly.
- **Lens:** a long lens with shallow depth of field. Out-of-focus leaves often frame the bottom or
  corners.
- **Density:** a dense mix of plants, vines and leaf litter.

A composite built from an overcast plate looks fake beside them, even with good cut-outs. Version 1 of the
caged tigers measured median 24, chroma 7.5 and warmth about 0: grey and flat.

## Editing recipe

1. Measure the look of real images of the whole concept (`compose.look.analyze_look`) and store it.
2. Build the camera model of the plate (vanishing point, focal length, camera height) and a depth map:
   the ground plane plus stand-in walls of plants.
3. Plate:
   - Depth-of-field blur focused on the subject (`compose.depth.depth_blur`; 70 px per 1/m worked at
     3 k).
   - Then `match_look` at about 0.6 strength, tone 0.55.
4. Sun:
   - Shade multiply (green skylight × 0.7 at 0.45 where there is no sun).
   - Sun flecks: plate × warm sun × 2.1, masked by dapples. On the ground they are in world space; on
     foliage, in screen space × leafiness.
   - Large-scale canopy clusters so sun pools in places.
5. Shadows block sun: bar shadows (geometry pushed along the sun ray to the ground), subject cast shadows,
   a roof shadow. Multiply them into the sun mask, so shadows show only where sun would be.
6. Subjects:
   - Fur-aware cut-out.
   - Lens blur by their circle of confusion.
   - Curves.
   - A clipped warm key: `relight` × screen dapple, about 0.6-0.75.
   - Clipped green shade at 0.25-0.3. More makes fur grey.
   - Light wrap: screen at 0.4.
   - Contact shadow.
7. Props: real-photo albedo (rust from a door photo, mirror-tiled and clipped to tame paint flecks), lit as
   cylinders with the same sun.
8. Elements: harvest leaf sprites from a vine photo (`elements.harvest_sprites`), scatter them along vine
   paths, match them to the look at reduced chroma, light them with shade + sun flecks, and blur them by
   depth.
9. Framing: light shafts through bright canopy gaps (screen about 0.28); out-of-focus foreground leaves
   in the bottom corners (blur radius about 16 at 3 k).
10. Finish: look match on the composite (0.35 strength, 0.7 opacity), high-pass clarity overlay 0.35,
    vignette, grain, a final crop.

## Failure modes

- A world-space texture sampled beyond its extent smears into streaks toward the vanishing point. Fade it
  with distance.
- Sun flecks added with **screen** look milky. Use a gain (plate × sun colour) on a normal layer.
- Harvested leaves straight from a sunny photo are too saturated and bright. Match them to the look with
  chroma about 0.6, then relight them.
- Bars thicker than about 3.5 cm read as planks. Thin round bars with real cylinder contrast read as steel.
- Foreground leaves blurred too much turn into a green smear. Keep their shape readable.
- Too much canopy shade on a subject turns fur grey; references show sunlit animals.

## Limitations

Subjects shot with a different camera height cannot be fully fixed by relighting. Choose sources whose
angle matches the plate.
