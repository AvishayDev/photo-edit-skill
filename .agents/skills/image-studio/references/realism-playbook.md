# Realism playbook: composites that pass as real photos

Viewers spot fakes by physics and by "photo-ness", seldom by the subject itself. Common giveaways:
- each piece is lit by a different sun;
- every piece is equally sharp;
- edges are hard and halo-free, or green-fringed;
- a subject floats with no contact shadow;
- tones are grey and flat next to the punchy contrast of real photos;
- one piece has grain and another has none.

Everything below targets one of these. Code: `image_studio.compose` (see its module docstrings);
the worked example is `pipelines/create_tigers_jungle_cage.py`.

## 1. Measure the goal before building

1. Search images of the **whole concept** ("tigers in jungle", "fox in snow at dusk"). Use 6-12 real
   photos; a screenshot of an image-search grid is fine for measuring. It is study only, so never reuse
   those pixels.
2. Measure the look: `look.load_reference_tiles(screenshot, boxes)` → `look.analyze_look(tiles)`, then
   `look.describe()`. Save it with `Look.save("knowledge/looks/<name>.json", title=..., sources=[...])`.
3. Write down what the numbers can't capture:
   - where the light comes from and its quality (hard sun, dappled, overcast, backlit rim);
   - what sits in the foreground (out-of-focus leaves, grass);
   - depth of field;
   - detail density (vines, litter, texture everywhere);
   - how dark the shadows go.

Example ("tigers in jungle" thumbnails):
- low-key: median L15, black point L3, white point L93;
- shadows near neutral, highlights green-yellow (a −5.7, b +18.7);
- warmth +15, so a warm sunlit animal against cool-green shade;
- chroma about 15.

Our first composite measured median L24, chroma 7.5 and warmth near 0. It was grey, flat, overcast and
fake.

## 2. Choose sources (licensed)

- Plate: a photo whose camera height and lens suit the story. Read its vanishing point, horizon and focal
  length (`F ≈ 0.72 × long side px` for a phone's 26 mm), and estimate camera height from a known width.
- Subjects: photos whose **light direction and camera angle** are close to the plate's. Light can be
  shifted somewhat with relighting; the camera angle cannot.
- Elements: any photo that contains the thing (see section 6).
- Licences: CC0 or public domain is easiest. The WordPress Photo Directory (`wordpress.org/photos/?s=`) is
  reliable; Wikimedia and Openverse rate-limit. Record every source in the credit block.

## 3. One sun

Pick a sun direction from the references and apply it to **everything**:

| Piece | How |
|---|---|
| Ground | `light.dapple_mask` sampled in **world space** (inverse-project pixels to ground X, Z): flecks foreshorten correctly. Fade it before the texture undersamples. |
| Foliage | Screen-space `dapple_mask` × "leafiness" (local brightness above the blurred surround), so leaf tops catch sun and gaps stay dark. |
| Shade | One multiply layer of green-grey skylight (about `(0.58, 0.72, 0.62) × 0.7`) where there is no sun. Then a normal layer of the graded plate × warm sun colour × about 2 where there is sun. |
| Subjects | `light.relight(alpha, sun_dir)` × screen dapple, as the mask of a clipped warm key layer; the inverse as a clipped green shade. |
| Props / bars | Shade as cylinders with the same direction, with sun only where the dapple says so. |
| Cast shadows | Push geometry along the sun ray to the ground (`bar_shadow_lines`). Each subject's shadow removes the flecks behind it (`light.contact_shadow(..., offset=)`). Shadows show only where sun would have been. |
| Atmosphere | `light.light_shafts` from the sun position through bright canopy gaps, screened at 0.2-0.3. |

## 4. One lens

- Build a depth map: the ground plane from the camera model, plus simple stand-ins (walls of plants at
  ±X).
- Choose the focus at the subject and blur the plate with `depth.depth_blur(plate, dmap, focus,
  aperture_px=)`.
- Blur each pasted piece by `depth.coc_px(its distance, focus)`, with `depth.lens_blur` (premultiplied, so
  no dark fringes).
- Frame with near foreground elements thrown far out of focus (radius 20-30 px at 3 k): monstera leaves,
  grass, branches. It is the strongest "real photo" cue in wildlife shots.
- Match grain last: `detail.match_grain(piece, plate)`, then one global grain layer.

## 5. Edges and contact

- `cutout.cut_subject` uses:
  - GrabCut with hint polygons, for rocks or ledges that share the subject's colour;
  - a guided-filter edge, which keeps fur soft;
  - a green key and despill (clamped to the max of the other channels, never to one channel);
  - an inpaint of blade-sized holes.
- `light.light_wrap(alpha, plate)` as a screen layer at 0.4-0.5 opacity: background light bleeds onto the
  edge.
- `light.contact_shadow`: a dark core where body meets ground plus a squashed, blurred skirt (multiply).
  Add occlusion under rails, posts and bodies.
- Cover cut feet with a little litter or grass, but sparsely: a lawn of painted blades looks fake.

## 6. Harvesting elements (the "custom brush")

Never draw a leaf, hat or prop as a flat shape when a photo of it exists.

- **Many small things** (leaves, petals, pebbles, litter):
  1. `elements.leaf_mask` or any mask, then `elements.harvest_sprites(rgb, mask, min_area, max_area,
     min_solidity)`.
  2. Filter the sprites (by colour or size), then `elements.scatter_along(canvas, sprites, path, spacing,
     scale, hang, tint_jitter)` along vines, garlands and edges, or `elements.stamp` one by one.
  3. Relight them: match them to the look (low chroma), multiply by the shade colour, add sun where the
     dapple falls, and blur them by their depth.
- **One specific thing** (a hat from a beach crowd photo, a padlock, a sign):
  1. `cutout.cut_subject` with a tight rect and hint polygons; use `cut_by_key` if it sits on sky or a plain
     backdrop.
  2. Scale it to the subject (real sizes: a party hat is about 20 cm, a sun hat brim about 40 cm), rotate it
     to the head angle and add its contact shadow on the head.
  3. Relight it with the scene sun.
- **Materials** (rust, bark, fabric): crop a clean patch from a photo, mirror-tile it, tame outliers
  (`clip`, mix toward a base colour) and use it as the albedo for painted geometry.

## 7. Style studies (for example a "Pixar-like" character)

1. Search several stills from different films and studios; never just one.
2. Tabulate the shared traits:
   - head-to-body ratio and eye size;
   - how simple the shapes are;
   - skin (soft subsurface glow) and hair (clumped, smooth);
   - lighting (warm key, cool rim, bounce);
   - the background (soft focus, saturated but simple).
3. Design an **original** character with those traits. Never reproduce an existing character.
4. Build it: a painted 3D-like figure (`paint` engine with soft shading), photographic props where they
   help, a set with depth of field, then the full light pass and the measured look.

## 8. Finish like a camera

1. `look.match_look(composite, target, strength≈0.35)` on a full layer at about 0.7 opacity.
2. Clarity: `detail.high_pass(r≈18)` on an overlay layer at 0.3-0.4.
3. Vignette, multiply at about 0.4.
4. Grain, overlay at about 0.35.
5. Crop to recompose: subjects larger and fewer dead edges. Crop last; it is reversible.

## 9. Fake-or-real inspection

Put the preview next to 3 reference photos at the same size and check:
- **Light:** are all highlights on the same side, and are the shadows the same colour?
- **Sharpness:** is anything sharper than the subject in focus?
- **Edges:** halos, a green fringe, or too-hard cut lines?
- **Grounding:** contact shadows, occlusion, cast shadows?
- **Tone:** compare the black and white points and the median with the reference look.
- **Colour:** are the shadow and highlight hues right, and is chroma too high or too low?
- **Density:** does the frame have as much detail as the references (vines, litter, foreground)?

Fix the worst one and render again.
