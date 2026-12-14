# Export hair guides from Blender

Use the Three AVBD Hair Guides add-on to check the authored guides and write the
rest shape for the hair cooker. The single
[export_hair_guides.py](../tools/export_hair_guides.py) file targets Blender 4.5 LTS
and also runs as a background script.

## Prepare the groom

Select exactly one Hair Curves object or legacy Curve object with POLY splines
in Object Mode. Each guide must be open and have at least two control points.
Remove consecutive points at the same position. Put the first point on the
scalp and author the remaining points towards the tip.

The exporter reads the stored control points in object space. Match the
object's local axes and origin to the head's rest frame. Bake any scale,
modifiers or deformation that should be part of the rest shape into the
control points first. The export preserves guide and point order. The cooker
resamples the polylines later.

## Validate and export

1. In Blender's **Edit → Preferences → Add-ons**, choose **Install from Disk**
   from the top-right menu, select `export_hair_guides.py`, then enable
   **Three AVBD Hair Guides**. [Blender's legacy add-on instructions](https://docs.blender.org/manual/en/4.5/editors/preferences/addons.html#installing-legacy-add-ons)
2. In the 3D Viewport press **N** to open the sidebar and select **Hair Guides**.
   With Metric or Imperial scene units, the panel shows the scene's Unit Scale
   in metres per Blender unit. If your scene uses **None**, enable **Custom
   Scale** and enter the known conversion. For example, enter `0.01` when
   one Blender unit was authored as one centimetre. A custom value also
   overrides the scale of Metric and Imperial scenes.
3. Click **Validate Guides**. Compare the reported control-point counts and
   shortest and longest guide lengths in metres with your intended groom.
   Address any reported issue and validate again. Confirm the direction and
   scalp placement in the viewport.
4. Click **Export Guides**, or use **File → Export → Three AVBD Hair Guides
   (.json)**. Choose a new filename in an existing folder. Export checks the
   current guides again and refuses an existing destination.

## Background export and cooking

Save the `.blend` in Object Mode with the guide object selected. Run the same
script in Blender 4.5 with a new output path.

```sh
blender --background groom.blend --python-exit-code 1 \
  --python tools/export_hair_guides.py -- guides.json
three-avbd-cook guides.json --hair 16 --out groom.hair.json
```

For a unitless file, append `--metres-per-unit 0.01` after `guides.json` if
the coordinates were authored in centimetres. Pass the scale explicitly to
the background command when using a custom conversion.

The export contains a JSON array of flat XYZ arrays, one per guide. It maps
Blender `(X, Y, Z)` to `(X, Z, -Y)` in metres. The example below describes a
straight guide pointing down, with a tip 10 cm from its root.

```json
[[0, 0, 0, 0, -0.1, 0]]
```

For cooker limits, sample counts and binding the cooked guides to the
character, see [Hair authoring](HAIR_AUTHORING.md).

## Exporter development

Run `python3 -B tools/test_export_hair_guides.py -v` from the repository root.
These tests use Blender API doubles. Check add-on registration and export in
Blender separately.
