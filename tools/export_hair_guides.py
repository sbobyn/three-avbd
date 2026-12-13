r"""Export authored hair guides from a saved Blender file.

In Object Mode, select exactly one Hair Curves object or legacy Curve object,
then save the .blend with that selection. Run with Blender 4.5's data API:

    blender --background groom.blend --python-exit-code 1 \
      --python tools/export_hair_guides.py -- guides.json

Metric and Imperial scenes use Scene Unit Scale as metres per Blender unit.
For a unitless scene, supply the known scale explicitly after the output path,
e.g. --metres-per-unit 0.01 for authored centimetres. The flag overrides Scene
Unit Scale when supplied.

The rest shape comes from the original object data, in the object's local
frame. The script reads stored control points and leaves object and parent
transforms, modifiers, animation and spline interpolation out of the export.
Bake any geometry or scale needed for the rest shape into the source data first.
For a head-mounted groom, author that local origin and axes in the head rest frame.
Each open strand must be authored root first. Legacy splines must be POLY.
The saved strand and point order are preserved without resampling.

The output is a plain JSON array of packed xyz arrays, one per guide, in
Y-up metres (Blender x, z, -y), for example [[0,0,0,0,-0.1,0]].
Use a new filename in an existing directory.
"""

import argparse
import json
import math
from pathlib import Path
import sys


def metres_per_unit(settings, override):
    if override is None:
        if settings.system not in ("METRIC", "IMPERIAL"):
            raise ValueError("Set --metres-per-unit for a scene without Metric or Imperial units")
        scale = settings.scale_length
    else:
        scale = override
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Metres per Blender unit must be finite and positive")
    return scale


def pack_guide(points, scale, label):
    guide = []
    previous = None
    for x, y, z in points:
        xyz = (x * scale, z * scale, -y * scale)
        if not all(map(math.isfinite, xyz)):
            raise ValueError(f"{label} has a non-finite position in metres")
        if xyz == previous:
            raise ValueError(f"{label} has consecutive points at the same position")
        guide.extend(xyz)
        previous = xyz
    if len(guide) < 6:
        raise ValueError(f"{label} needs at least two points")
    return guide


def collect_guides(context, scale_override=None):
    layer = context.view_layer
    selected = [obj for obj in layer.objects if obj.select_get(view_layer=layer)]
    if len(selected) != 1:
        raise ValueError("Select exactly one guide object to define the local rest frame")
    obj = selected[0]
    if obj.mode != "OBJECT":
        raise ValueError("Select the guide object in Object Mode")
    if obj.type not in ("CURVES", "CURVE"):
        raise ValueError(f"{obj.name!r} has unsupported object type {obj.type}")

    scale = metres_per_unit(context.scene.unit_settings, scale_override)
    data = obj.data
    guides = []
    if obj.type == "CURVES":
        cyclic = data.attributes.get("cyclic")
        if cyclic is not None and (
            cyclic.domain != "CURVE" or cyclic.data_type != "BOOLEAN"
            or len(cyclic.data) != len(data.curves)
        ):
            raise ValueError(f"{obj.name!r} has an invalid cyclic curve attribute")
        for index, curve in enumerate(data.curves):
            label = f"{obj.name!r} curve {index + 1}"
            if cyclic is not None and cyclic.data[index].value:
                raise ValueError(f"{label} is cyclic")
            guides.append(pack_guide((point.position for point in curve.points), scale, label))
    else:
        for index, spline in enumerate(data.splines):
            label = f"{obj.name!r} spline {index + 1}"
            if spline.type != "POLY":
                raise ValueError(f"{label} is {spline.type}; only legacy POLY splines are supported")
            if spline.use_cyclic_u:
                raise ValueError(f"{label} is cyclic")
            guides.append(pack_guide((point.co[:3] for point in spline.points), scale, label))
    if not guides:
        raise ValueError(f"{obj.name!r} contains no authored guides")
    return guides


def export_guides(context, output, scale_override=None):
    guides = collect_guides(context, scale_override)
    payload = json.dumps(guides, allow_nan=False, separators=(",", ":")) + "\n"
    with output.open("x", encoding="utf-8") as file:
        file.write(payload)
    return len(guides)


def main():
    parser = argparse.ArgumentParser(description="Export Blender rest hair guides as JSON")
    parser.add_argument("output", type=Path, help="new JSON file")
    parser.add_argument("--metres-per-unit", type=float, help="explicit metres per Blender unit")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = parser.parse_args(argv)

    import bpy

    count = export_guides(bpy.context, args.output, args.metres_per_unit)
    print(f"Exported {count} guides to {args.output}")


if __name__ == "__main__":
    main()
