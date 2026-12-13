r"""Export authored hair guides from Blender as an add-on or background script.

Install this file as a legacy add-on, then open Hair Guides in the 3D
Viewport sidebar. See docs/BLENDER_GROOM.md for the full workflow.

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


bl_info = {
    "name": "Three AVBD Hair Guides",
    "version": (1, 0, 0),
    "blender": (4, 5, 0),
    "location": "3D Viewport > Sidebar > Hair Guides",
    "description": "Validate and export authored rest hair guides as JSON",
    "category": "Import-Export",
}

PHYSICAL_UNIT_SYSTEMS = ("METRIC", "IMPERIAL")


def metres_per_unit(settings, override):
    if override is None:
        if settings.system not in PHYSICAL_UNIT_SYSTEMS:
            raise ValueError(
                "Scene units are set to None. Enable Custom Scale in Hair Guides "
                "or pass --metres-per-unit in background mode."
            )
        scale = settings.scale_length
    else:
        scale = override
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Metres per Blender unit must be finite and positive")
    return scale


def pack_guide(points, scale, label):
    guide = []
    previous = None
    for index, (x, y, z) in enumerate(points, start=1):
        xyz = (x * scale, z * scale, -y * scale)
        if not all(map(math.isfinite, xyz)):
            raise ValueError(f"{label}, point {index} has a non-finite position in metres")
        if xyz == previous:
            raise ValueError(
                f"{label} has consecutive points {index - 1} and {index} "
                "at the same position. Remove the duplicate point."
            )
        guide.extend(xyz)
        previous = xyz
    if len(guide) < 6:
        raise ValueError(f"{label} needs at least two points")
    return guide


def collect_guides(context, scale_override=None):
    layer = context.view_layer
    selected = [obj for obj in layer.objects if obj.select_get(view_layer=layer)]
    if len(selected) != 1:
        raise ValueError("Select exactly one Hair Curves or legacy POLY Curve object")
    obj = selected[0]
    if obj.mode != "OBJECT":
        raise ValueError("Select the guide object in Object Mode")
    if obj.type not in ("CURVES", "CURVE"):
        raise ValueError(f"{obj.name!r} has unsupported object type {obj.type}. Select a guide object.")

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
                raise ValueError(f"{label} is cyclic. Open the guide from root to tip.")
            guides.append(pack_guide((point.position for point in curve.points), scale, label))
    else:
        for index, spline in enumerate(data.splines):
            label = f"{obj.name!r} spline {index + 1}"
            if spline.type != "POLY":
                raise ValueError(f"{label} is {spline.type}. Only legacy POLY splines are supported.")
            if spline.use_cyclic_u:
                raise ValueError(f"{label} is cyclic. Open the guide from root to tip.")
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


def guide_summary(guides):
    counts = [len(guide) // 3 for guide in guides]
    lengths = [
        sum(math.dist(guide[i - 3:i], guide[i:i + 3]) for i in range(3, len(guide), 3))
        for guide in guides
    ]
    return (
        f"{len(guides):,} guides, {sum(counts):,} control points",
        f"{min(counts):,}–{max(counts):,} points per guide",
        f"Guide lengths {min(lengths):.4g}–{max(lengths):.4g} m",
    )


def export_error_message(error):
    if isinstance(error, FileExistsError):
        return f"Output already exists. Choose a new filename. ({error.filename})"
    if isinstance(error, FileNotFoundError):
        return f"Output folder does not exist. Choose an existing folder. ({error.filename})"
    if isinstance(error, OSError):
        return f"Could not write the guide JSON. {error}"
    return str(error)


def main():
    parser = argparse.ArgumentParser(description="Export Blender rest hair guides as JSON")
    parser.add_argument("output", type=Path, help="new JSON file")
    parser.add_argument("--metres-per-unit", type=float, help="explicit metres per Blender unit")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = parser.parse_args(argv)

    import bpy

    try:
        count = export_guides(bpy.context, args.output, args.metres_per_unit)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Hair guide export failed. {export_error_message(error)}\n")
    print(f"Exported {count} guides to {args.output}")


try:
    import bpy
except ModuleNotFoundError as error:
    if error.name != "bpy":
        raise
    bpy = None


if bpy is not None and __name__ != "__main__":
    from bpy.props import BoolProperty, FloatProperty, PointerProperty, StringProperty
    from bpy_extras.io_utils import ExportHelper

    class AVBDHairGuideSettings(bpy.types.PropertyGroup):
        use_custom_scale: BoolProperty(
            name="Custom Scale", description="Set metres per Blender unit explicitly",
        )
        custom_scale: FloatProperty(
            name="Metres per Blender Unit", min=0, precision=6,
            description="Use 1 for metres or 0.01 for centimetres",
        )

        def scale_override(self):
            return self.custom_scale if self.use_custom_scale else None

    class AVBD_OT_validate_hair_guides(bpy.types.Operator):
        bl_idname = "object.avbd_validate_hair_guides"
        bl_label = "Validate Guides"
        bl_description = "Check the selected guides and show their size in metres"

        def execute(self, context):
            try:
                guides = collect_guides(context, context.scene.avbd_hair_guides.scale_override())
            except ValueError as error:
                self.report({"ERROR"}, str(error))
                return {"CANCELLED"}
            summary = guide_summary(guides)

            def draw_summary(menu, _context):
                for line in summary:
                    menu.layout.label(text=line)

            context.window_manager.popup_menu(draw_summary, title="Hair Guides Valid", icon="CHECKMARK")
            return {"FINISHED"}

    class AVBD_OT_export_hair_guides(bpy.types.Operator, ExportHelper):
        bl_idname = "export_scene.avbd_hair_guides"
        bl_label = "Export Guides"
        bl_description = "Write the selected rest guides to a new JSON file"
        filename_ext = ".json"
        filter_glob: StringProperty(default="*.json", options={"HIDDEN"})
        check_existing: BoolProperty(default=False, options={"HIDDEN"})

        def draw(self, context):
            draw_units(self.layout, context.scene)

        def execute(self, context):
            if not self.filepath.strip():
                self.report({"ERROR"}, "Choose a new JSON filename.")
                return {"CANCELLED"}
            filepath = bpy.path.ensure_ext(bpy.path.abspath(self.filepath), self.filename_ext)
            output = Path(filepath)
            try:
                count = export_guides(context, output, context.scene.avbd_hair_guides.scale_override())
            except (ValueError, OSError) as error:
                self.report({"ERROR"}, export_error_message(error))
                return {"CANCELLED"}
            self.report({"INFO"}, f"Exported {count:,} guides to {output.name}")
            return {"FINISHED"}

    def draw_units(layout, scene):
        settings = scene.avbd_hair_guides
        layout.prop(settings, "use_custom_scale")
        if settings.use_custom_scale:
            layout.prop(settings, "custom_scale")
        elif scene.unit_settings.system in PHYSICAL_UNIT_SYSTEMS:
            layout.label(text=f"Scene scale: {scene.unit_settings.scale_length:.6g} m per unit")
        else:
            layout.label(text="Set a Custom Scale", icon="ERROR")

    class AVBD_PT_hair_guides(bpy.types.Panel):
        bl_label = "Hair Guides"
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "Hair Guides"

        def draw(self, context):
            draw_units(self.layout, context.scene)
            self.layout.operator(AVBD_OT_validate_hair_guides.bl_idname)
            self.layout.operator(AVBD_OT_export_hair_guides.bl_idname)

    def draw_export_menu(menu, _context):
        menu.layout.operator(AVBD_OT_export_hair_guides.bl_idname, text="Three AVBD Hair Guides (.json)")

    CLASSES = (
        AVBDHairGuideSettings, AVBD_OT_validate_hair_guides,
        AVBD_OT_export_hair_guides, AVBD_PT_hair_guides,
    )

    def register():
        for cls in CLASSES:
            bpy.utils.register_class(cls)
        bpy.types.Scene.avbd_hair_guides = PointerProperty(type=AVBDHairGuideSettings)
        bpy.types.TOPBAR_MT_file_export.append(draw_export_menu)

    def unregister():
        bpy.types.TOPBAR_MT_file_export.remove(draw_export_menu)
        del bpy.types.Scene.avbd_hair_guides
        for cls in reversed(CLASSES):
            bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    main()
