"""Run from the repository root with python3 -B tools/test_export_hair_guides.py."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Mock
import unittest
from unittest.mock import patch

from export_hair_guides import collect_guides, export_guides, main


def hair_curve(*points):
    return Mock(points=[Mock(position=point) for point in points])


def hair_object(*curves, cyclic=None):
    attributes = {}
    if cyclic is not None:
        attributes["cyclic"] = Mock(
            domain="CURVE", data_type="BOOLEAN", data=[Mock(value=value) for value in cyclic],
        )
    return Mock(
        name="Groom", type="CURVES", mode="OBJECT", selected=True,
        data=Mock(curves=curves, attributes=attributes),
    )


def legacy_object(*points, spline_type="POLY", cyclic=False):
    spline = Mock(type=spline_type, use_cyclic_u=cyclic, points=[Mock(co=p) for p in points])
    return Mock(
        name="Legacy", type="CURVE", mode="OBJECT", selected=True, data=Mock(splines=[spline]),
    )


def context(*objects, system="METRIC", scale=1.0):
    layer = Mock(objects=objects)
    for obj in objects:
        obj.select_get = lambda *, view_layer, obj=obj: view_layer is layer and obj.selected
    return Mock(view_layer=layer, scene=Mock(unit_settings=Mock(system=system, scale_length=scale)))


class HairGuideExportTest(unittest.TestCase):
    def test_hair_uses_object_local_root_first_points_and_scene_scale(self):
        obj = hair_object(
            hair_curve((10, 20, 30), (10, 22, 36), (13, 25, 39)),
            hair_curve((1, 2, 3), (4, 5, 6)),
            cyclic=[False, False],
        )
        obj.matrix_world = ((2, 0, 0, 5), (0, 2, 0, 6), (0, 0, 2, 7), (0, 0, 0, 1))
        other = Mock(type="MESH", selected=False)
        self.assertEqual(collect_guides(context(other, obj, scale=0.5)), [
            [5, 15, -10, 5, 18, -11, 6.5, 19.5, -12.5],
            [0.5, 1.5, -1, 2, 3, -2.5],
        ])

    def test_legacy_poly_reads_xyz_without_using_weight(self):
        obj = legacy_object((2, 3, -1, 2), (4, 5, 6))
        self.assertEqual(
            collect_guides(context(obj, system="IMPERIAL", scale=0.5)),
            [[1, -0.5, -1.5, 2, 3, -2.5]],
        )

    def test_unitless_scene_requires_an_explicit_positive_scale(self):
        obj = hair_object(hair_curve((0, 0, 0), (0, 0, -10)))
        scene = context(obj, system="NONE")
        with self.assertRaisesRegex(ValueError, "--metres-per-unit"):
            collect_guides(scene)
        self.assertEqual(collect_guides(scene, 0.01), [[0, 0, 0, 0, -0.1, 0]])
        for scale in (0, -1, float("nan"), float("inf")):
            with self.subTest(scale=scale), self.assertRaisesRegex(ValueError, "finite and positive"):
                collect_guides(scene, scale)

    def test_requires_one_supported_object_in_object_mode(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            collect_guides(context())
        with self.assertRaisesRegex(ValueError, "exactly one"):
            collect_guides(context(hair_object(), hair_object()))
        mesh = Mock(name="Scalp", type="MESH", mode="OBJECT", selected=True)
        with self.assertRaisesRegex(ValueError, "unsupported object type MESH"):
            collect_guides(context(mesh))
        obj = hair_object()
        obj.mode = "EDIT"
        with self.assertRaisesRegex(ValueError, "Object Mode"):
            collect_guides(context(obj))

    def test_rejects_non_poly_legacy_splines(self):
        for spline_type in ("BEZIER", "NURBS"):
            with self.subTest(spline_type=spline_type), self.assertRaisesRegex(ValueError, "only legacy POLY"):
                collect_guides(context(legacy_object(spline_type=spline_type)))

    def test_rejects_cyclic_guides_in_both_formats(self):
        for obj in (legacy_object(cyclic=True), hair_object(hair_curve(), cyclic=[True])):
            with self.subTest(type=obj.type), self.assertRaisesRegex(ValueError, "is cyclic"):
                collect_guides(context(obj))

    def test_rejects_empty_degenerate_and_non_finite_guides(self):
        for obj, message in (
            (hair_object(), "no authored guides"),
            (hair_object(hair_curve((0, 0, 0))), "at least two points"),
            (hair_object(hair_curve((0, 0, 0), (0, 0, 0))), "consecutive points"),
            (hair_object(hair_curve((0, 0, 0), (0, float("nan"), 0))), "non-finite position"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                collect_guides(context(obj))

    def test_writes_plain_json_and_preserves_existing_output(self):
        obj = hair_object(hair_curve((0, 0, 0), (0, 0, -0.1)))
        with TemporaryDirectory() as directory:
            output = Path(directory) / "guides.json"
            self.assertEqual(export_guides(context(obj), output), 1)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), [[0, 0, 0, 0, -0.1, 0]])
            original_bytes = output.read_bytes()
            with self.assertRaises(FileExistsError):
                export_guides(context(obj), output, 2)
            self.assertEqual(output.read_bytes(), original_bytes)

    def test_invalid_guide_after_valid_guide_creates_no_file(self):
        obj = hair_object(hair_curve((0, 0, 0), (0, 0, -0.1)), hair_curve())
        with TemporaryDirectory() as directory:
            output = Path(directory) / "guides.json"
            with self.assertRaisesRegex(ValueError, "curve 2"):
                export_guides(context(obj), output)
            self.assertFalse(output.exists())

    def test_command_uses_arguments_after_blender_separator(self):
        obj = hair_object(hair_curve((0, 0, 0), (0, 0, -10)))
        bpy = Mock(context=context(obj, system="NONE"))
        with TemporaryDirectory() as directory:
            output = Path(directory) / "guides.json"
            argv = ["blender", "--background", "groom.blend", "--", str(output), "--metres-per-unit", "0.01"]
            with patch.object(sys, "argv", argv), patch.dict(sys.modules, {"bpy": bpy}), redirect_stdout(StringIO()):
                main()
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), [[0, 0, 0, 0, -0.1, 0]])


if __name__ == "__main__":
    unittest.main()
