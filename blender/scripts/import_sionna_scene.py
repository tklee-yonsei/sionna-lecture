"""Blender (bpy) script — import a Sionna RT export bundle into the active scene.

Run this from inside Blender's Scripting tab, or headless:

    blender -b -P blender/scripts/import_sionna_scene.py -- --bundle path/to/bundle.json

What it builds
--------------
- Each ``meshes/*.obj`` becomes its own Blender object with a basic material
  (gray buildings, lighter floor).
- Every ray path becomes a Blender curve (``bezier`` poly) so it shows up as
  a line in the viewport / render. Curves are colour-coded by bounce count:
    LOS   → red
    1-bnc → blue
    2-bnc → green
    3+    → orange
- Each Tx / Rx pair becomes a small empty cube / sphere named ``Tx_<i>`` /
  ``Rx_<j>``, easy to grab and parent / animate.

The script is intentionally Blender-version-agnostic (no GeometryNodes,
no shader-graph wiring) so it works in any 4.x release.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# These imports only resolve inside Blender. Don't try to run this script
# under a regular Python interpreter — it'll fail at import time.
import bpy  # noqa: F401
from mathutils import Vector  # noqa: F401


PALETTE = {
    "los":   (1.0, 0.42, 0.42, 1.0),
    "b1":    (0.0, 0.45, 0.70, 1.0),
    "b2":    (0.0, 0.62, 0.45, 1.0),
    "b3":    (0.84, 0.37, 0.0, 1.0),
}


def _parse_cli_args() -> argparse.Namespace:
    """Parse args passed after ``--`` to the Blender CLI."""
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bundle", type=Path, required=True,
        help="Path to bundle.json produced by src.rt.blender_export",
    )
    parser.add_argument(
        "--clear", action="store_true",
        help="Wipe the current scene before importing.",
    )
    return parser.parse_args(argv)


def _ensure_material(name: str, rgba: tuple[float, float, float, float]):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = 0.6
    return mat


def _import_obj(file_path: Path):
    """Use the version-appropriate OBJ importer and return the new object."""
    before = set(bpy.context.scene.objects)
    if hasattr(bpy.ops.wm, "obj_import"):
        bpy.ops.wm.obj_import(filepath=str(file_path))
    else:  # legacy
        bpy.ops.import_scene.obj(filepath=str(file_path))
    new = (set(bpy.context.scene.objects) - before)
    return next(iter(new), None)


def _curve_from_polyline(name: str, vertices: list[list[float]]):
    curve_data = bpy.data.curves.new(name=name, type="CURVE")
    curve_data.dimensions = "3D"
    polyline = curve_data.splines.new("POLY")
    polyline.points.add(len(vertices) - 1)
    for i, (x, y, z) in enumerate(vertices):
        polyline.points[i].co = (x, y, z, 1.0)
    curve_data.bevel_depth = 0.05  # visible thickness
    obj = bpy.data.objects.new(name=name, object_data=curve_data)
    bpy.context.collection.objects.link(obj)
    return obj


def _empty_marker(name: str, position: list[float], display: str = "PLAIN_AXES"):
    bpy.ops.object.empty_add(type=display, location=position)
    obj = bpy.context.active_object
    obj.name = name
    obj.empty_display_size = 1.0
    return obj


def _bounce_palette_key(num_vertices: int) -> str:
    bounces = max(0, num_vertices - 2)
    return {0: "los", 1: "b1", 2: "b2"}.get(bounces, "b3")


def import_bundle(bundle_path: Path, clear: bool = False) -> None:
    bundle_path = bundle_path.resolve()
    bundle = json.loads(bundle_path.read_text())
    bundle_dir = bundle_path.parent

    if clear:
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete()

    print(f"[sionna-import] scene: {bundle['scene_name']}")
    print(f"[sionna-import] meshes: {len(bundle['meshes'])}")
    print(f"[sionna-import] links:  {len(bundle['links'])}")

    # --- Static scene meshes ---------------------------------------------
    floor_mat = _ensure_material("sionna_floor", (0.78, 0.78, 0.78, 1.0))
    bldg_mat  = _ensure_material("sionna_bldg",  (0.55, 0.62, 0.72, 1.0))
    for mesh_entry in bundle["meshes"]:
        obj_path = bundle_dir / mesh_entry["file"]
        new_obj = _import_obj(obj_path)
        if new_obj is None:
            print(f"  [warn] failed to import {obj_path.name}")
            continue
        new_obj.name = mesh_entry["name"]
        material = floor_mat if mesh_entry["kind"] == "floor" else bldg_mat
        if new_obj.data.materials:
            new_obj.data.materials[0] = material
        else:
            new_obj.data.materials.append(material)

    # --- Path curves -----------------------------------------------------
    palette_mats = {k: _ensure_material(f"sionna_path_{k}", v) for k, v in PALETTE.items()}
    for link in bundle["links"]:
        rx, tx = link["rx_index"], link["tx_index"]
        for p, polyline in enumerate(link["polylines"]):
            obj = _curve_from_polyline(
                f"path_rx{rx}_tx{tx}_p{p}", polyline,
            )
            mat = palette_mats[_bounce_palette_key(len(polyline))]
            if obj.data.materials:
                obj.data.materials[0] = mat
            else:
                obj.data.materials.append(mat)

    # --- Tx / Rx markers -------------------------------------------------
    for i, pos in enumerate(bundle["tx_positions"]):
        _empty_marker(f"Tx_{i}", pos, display="ARROWS")
    for j, pos in enumerate(bundle["rx_positions"]):
        _empty_marker(f"Rx_{j}", pos, display="SPHERE")

    print("[sionna-import] done.")


if __name__ == "__main__":
    args = _parse_cli_args()
    import_bundle(args.bundle, clear=args.clear)
