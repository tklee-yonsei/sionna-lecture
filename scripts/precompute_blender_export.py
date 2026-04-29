"""CLI to produce a Blender-import bundle from a Sionna RT trace.

Run from the repo root (inside the container) with::

    python scripts/precompute_blender_export.py \\
        --scene simple_street_canyon \\
        --tx -25 0.1 25 \\
        --rx 25 0.1 1.5 \\
        --max-depth 3 \\
        --out blender/exports/simple_canyon_demo

The output directory contains everything ``blender/scripts/import_sionna_scene.py``
needs. Inside Blender::

    blender -b -P blender/scripts/import_sionna_scene.py -- \\
        --bundle blender/exports/simple_canyon_demo/bundle.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.rt.blender_export import export_for_blender
from src.rt.geometry import extract_scene_geometry
from src.rt.scenes import AVAILABLE_SCENES, trace_paths


def _parse_pos(values: list[str], label: str) -> tuple[float, float, float]:
    if len(values) != 3:
        raise SystemExit(f"--{label} expects three numbers; got {values}")
    return tuple(float(v) for v in values)


def main() -> None:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument(
        "--scene", default="simple_street_canyon",
        choices=list(AVAILABLE_SCENES),
        help="Bundled Sionna scene name.",
    )
    parser.add_argument("--tx", nargs=3, default=["-25", "0.1", "25"])
    parser.add_argument("--rx", nargs=3, default=["25", "0.1", "1.5"])
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--frequency-ghz", type=float, default=3.5)
    parser.add_argument(
        "--out", type=Path, required=True,
        help="Output directory; created if missing.",
    )
    args = parser.parse_args()

    tx = _parse_pos(args.tx, "tx")
    rx = _parse_pos(args.rx, "rx")
    print(f"[precompute] scene={args.scene}  tx={tx}  rx={rx}  depth={args.max_depth}")

    paths_result = trace_paths(
        args.scene, [tx], [rx],
        max_depth=args.max_depth,
        frequency_hz=args.frequency_ghz * 1e9,
    )
    print(f"[precompute] {paths_result.num_links} link(s), {paths_result.num_paths} path(s)")

    scene_meshes = extract_scene_geometry(args.scene)
    bundle = export_for_blender(paths_result, scene_meshes, args.out)
    print(f"[precompute] bundle.json: {bundle.bundle_json}")
    print(f"[precompute] meshes:     {len(bundle.mesh_files)}")


if __name__ == "__main__":
    main()
