"""Export Sionna RT results into a directory Blender can ingest.

The exported bundle is text-only and Blender-friendly:

    output_dir/
    ├── bundle.json       # scene metadata, paths, Tx/Rx, mesh file list
    └── meshes/
        ├── floor.obj
        └── building_2.obj
        └── …

The complementary :mod:`blender/scripts/import_sionna_scene.py` reads this
bundle from inside Blender and rebuilds the scene with curves for paths
and empties for Tx / Rx. Static meshes import via Blender's native ``.obj``
loader so we don't have to vendor glTF.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from src.rt.geometry import SceneMesh
from src.rt.scenes import PathTraceResult


@dataclass(frozen=True)
class ExportBundle:
    """Outcome of one :func:`export_for_blender` call."""

    output_dir: Path
    bundle_json: Path
    mesh_files: list[Path]


def _write_obj(out_path: Path, mesh: SceneMesh) -> None:
    """Write ``mesh`` to ``out_path`` in the simplest possible OBJ format.

    Vertex indices in OBJ are 1-based.
    """
    lines: list[str] = [f"# {mesh.name}"]
    for v in mesh.vertices:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    for f in mesh.faces:
        lines.append(f"f {int(f[0]) + 1} {int(f[1]) + 1} {int(f[2]) + 1}")
    out_path.write_text("\n".join(lines) + "\n")


def _polylines_for_export(result: PathTraceResult) -> list[dict]:
    """One entry per (rx_idx, tx_idx) pair, with each path's vertices."""
    out: list[dict] = []
    for link in result.links:
        link_polylines: list[list[list[float]]] = []
        for p in range(link.num_paths):
            valid_n = int(link.polyline_valid_lengths[p])
            verts = link.polylines[p, :valid_n].tolist()
            link_polylines.append(verts)
        out.append({
            "tx_index": int(link.tx_index),
            "rx_index": int(link.rx_index),
            "tx_position": list(link.tx_position),
            "rx_position": list(link.rx_position),
            "polylines": link_polylines,
            "powers_db": (
                10.0 * np.log10(np.maximum(link.cir_powers, 1e-30))
            ).tolist(),
            "delays_ns": link.cir_delays_ns.tolist(),
        })
    return out


def export_for_blender(
    paths_result: PathTraceResult,
    scene_meshes: Sequence[SceneMesh],
    output_dir: Path | str,
) -> ExportBundle:
    """Write a Sionna RT trace + scene geometry to ``output_dir`` for Blender.

    Args:
        paths_result: from :func:`src.rt.scenes.trace_paths`.
        scene_meshes: from :func:`src.rt.geometry.extract_scene_geometry`.
        output_dir: writable directory; created if missing.

    Returns:
        :class:`ExportBundle` with absolute paths to every file written.
    """
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    meshes_dir = out_dir / "meshes"
    meshes_dir.mkdir(exist_ok=True)

    mesh_files: list[Path] = []
    mesh_entries: list[dict] = []
    for m in scene_meshes:
        # Sanitise the name for filesystem safety
        safe = m.name.replace("/", "_").replace("\\", "_")
        obj_path = meshes_dir / f"{safe}.obj"
        _write_obj(obj_path, m)
        mesh_files.append(obj_path)
        mesh_entries.append({
            "name": m.name,
            "file": f"meshes/{safe}.obj",
            "kind": m.kind,
            "is_movable": m.is_movable,
        })

    bundle = {
        "scene_name": paths_result.scene_name,
        "frequency_hz": paths_result.frequency_hz,
        "max_depth": paths_result.max_depth,
        "tx_positions": [list(p) for p in paths_result.tx_positions],
        "rx_positions": [list(p) for p in paths_result.rx_positions],
        "meshes": mesh_entries,
        "links": _polylines_for_export(paths_result),
    }
    bundle_json = out_dir / "bundle.json"
    bundle_json.write_text(json.dumps(bundle, indent=2))

    return ExportBundle(
        output_dir=out_dir,
        bundle_json=bundle_json,
        mesh_files=mesh_files,
    )
