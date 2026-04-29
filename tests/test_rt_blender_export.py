"""Tests for ``src.rt.blender_export``."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.rt.blender_export import export_for_blender


CANYON = "simple_street_canyon"
TX = (-25.0, 0.1, 25.0)
RX = (25.0, 0.1, 1.5)


@pytest.mark.gpu
def test_export_writes_bundle_json_and_one_obj_per_mesh(has_cuda, tmp_path):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    from src.rt.geometry import extract_scene_geometry
    from src.rt.scenes import trace_paths

    paths = trace_paths(CANYON, [TX], [RX], max_depth=2)
    meshes = extract_scene_geometry(CANYON)

    bundle = export_for_blender(paths, meshes, tmp_path)

    assert bundle.bundle_json.exists()
    assert bundle.bundle_json.parent == tmp_path.resolve()
    assert len(bundle.mesh_files) == len(meshes)
    for f in bundle.mesh_files:
        assert f.exists()
        assert f.suffix == ".obj"
        # OBJ should have at least one 'v' line and one 'f' line.
        text = f.read_text()
        assert any(line.startswith("v ") for line in text.splitlines())
        assert any(line.startswith("f ") for line in text.splitlines())


@pytest.mark.gpu
def test_bundle_json_records_link_polylines_with_tx_and_rx_endpoints(has_cuda, tmp_path):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    from src.rt.geometry import extract_scene_geometry
    from src.rt.scenes import trace_paths

    paths = trace_paths(CANYON, [TX], [RX], max_depth=3)
    meshes = extract_scene_geometry(CANYON)
    export_for_blender(paths, meshes, tmp_path)

    data = json.loads((tmp_path / "bundle.json").read_text())
    assert data["scene_name"] == CANYON
    assert data["tx_positions"] == [list(TX)]
    assert data["rx_positions"] == [list(RX)]
    assert len(data["links"]) == paths.num_links

    link = data["links"][0]
    assert link["tx_index"] == 0 and link["rx_index"] == 0
    # LOS polyline starts at Tx and ends at Rx
    los = next(p for p in link["polylines"] if len(p) == 2)
    assert los[0] == pytest.approx(list(TX), abs=1e-3)
    assert los[1] == pytest.approx(list(RX), abs=1e-3)


@pytest.mark.gpu
def test_export_records_kind_and_movable_per_mesh(has_cuda, tmp_path):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    from src.rt.geometry import extract_scene_geometry
    from src.rt.scenes import trace_paths

    paths = trace_paths(CANYON, [TX], [RX], max_depth=1)
    meshes = extract_scene_geometry(CANYON)
    export_for_blender(paths, meshes, tmp_path)

    data = json.loads((tmp_path / "bundle.json").read_text())
    by_name = {m["name"]: m for m in data["meshes"]}
    assert "floor" in by_name
    assert by_name["floor"]["kind"] == "floor"
    assert by_name["floor"]["is_movable"] is False


@pytest.mark.gpu
def test_obj_vertex_count_matches_mesh(has_cuda, tmp_path):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    from src.rt.geometry import extract_scene_geometry
    from src.rt.scenes import trace_paths

    paths = trace_paths(CANYON, [TX], [RX], max_depth=1)
    meshes = extract_scene_geometry(CANYON)
    export_for_blender(paths, meshes, tmp_path)

    by_name = {m.name: m for m in meshes}
    for safe_name, m in [(n.replace("/", "_"), m) for n, m in by_name.items()]:
        text = (tmp_path / "meshes" / f"{safe_name}.obj").read_text()
        v_count = sum(1 for line in text.splitlines() if line.startswith("v "))
        f_count = sum(1 for line in text.splitlines() if line.startswith("f "))
        assert v_count == m.vertices.shape[0], m.name
        assert f_count == m.faces.shape[0], m.name