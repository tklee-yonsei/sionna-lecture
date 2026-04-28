"""Tests for ``src.rt.geometry``."""

from __future__ import annotations

import numpy as np
import pytest

from src.rt.geometry import SceneMesh, extract_scene_geometry


@pytest.mark.gpu
def test_simple_canyon_returns_one_mesh_per_object(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    meshes = extract_scene_geometry("simple_street_canyon")
    assert len(meshes) > 1
    assert all(isinstance(m, SceneMesh) for m in meshes)


@pytest.mark.gpu
def test_meshes_have_well_formed_triangle_topology(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    meshes = extract_scene_geometry("simple_street_canyon")
    for m in meshes:
        assert m.vertices.ndim == 2 and m.vertices.shape[1] == 3
        assert m.vertices.dtype == np.float64
        assert m.faces.ndim == 2 and m.faces.shape[1] == 3
        assert m.faces.dtype == np.int64
        assert m.faces.size > 0
        # Every face index must reference a real vertex
        assert m.faces.max() < m.vertices.shape[0]
        assert m.faces.min() >= 0


@pytest.mark.gpu
def test_floor_mesh_is_classified_floor(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    meshes = extract_scene_geometry("simple_street_canyon")
    by_name = {m.name: m for m in meshes}
    assert "floor" in by_name, list(by_name)
    assert by_name["floor"].kind == "floor"


@pytest.mark.gpu
def test_building_meshes_have_nonzero_height(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    meshes = extract_scene_geometry("simple_street_canyon")
    buildings = [m for m in meshes if m.kind == "building"]
    assert len(buildings) > 0, "expected at least one non-floor mesh"
    for b in buildings:
        z_max = b.vertices[:, 2].max()
        assert z_max > 1.0, f"{b.name!r} has zero/low height ({z_max})"


def test_unknown_scene_rejected():
    with pytest.raises(ValueError, match="unknown scene"):
        extract_scene_geometry("atlantis")
