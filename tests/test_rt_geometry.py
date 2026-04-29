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


@pytest.mark.gpu
def test_object_override_shifts_the_returned_mesh(has_cuda):
    """When an override moves a building, every vertex of that object
    shifts by exactly the override delta. Other objects untouched."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    from src.rt.scenes import list_scene_objects
    orig = dict(list_scene_objects("simple_street_canyon"))

    base = {m.name: m for m in extract_scene_geometry("simple_street_canyon")}
    delta = np.array([20.0, 0.0, 0.0])
    target_pos = tuple((np.asarray(orig["building_2"]) + delta).tolist())

    moved = {m.name: m for m in extract_scene_geometry(
        "simple_street_canyon",
        object_overrides={"building_2": target_pos},
    )}
    np.testing.assert_allclose(
        moved["building_2"].vertices - base["building_2"].vertices,
        np.broadcast_to(delta, base["building_2"].vertices.shape),
        atol=1e-3,
    )
    # Other objects are untouched
    np.testing.assert_allclose(moved["floor"].vertices, base["floor"].vertices)


@pytest.mark.gpu
def test_unknown_override_target_raises(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    with pytest.raises(ValueError, match="not in scene"):
        extract_scene_geometry(
            "simple_street_canyon",
            object_overrides={"phantom_object": (0, 0, 0)},
        )


# ---------- movable heuristic ---------------------------------------------

@pytest.mark.gpu
def test_movable_excludes_floors_and_tall_buildings(has_cuda):
    """is_movable is False for floors and any shape ≥ MOVABLE_Z_MAX_M tall."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    for m in extract_scene_geometry("simple_street_canyon_with_cars"):
        if m.kind == "floor":
            assert not m.is_movable, f"{m.name}: floor should not be movable"
        if float(m.vertices[:, 2].max()) >= 5.0:
            assert not m.is_movable, f"{m.name}: tall (>=5m) should not be movable"


@pytest.mark.gpu
def test_canyon_meshes_carry_their_radio_material_name_and_color(has_cuda):
    """Sionna's simple_street_canyon assigns ITU types per building (brick,
    glass, marble, wood) in its XML. extract_scene_geometry should surface
    each mesh's material_name and material_color so the page can colour
    them distinctly."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    meshes = extract_scene_geometry("simple_street_canyon")
    materials = {m.material_name for m in meshes if m.material_name}
    # Either ITU type names or material id names — both are acceptable as
    # long as something non-None comes through.
    assert materials, "no material_name surfaced on any mesh"
    for m in meshes:
        if m.material_color is not None:
            r, g, b = m.material_color
            assert 0.0 <= r <= 1.0 and 0.0 <= g <= 1.0 and 0.0 <= b <= 1.0


@pytest.mark.gpu
def test_display_color_is_hex_when_material_is_set(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    for m in extract_scene_geometry("simple_street_canyon"):
        c = m.display_color
        assert c.startswith("#") and len(c) == 7
        # Any valid hex triplet
        int(c[1:], 16)


def test_display_color_falls_back_when_material_color_is_none():
    """SceneMeshes constructed without material info keep the legacy default
    so existing call sites that don't yet pass materials still render."""
    from src.rt.geometry import SceneMesh
    m = SceneMesh(
        name="x",
        vertices=np.array([[0.0, 0.0, 0.0]]),
        faces=np.array([[0, 0, 0]]),
    )
    assert m.material_name is None
    assert m.material_color is None
    assert m.display_color == "#9aa6b8"


@pytest.mark.gpu
def test_canyon_with_cars_lists_at_least_one_low_scatterer(has_cuda):
    """The 'with cars' canyon has a low (z_max ≈ 1.5 m) car-mesh that
    survives the filter even though it's anonymously named — the
    vertex-buffer-content override path supports those now."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    from src.rt.geometry import movable_objects
    movables = movable_objects("simple_street_canyon_with_cars")
    assert len(movables) >= 1, movables
    for name, pos in movables:
        assert pos[2] < 5.0


@pytest.mark.gpu
def test_canyon_without_cars_has_no_movable_objects(has_cuda):
    """Plain street canyon: only floor + tall buildings → nothing low."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    from src.rt.geometry import movable_objects
    assert movable_objects("simple_street_canyon") == []
