"""Extract triangle meshes from Sionna RT scenes for 3D rendering.

Sionna's bundled scenes are Mitsuba ``.xml`` assemblies — each ``SceneObject``
wraps a Mitsuba ``Mesh``. We pull ``vertex_positions_buffer()`` and
``faces_buffer()`` once and return plain numpy so the lecture page can drop
the heavy drjit/Mitsuba context and render with ``plotly.Mesh3d``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np

from src.rt.scenes import (
    Position,
    _apply_object_overrides,
    _load_scene_stable,
    _resolve_scene_path,
    _spawn_cars,
)


# Height threshold below which an object is treated as a low scatterer
# (vehicles, sidewalk furniture) rather than a building. Tunable per scene
# but 5 m is a reasonable default — taller than the highest car / van and
# well below most building floors.
MOVABLE_Z_MAX_M = 5.0


@dataclass(frozen=True)
class SceneMesh:
    """One scene object as a numpy triangle mesh."""

    name: str
    vertices: np.ndarray  # (V, 3) float64
    faces: np.ndarray     # (F, 3) int64
    material_name: Optional[str] = None
    material_color: Optional[tuple[float, float, float]] = None

    @property
    def kind(self) -> str:
        """Heuristic label: 'floor' for ground planes, 'building' for the rest."""
        if "floor" in self.name.lower() or "ground" in self.name.lower():
            return "floor"
        if self.vertices[:, 2].max() <= 0.05:
            return "floor"
        return "building"

    @property
    def display_color(self) -> str:
        """Hex colour for visualization. Falls back to a generic gray-blue
        when the scene didn't surface a material — keeps existing scenes
        looking the same as before this change."""
        if self.material_color is None:
            return "#9aa6b8"
        # Lighten so 0.3 opacity overlay still reads on a white background.
        r, g, b = self.material_color
        lighten = lambda c: int(min(255, c * 200 + 60))
        return f"#{lighten(r):02x}{lighten(g):02x}{lighten(b):02x}"

    @property
    def is_movable(self) -> bool:
        """Plausibly a low scatterer the user may animate alongside Tx.

        Floors are skipped, and anything taller than
        :data:`MOVABLE_Z_MAX_M` is treated as a building. Auto-named
        ``no-name-N`` shapes used to be filtered out here because Sionna's
        position setter doesn't work for them, but we now move those
        shapes via a vertex-buffer-content bypass in
        :func:`src.rt.scenes._apply_object_overrides`, so they're back in.
        """
        if self.kind == "floor":
            return False
        return float(self.vertices[:, 2].max()) < MOVABLE_Z_MAX_M


def movable_objects(scene_name: str) -> list[tuple[str, Position]]:
    """``[(name, current_position)]`` for every object that passes the
    :attr:`SceneMesh.is_movable` heuristic — typically the cars / scatterers
    in a scene, never the floor or tall buildings.
    """
    from src.rt.scenes import list_scene_objects  # local import: avoid cycle

    positions = dict(list_scene_objects(scene_name))
    return [
        (m.name, positions[m.name])
        for m in extract_scene_geometry(scene_name)
        if m.is_movable and m.name in positions
    ]


def extract_scene_geometry(
    scene_name: str,
    *,
    object_overrides: Optional[Mapping[str, Position]] = None,
    cars: Optional[Mapping[str, Position]] = None,
) -> list[SceneMesh]:
    """Return one :class:`SceneMesh` per object in the named scene.

    Args:
        object_overrides: optional ``{name: (x, y, z)}``. The override
            uses scenes' content-match bypass so the returned vertices
            already reflect the moved object.
        cars: optional ``{name: (x, y, z)}`` of additional ``low_poly_car``
            instances to spawn into the scene at the given positions —
            handy for the Animation tab's traffic demo.
    """
    scene_path = _resolve_scene_path(scene_name)
    scn = _load_scene_stable(scene_path)

    if cars:
        _spawn_cars(scn, cars)
    if object_overrides:
        _apply_object_overrides(scn, object_overrides)

    meshes: list[SceneMesh] = []
    for name, obj in scn.objects.items():
        m = obj.mi_mesh
        v = np.asarray(m.vertex_positions_buffer()).reshape(-1, 3).astype(np.float64)
        f = np.asarray(m.faces_buffer()).reshape(-1, 3).astype(np.int64)

        mat_name: Optional[str] = None
        mat_color: Optional[tuple[float, float, float]] = None
        rm = obj.radio_material
        if rm is not None:
            mat_name = getattr(rm, "itu_type", None) or getattr(rm, "name", None)
            color = getattr(rm, "color", None)
            if color is not None:
                try:
                    mat_color = tuple(float(c) for c in color)[:3]
                except (TypeError, ValueError):
                    mat_color = None

        meshes.append(SceneMesh(
            name=name, vertices=v, faces=f,
            material_name=mat_name, material_color=mat_color,
        ))
    return meshes
