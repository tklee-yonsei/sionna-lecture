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

from sionna.rt import load_scene

from src.rt.scenes import Position, _apply_object_overrides, _resolve_scene_path


@dataclass(frozen=True)
class SceneMesh:
    """One scene object as a numpy triangle mesh."""

    name: str
    vertices: np.ndarray  # (V, 3) float64
    faces: np.ndarray     # (F, 3) int64

    @property
    def kind(self) -> str:
        """Heuristic label: 'floor' for ground planes, 'building' for the rest."""
        if "floor" in self.name.lower() or "ground" in self.name.lower():
            return "floor"
        if self.vertices[:, 2].max() <= 0.05:
            return "floor"
        return "building"


def extract_scene_geometry(
    scene_name: str,
    *,
    object_overrides: Optional[Mapping[str, Position]] = None,
) -> list[SceneMesh]:
    """Return one :class:`SceneMesh` per object in the named scene.

    Args:
        object_overrides: optional ``{name: (x, y, z)}``. Sionna mutates the
            mesh's vertex buffer when ``SceneObject.position`` is set, so
            after the override the returned :class:`SceneMesh.vertices`
            already reflect the moved object.
    """
    scene_path = _resolve_scene_path(scene_name)
    scn = load_scene(scene_path)

    if object_overrides:
        _apply_object_overrides(scn, object_overrides)

    meshes: list[SceneMesh] = []
    for name, obj in scn.objects.items():
        m = obj.mi_mesh
        v = np.asarray(m.vertex_positions_buffer()).reshape(-1, 3).astype(np.float64)
        f = np.asarray(m.faces_buffer()).reshape(-1, 3).astype(np.int64)
        meshes.append(SceneMesh(name=name, vertices=v, faces=f))
    return meshes
