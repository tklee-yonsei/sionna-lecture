"""Sionna RT scene loading and path tracing — numpy results out, GPU state in.

The lecture page never holds onto the heavy Sionna/Mitsuba objects: this
module runs the path solver, copies what it needs into plain numpy arrays,
and returns. That makes results easy to ``@st.cache_data`` and means the
app never has to manage drjit lifetimes.

Multi-Tx/Rx ready: pass any number of transmitter and receiver positions;
the result fans out into one ``LinkPaths`` per (Rx, Tx) pair.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np

import drjit as dr
import mitsuba as mi
from sionna.rt import (
    ITURadioMaterial,
    PathSolver,
    PlanarArray,
    Receiver,
    SceneObject,
    Transmitter,
    load_scene,
    scene as scene_module,
)


Position = Tuple[float, float, float]


# Selected from sionna.rt.scene.* — small/fast scenes first, real cities below.
AVAILABLE_SCENES: dict[str, str] = {
    "simple_street_canyon": "Simple street canyon · 5 buildings · fast",
    "simple_street_canyon_with_cars": "Street canyon with cars · ~10 obj",
    "etoile": "Paris — Place de l'Étoile",
    "munich": "Munich downtown · real city",
    "florence": "Florence",
    "san_francisco": "San Francisco",
}


@dataclass(frozen=True)
class LinkPaths:
    """Numpy snapshot of all paths from a single Tx to a single Rx."""

    tx_index: int
    rx_index: int
    tx_position: Position
    rx_position: Position

    cir_amplitudes: np.ndarray  # complex128, shape (num_paths,)
    cir_delays_s: np.ndarray    # float64,    shape (num_paths,)
    polylines: np.ndarray       # float64,    shape (num_paths, max_vertices, 3)
    polyline_valid_lengths: np.ndarray  # int64, shape (num_paths,)

    @property
    def num_paths(self) -> int:
        return int(self.cir_amplitudes.shape[0])

    @property
    def cir_delays_ns(self) -> np.ndarray:
        return self.cir_delays_s * 1e9

    @property
    def cir_powers(self) -> np.ndarray:
        return np.abs(self.cir_amplitudes) ** 2


@dataclass(frozen=True)
class PathTraceResult:
    """Outcome of one ``PathSolver`` run over multi-Tx / multi-Rx positions."""

    scene_name: str
    tx_positions: list[Position]
    rx_positions: list[Position]
    frequency_hz: float
    max_depth: int
    links: list[LinkPaths]

    @property
    def num_tx(self) -> int:
        return len(self.tx_positions)

    @property
    def num_rx(self) -> int:
        return len(self.rx_positions)

    @property
    def num_links(self) -> int:
        return len(self.links)

    @property
    def num_paths(self) -> int:
        """Total number of paths summed across every (Rx, Tx) pair."""
        return sum(link.num_paths for link in self.links)

    def link(self, rx_index: int, tx_index: int) -> LinkPaths:
        for link in self.links:
            if link.rx_index == rx_index and link.tx_index == tx_index:
                return link
        raise KeyError(f"no link for (rx={rx_index}, tx={tx_index})")


def _resolve_scene_path(scene_name: str) -> str:
    if scene_name not in AVAILABLE_SCENES:
        raise ValueError(
            f"unknown scene {scene_name!r}; "
            f"choose from {list(AVAILABLE_SCENES)}"
        )
    return getattr(scene_module, scene_name)


def _normalise_positions(name: str, positions: Sequence[Position]) -> list[Position]:
    out = [tuple(float(c) for c in p) for p in positions]
    if not out:
        raise ValueError(f"{name} must have at least one position")
    for p in out:
        if len(p) != 3:
            raise ValueError(f"each {name} position must be a 3-tuple; got {p!r}")
    return out


def _load_scene_stable(scene_path: str):
    """Load ``scene_path`` with deterministic ``no-name-N`` suffixes.

    Sionna's :class:`SceneObject` keeps a module-global ``NO_NAME_COUNTER``
    that increments every time an unnamed Mitsuba shape is wrapped. Without
    a reset, two ``load_scene`` calls assign different ``no-name-3`` /
    ``no-name-4`` suffixes to the *same* physical mesh, which breaks any
    'remember this object name and move it later' workflow. Resetting the
    counter to 0 before each load gives a stable name → mesh mapping.
    """
    SceneObject.NO_NAME_COUNTER = 0
    return load_scene(scene_path)


def list_scene_objects(scene_name: str) -> list[tuple[str, Position]]:
    """Return ``(name, current_position)`` for every object in ``scene_name``.

    Useful for letting the page populate a 'pick something to move' dropdown
    without forcing the caller to load Sionna manually.
    """
    scene_path = _resolve_scene_path(scene_name)
    scn = _load_scene_stable(scene_path)
    return [
        (name, tuple(float(c) for c in np.asarray(obj.position).reshape(-1)))
        for name, obj in scn.objects.items()
    ]


def _build_vp_key_map(scn) -> dict[str, str]:
    """Map each ``SceneObject.name`` to its matching ``mi_scene_params``
    ``<id>.vertex_positions`` key by *vertex-buffer content* match.

    Sionna 2.0.1's :class:`SceneObject.position` setter assumes
    ``self._mi_mesh.id() + '.vertex_positions'`` is a key in
    ``scene.mi_scene_params`` — true for shapes with explicit XML ids
    (``mesh-floor``) but **false** for auto-generated shapes (parameter
    keys come out as ``object_<python_addr>.vertex_positions``). To move
    those shapes we have to find the right key ourselves.

    Match strategy: for each scene object, snapshot the vertex buffer
    Sionna already exposes (``obj._mi_mesh.vertex_positions_buffer()``)
    and compare it against every ``*.vertex_positions`` entry in
    ``mi_scene_params``. Buffers are tiny — under 100 vertices for the
    canyon scenes — so a direct ``np.allclose`` is fine.
    """
    params = scn.mi_scene_params
    vp_keys = [k for k in params.keys() if k.endswith(".vertex_positions")]
    out: dict[str, str] = {}
    for name, obj in scn.objects.items():
        obj_buf = np.asarray(obj._mi_mesh.vertex_positions_buffer())
        for vp_key in vp_keys:
            param_buf = np.asarray(params[vp_key])
            if obj_buf.shape == param_buf.shape and np.allclose(
                obj_buf, param_buf, atol=1e-3
            ):
                out[name] = vp_key
                break
    return out


def _set_object_position(scn, vp_key: str, obj, new_pos: Position) -> None:
    """Translate ``obj`` so its centre lands at ``new_pos``.

    Bypasses Sionna's broken-for-anonymous-shapes setter by writing the
    translated vertex buffer directly through ``mi_scene_params``.
    """
    cur = np.asarray(obj.position).reshape(-1)
    dx = float(new_pos[0]) - float(cur[0])
    dy = float(new_pos[1]) - float(cur[1])
    dz = float(new_pos[2]) - float(cur[2])

    params = scn.mi_scene_params
    verts = dr.unravel(mi.Point3f, params[vp_key])
    verts.x += dx
    verts.y += dy
    verts.z += dz
    params[vp_key] = dr.ravel(verts)
    params.update()
    scn.scene_geometry_updated()


def _apply_object_overrides(scn, overrides: Mapping[str, Position]) -> None:
    if not overrides:
        return
    name_to_vp_key = _build_vp_key_map(scn)
    for name, new_pos in overrides.items():
        if name not in scn.objects:
            raise ValueError(
                f"object {name!r} not in scene; available: {list(scn.objects)[:6]}…"
            )
        vp_key = name_to_vp_key.get(name)
        if vp_key is None:
            raise RuntimeError(
                f"could not resolve mi_scene_params key for {name!r}; "
                f"vertex-buffer match failed"
            )
        _set_object_position(scn, vp_key, scn.objects[name], new_pos)


def _spawn_cars(scn, cars: Mapping[str, Position]) -> None:
    """Add a fresh ``low_poly_car`` instance for every ``(name, position)`` and
    move it to that position. Names must be unique within the scene.

    All cars share one :class:`ITURadioMaterial` instance so we don't get the
    'Name 'bsdf' is already used' clash that happens when multiple
    ``low_poly_car`` shapes try to register their default per-shape material.
    """
    if not cars:
        return
    shared_mat = ITURadioMaterial("rt_demo_car_mat", "metal", 1.0)
    new_objects = []
    for name in cars:
        if name in scn.objects:
            raise ValueError(f"car name {name!r} clashes with existing scene object")
        new_objects.append(SceneObject(
            fname=scene_module.low_poly_car,
            name=name,
            radio_material=shared_mat,
        ))
    scn.edit(add=new_objects)
    # scn.edit rebuilt mi_scene_params; the content-match bypass picks up
    # the new vertex-positions keys.
    _apply_object_overrides(scn, dict(cars))


def trace_paths(
    scene_name: str,
    tx_positions: Sequence[Position],
    rx_positions: Sequence[Position],
    *,
    object_overrides: Optional[Mapping[str, Position]] = None,
    cars: Optional[Mapping[str, Position]] = None,
    max_depth: int = 3,
    frequency_hz: float = 3.5e9,
) -> PathTraceResult:
    """Trace paths from every transmitter to every receiver in the named scene.

    Args:
        scene_name: one of :data:`AVAILABLE_SCENES`.
        tx_positions: one or more ``(x, y, z)`` Tx positions.
        rx_positions: one or more ``(x, y, z)`` Rx positions.
        object_overrides: optional ``{scene_object_name: (x, y, z)}`` map; each
            named object is moved before path tracing so 'what does the CIR
            look like with this object somewhere else' demos work without
            re-authoring the scene.
        max_depth: maximum number of bounces per path; >= 1.
        frequency_hz: carrier frequency the scene is configured at.

    Returns:
        :class:`PathTraceResult` with one :class:`LinkPaths` entry per
        ``(rx_index, tx_index)`` pair.
    """
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 1; got {max_depth}")
    txs = _normalise_positions("tx_positions", tx_positions)
    rxs = _normalise_positions("rx_positions", rx_positions)

    scene_path = _resolve_scene_path(scene_name)
    scn = _load_scene_stable(scene_path)
    scn.frequency = frequency_hz
    scn.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scn.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")

    if cars:
        _spawn_cars(scn, cars)
    if object_overrides:
        _apply_object_overrides(scn, object_overrides)

    for i, pos in enumerate(txs):
        scn.add(Transmitter(f"tx_{i}", position=list(pos)))
    for j, pos in enumerate(rxs):
        scn.add(Receiver(f"rx_{j}", position=list(pos)))

    paths = PathSolver()(scn, max_depth=max_depth)
    a, tau = paths.cir(out_type="numpy")
    # Sionna shapes:
    #   a    : (num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths_max, num_t)
    #   tau  : (num_rx, num_tx, num_paths_max)
    #   verts: (max_int, num_rx, num_tx, num_paths_max, 3)
    #   inter: (max_int, num_rx, num_tx, num_paths_max)  (uint32; 0 = unused slot)
    verts = np.asarray(paths.vertices, dtype=np.float64)
    inter_types = np.asarray(paths.interactions)

    num_rx_dim = a.shape[0]
    num_tx_dim = a.shape[2]
    if num_rx_dim != len(rxs) or num_tx_dim != len(txs):
        raise RuntimeError(
            f"solver returned shape ({num_rx_dim}, {num_tx_dim}) but we placed "
            f"{len(rxs)} Rx / {len(txs)} Tx — abort"
        )

    links: list[LinkPaths] = []
    for rx_idx in range(num_rx_dim):
        for tx_idx in range(num_tx_dim):
            link = _extract_link(
                a, tau, verts, inter_types,
                rx_idx=rx_idx, tx_idx=tx_idx,
                tx_position=txs[tx_idx],
                rx_position=rxs[rx_idx],
            )
            links.append(link)

    return PathTraceResult(
        scene_name=scene_name,
        tx_positions=txs,
        rx_positions=rxs,
        frequency_hz=float(frequency_hz),
        max_depth=int(max_depth),
        links=links,
    )


def _extract_link(
    a: np.ndarray,
    tau: np.ndarray,
    verts: np.ndarray,
    inter_types: np.ndarray,
    *,
    rx_idx: int,
    tx_idx: int,
    tx_position: Position,
    rx_position: Position,
) -> LinkPaths:
    """Pull the (rx_idx, tx_idx) slice out of the solver's tensors."""
    cir_a = a[rx_idx, 0, tx_idx, 0, :, 0].astype(np.complex128)
    cir_tau = tau[rx_idx, tx_idx, :].astype(np.float64)

    finite = np.isfinite(cir_tau)
    cir_a = cir_a[finite]
    cir_tau = cir_tau[finite]

    # Build polylines (Tx → bounces → Rx). paths.interactions tells us which
    # vertex slots are real bounces — filtering by "vertex is non-zero" would
    # let stale slots leak in (see fix(rt) commit 14ffa1c).
    interaction_points = np.transpose(verts[:, rx_idx, tx_idx, finite, :], (1, 0, 2))
    interaction_valid = np.transpose(
        inter_types[:, rx_idx, tx_idx, finite] != 0, (1, 0)
    )

    num_paths, max_int, _ = interaction_points.shape
    max_vertices = max_int + 2  # Tx + interactions + Rx
    polylines = np.full((num_paths, max_vertices, 3), np.nan, dtype=np.float64)
    valid_lengths = np.zeros(num_paths, dtype=np.int64)

    tx_pt = np.asarray(tx_position, dtype=np.float64)
    rx_pt = np.asarray(rx_position, dtype=np.float64)
    for p in range(num_paths):
        polylines[p, 0] = tx_pt
        valid_int = 0
        for i in range(max_int):
            if interaction_valid[p, i]:
                polylines[p, 1 + valid_int] = interaction_points[p, i]
                valid_int += 1
        polylines[p, 1 + valid_int] = rx_pt
        valid_lengths[p] = 2 + valid_int

    return LinkPaths(
        tx_index=tx_idx,
        rx_index=rx_idx,
        tx_position=tuple(float(c) for c in tx_pt),
        rx_position=tuple(float(c) for c in rx_pt),
        cir_amplitudes=cir_a,
        cir_delays_s=cir_tau,
        polylines=polylines,
        polyline_valid_lengths=valid_lengths,
    )
