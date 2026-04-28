"""Sionna RT scene loading and path tracing — numpy results out, GPU state in.

The lecture page never holds onto the heavy Sionna/Mitsuba objects: this
module runs the path solver, copies what it needs into plain numpy arrays,
and returns. That makes results easy to ``@st.cache_data`` and means the
app never has to manage drjit lifetimes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sionna.rt import (
    PathSolver,
    PlanarArray,
    Receiver,
    Transmitter,
    load_scene,
    scene as scene_module,
)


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
class PathTraceResult:
    """Numpy snapshot of one path-tracing run."""

    scene_name: str
    tx_position: tuple[float, float, float]
    rx_position: tuple[float, float, float]
    frequency_hz: float
    max_depth: int

    # CIR
    cir_amplitudes: np.ndarray  # complex128, shape (num_paths,)
    cir_delays_s: np.ndarray    # float64,    shape (num_paths,)

    # 3D path geometry (Tx → interactions → Rx)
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


def _resolve_scene_path(scene_name: str) -> str:
    if scene_name not in AVAILABLE_SCENES:
        raise ValueError(
            f"unknown scene {scene_name!r}; "
            f"choose from {list(AVAILABLE_SCENES)}"
        )
    return getattr(scene_module, scene_name)


def trace_paths(
    scene_name: str,
    tx_position: tuple[float, float, float],
    rx_position: tuple[float, float, float],
    *,
    max_depth: int = 3,
    frequency_hz: float = 3.5e9,
) -> PathTraceResult:
    """Load ``scene_name``, place a SISO Tx/Rx pair, run :class:`PathSolver`,
    return the CIR and 3D polyline geometry as numpy arrays.

    The polyline for path *p* is ``Tx → vertices[..., p, :] (valid only) → Rx``.
    Invalid trailing entries in :attr:`PathTraceResult.polylines` are
    ``np.nan`` so plotly can break the line cleanly.
    """
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 1; got {max_depth}")

    scene_path = _resolve_scene_path(scene_name)
    scn = load_scene(scene_path)
    scn.frequency = frequency_hz
    scn.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scn.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")

    scn.add(Transmitter("tx", position=list(tx_position)))
    scn.add(Receiver("rx", position=list(rx_position)))

    paths = PathSolver()(scn, max_depth=max_depth)
    a, tau = paths.cir(out_type="numpy")
    # Sionna shapes: a (num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths, num_t),
    # tau (num_rx, num_tx, num_paths). We have a SISO link with one time slice.
    cir_a = a[0, 0, 0, 0, :, 0].astype(np.complex128)
    cir_tau = tau[0, 0, :].astype(np.float64)

    # Drop paths with NaN delay (no ray reached the receiver)
    finite = np.isfinite(cir_tau)
    cir_a = cir_a[finite]
    cir_tau = cir_tau[finite]

    # paths.vertices stores up to max_depth interaction points per path; slots
    # beyond a path's actual bounce count contain stale data (NOT zeros), so
    # we MUST consult paths.interactions[i] != 0 to know which vertex slots
    # are real. Filtering by ``allclose(vertex, 0)`` would let those stale
    # points leak into the polyline as fake zigzags.
    verts = np.asarray(paths.vertices, dtype=np.float64)
    inter_types = np.asarray(paths.interactions)
    # verts: (max_int, num_rx, num_tx, num_paths_total, 3)
    # inter: (max_int, num_rx, num_tx, num_paths_total)
    interaction_points = np.transpose(verts[:, 0, 0, finite, :], (1, 0, 2))   # (P, max_int, 3)
    interaction_valid = np.transpose(inter_types[:, 0, 0, finite] != 0, (1, 0))  # (P, max_int)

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

    return PathTraceResult(
        scene_name=scene_name,
        tx_position=tuple(tx_pt.tolist()),
        rx_position=tuple(rx_pt.tolist()),
        frequency_hz=float(frequency_hz),
        max_depth=int(max_depth),
        cir_amplitudes=cir_a,
        cir_delays_s=cir_tau,
        polylines=polylines,
        polyline_valid_lengths=valid_lengths,
    )
