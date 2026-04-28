"""Sionna RT radio map → numpy coverage snapshot.

A wrapper over :class:`sionna.rt.RadioMapSolver` that produces an RSS map
in dB (with shadowed cells masked to ``NaN``) plus the world-coordinate
``extent`` plotly/matplotlib need for an aligned overlay with the scene.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sionna.rt import (
    PlanarArray,
    RadioMapSolver,
    Transmitter,
    load_scene,
)

from src.rt.scenes import _resolve_scene_path


@dataclass(frozen=True)
class CoverageMap:
    """Numpy snapshot of one ``RadioMapSolver`` run."""

    scene_name: str
    tx_position: tuple[float, float, float]
    frequency_hz: float
    max_depth: int

    rss_db: np.ndarray   # (H, W) dB scale; shadowed cells = NaN
    extent: tuple[float, float, float, float]  # (x_min, x_max, y_min, y_max), metres
    cell_size_m: tuple[float, float]
    measurement_height_m: float

    @property
    def shape(self) -> tuple[int, int]:
        return self.rss_db.shape


def compute_coverage(
    scene_name: str,
    tx_position: tuple[float, float, float],
    *,
    max_depth: int = 3,
    cell_size_m: tuple[float, float] = (1.0, 1.0),
    frequency_hz: float = 3.5e9,
) -> CoverageMap:
    """Compute a planar coverage map at the default measurement height."""
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 1; got {max_depth}")
    if cell_size_m[0] <= 0 or cell_size_m[1] <= 0:
        raise ValueError(f"cell_size_m must be positive; got {cell_size_m}")

    scene_path = _resolve_scene_path(scene_name)
    scn = load_scene(scene_path)
    scn.frequency = frequency_hz
    scn.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scn.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scn.add(Transmitter("tx", position=list(tx_position)))

    rm = RadioMapSolver()(scn, max_depth=max_depth, cell_size=list(cell_size_m))

    rss_lin = np.asarray(rm.rss)[0]  # (H, W), linear
    with np.errstate(divide="ignore"):
        rss_db = np.where(rss_lin > 0.0, 10.0 * np.log10(rss_lin), np.nan)

    cell_centers = np.asarray(rm.cell_centers)  # (H, W, 3)
    x_axis = cell_centers[0, :, 0]
    y_axis = cell_centers[:, 0, 1]
    half_x, half_y = cell_size_m[0] / 2.0, cell_size_m[1] / 2.0
    extent = (
        float(x_axis.min() - half_x),
        float(x_axis.max() + half_x),
        float(y_axis.min() - half_y),
        float(y_axis.max() + half_y),
    )
    measurement_height = float(cell_centers[0, 0, 2])

    return CoverageMap(
        scene_name=scene_name,
        tx_position=tuple(float(v) for v in tx_position),
        frequency_hz=float(frequency_hz),
        max_depth=int(max_depth),
        rss_db=rss_db.astype(np.float32),
        extent=extent,
        cell_size_m=(float(cell_size_m[0]), float(cell_size_m[1])),
        measurement_height_m=measurement_height,
    )
