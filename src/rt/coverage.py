"""Sionna RT radio map → numpy coverage snapshot.

A wrapper over :class:`sionna.rt.RadioMapSolver` that produces an RSS map
in dB (with shadowed cells masked to ``NaN``) plus the world-coordinate
``extent`` plotly/matplotlib need for an aligned overlay with the scene.

Multi-Tx aware: passing more than one transmitter position returns a
per-Tx stack and exposes a 'best server' aggregate map.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from sionna.rt import (
    PlanarArray,
    RadioMapSolver,
    Transmitter,
    load_scene,
)

from src.rt.scenes import Position, _normalise_positions, _resolve_scene_path


@dataclass(frozen=True)
class CoverageMap:
    """Numpy snapshot of one ``RadioMapSolver`` run."""

    scene_name: str
    tx_positions: list[Position]
    frequency_hz: float
    max_depth: int

    rss_db_per_tx: np.ndarray  # shape (num_tx, H, W); shadow cells = NaN
    extent: tuple[float, float, float, float]  # (x_min, x_max, y_min, y_max), metres
    cell_size_m: tuple[float, float]
    measurement_height_m: float

    @property
    def num_tx(self) -> int:
        return len(self.tx_positions)

    @property
    def shape(self) -> tuple[int, int]:
        return self.rss_db_per_tx.shape[-2:]

    @property
    def aggregate_db(self) -> np.ndarray:
        """Best-server map: per-cell maximum RSS over all transmitters.

        Cells where every Tx is shadowed remain NaN.
        """
        # nanmax with all-NaN slice would warn; mask first.
        out = np.nanmax(np.where(np.isfinite(self.rss_db_per_tx),
                                 self.rss_db_per_tx, -np.inf), axis=0)
        out = np.where(np.isfinite(out), out, np.nan)
        return out

    @property
    def best_server_index(self) -> np.ndarray:
        """Per-cell index of the strongest Tx; -1 where every Tx is shadowed."""
        masked = np.where(np.isfinite(self.rss_db_per_tx),
                          self.rss_db_per_tx, -np.inf)
        idx = np.argmax(masked, axis=0)
        all_nan = ~np.isfinite(self.rss_db_per_tx).any(axis=0)
        idx = np.where(all_nan, -1, idx)
        return idx.astype(np.int32)


def compute_coverage(
    scene_name: str,
    tx_positions: Sequence[Position],
    *,
    max_depth: int = 3,
    cell_size_m: tuple[float, float] = (1.0, 1.0),
    frequency_hz: float = 3.5e9,
) -> CoverageMap:
    """Compute a planar coverage map at the default measurement height.

    Args:
        tx_positions: one or more transmitter positions; the result stack
            keeps them in this order.
    """
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 1; got {max_depth}")
    if cell_size_m[0] <= 0 or cell_size_m[1] <= 0:
        raise ValueError(f"cell_size_m must be positive; got {cell_size_m}")
    txs = _normalise_positions("tx_positions", tx_positions)

    scene_path = _resolve_scene_path(scene_name)
    scn = load_scene(scene_path)
    scn.frequency = frequency_hz
    scn.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scn.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    for i, pos in enumerate(txs):
        scn.add(Transmitter(f"tx_{i}", position=list(pos)))

    rm = RadioMapSolver()(scn, max_depth=max_depth, cell_size=list(cell_size_m))

    rss_lin = np.asarray(rm.rss)  # (num_tx, H, W), linear
    if rss_lin.ndim != 3 or rss_lin.shape[0] != len(txs):
        raise RuntimeError(
            f"RadioMapSolver returned {rss_lin.shape}; expected leading dim {len(txs)}"
        )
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
        tx_positions=txs,
        frequency_hz=float(frequency_hz),
        max_depth=int(max_depth),
        rss_db_per_tx=rss_db.astype(np.float32),
        extent=extent,
        cell_size_m=(float(cell_size_m[0]), float(cell_size_m[1])),
        measurement_height_m=measurement_height,
    )
