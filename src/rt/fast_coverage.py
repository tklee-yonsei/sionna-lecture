"""Fast 2D coverage approximation — image-based heuristic, NOT a learned model.

The actual RadioUNet (Levie et al. 2020) is a CNN trained on ray-traced
coverage maps. We can't ship its weights here, so this module implements
the simplest physics-based stand-in that runs in the same image domain:

    1. project buildings to a top-down 2D occupancy mask (bounding-box)
    2. for each output pixel, sample N points along the 2D line from Tx
    3. RSS_dB = base - 20·log10(distance) - α · (# blocked samples)

Runtime is dominated by one big vectorised numpy fancy-index and lands in
~10-100 ms for a 100×100 grid — close enough to the order-of-magnitude
that a learned model would deliver, useful for the lecture demo.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

@dataclass(frozen=True)
class FastCoverage:
    """Same shape as the ray-traced CoverageMap so the page can swap them."""

    rss_db: np.ndarray  # (H, W) — best-server (or single-Tx) RSS in dB
    extent: tuple[float, float, float, float]
    cell_size_m: float
    building_mask: np.ndarray  # (H, W) bool — what the heuristic saw
    elapsed_ms: float


def _buildings_to_mask(
    building_vertices: list[np.ndarray],
    extent: tuple[float, float, float, float],
    cell_size_m: float,
) -> np.ndarray:
    """Project every (V, 3) vertex array's xy bounding box into a 2D mask."""
    x_min, x_max, y_min, y_max = extent
    W = max(1, int(round((x_max - x_min) / cell_size_m)))
    H = max(1, int(round((y_max - y_min) / cell_size_m)))
    mask = np.zeros((H, W), dtype=bool)

    for v in building_vertices:
        v_xy = np.asarray(v)[:, :2]
        if v_xy.size == 0:
            continue
        xmin, ymin = v_xy.min(axis=0)
        xmax, ymax = v_xy.max(axis=0)
        j0 = max(0, int(np.floor((xmin - x_min) / cell_size_m)))
        j1 = min(W, int(np.ceil((xmax - x_min) / cell_size_m)))
        i0 = max(0, int(np.floor((ymin - y_min) / cell_size_m)))
        i1 = min(H, int(np.ceil((ymax - y_min) / cell_size_m)))
        if j1 > j0 and i1 > i0:
            mask[i0:i1, j0:j1] = True
    return mask


def fast_coverage(
    building_vertices: list[np.ndarray],
    tx_positions: list[tuple[float, float, float]],
    extent: tuple[float, float, float, float],
    cell_size_m: float = 1.0,
    *,
    tx_power_dbm: float = 20.0,
    frequency_hz: float = 3.5e9,
    attenuation_db_per_cell: float = 6.0,
    los_samples: int = 64,
) -> FastCoverage:
    """Compute a best-server coverage approximation via 2D LOS ray-casting.

    Args:
        meshes: scene geometry as returned by ``extract_scene_geometry``.
        tx_positions: list of (x, y, z); only xy is used (top-down).
        extent: (x_min, x_max, y_min, y_max) in metres.
        cell_size_m: pixel size of the output grid.
        tx_power_dbm: per-Tx EIRP. Per-Tx maps are reduced via best-server max.
        frequency_hz: carrier — affects free-space PL constant via λ = c/f.
        attenuation_db_per_cell: how much RSS drops per blocked sample on the line.
        los_samples: line-sampling resolution between Tx and each pixel.
    """
    t0 = time.perf_counter()

    building_mask = _buildings_to_mask(building_vertices, extent, cell_size_m)
    H, W = building_mask.shape
    x_min, x_max, y_min, y_max = extent
    xs = np.linspace(x_min, x_max, W)
    ys = np.linspace(y_min, y_max, H)
    X, Y = np.meshgrid(xs, ys)

    # Free-space PL constant at this frequency
    c_m_per_s = 2.998e8
    lam = c_m_per_s / frequency_hz
    fs_const_db = 20.0 * np.log10(4.0 * np.pi / lam)

    best_rss = np.full((H, W), -np.inf, dtype=np.float64)
    t = np.linspace(0.0, 1.0, los_samples).reshape(1, 1, -1)  # (1,1,N)

    for tx in tx_positions:
        tx_x, tx_y = float(tx[0]), float(tx[1])

        # 2D Euclidean distance from Tx to every pixel
        dx = X - tx_x
        dy = Y - tx_y
        dist = np.sqrt(dx ** 2 + dy ** 2)

        # Sample the line between Tx and each pixel at `los_samples` points,
        # convert to pixel indices, and look up the building mask.
        los_x = tx_x + dx[..., None] * t
        los_y = tx_y + dy[..., None] * t
        j_idx = ((los_x - x_min) / (x_max - x_min + 1e-12) * (W - 1)).astype(np.int32)
        i_idx = ((los_y - y_min) / (y_max - y_min + 1e-12) * (H - 1)).astype(np.int32)
        j_idx = np.clip(j_idx, 0, W - 1)
        i_idx = np.clip(i_idx, 0, H - 1)
        blocked = building_mask[i_idx, j_idx].sum(axis=-1)  # (H, W)

        rss = tx_power_dbm \
            - 20.0 * np.log10(np.maximum(dist, 0.5)) \
            - fs_const_db \
            - attenuation_db_per_cell * blocked.astype(np.float64)
        best_rss = np.maximum(best_rss, rss)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return FastCoverage(
        rss_db=best_rss,
        extent=extent,
        cell_size_m=cell_size_m,
        building_mask=building_mask,
        elapsed_ms=elapsed_ms,
    )
