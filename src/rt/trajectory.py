"""Linear Tx trajectories — run path tracing at N interpolated positions.

The Animation tab uses this to pre-compute every keyframe before rendering,
so playback in the browser (via plotly ``frames``) is instantaneous.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.rt.scenes import PathTraceResult, trace_paths


def interp_positions(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    num_frames: int,
) -> np.ndarray:
    """Return ``num_frames`` linearly-spaced 3-D positions from ``start`` to ``end``.

    The first row is exactly ``start`` and the last is exactly ``end``.
    """
    if num_frames < 2:
        raise ValueError(f"num_frames must be >= 2; got {num_frames}")
    return np.linspace(np.asarray(start, dtype=np.float64),
                       np.asarray(end, dtype=np.float64),
                       num_frames)


@dataclass(frozen=True)
class TrajectoryTrace:
    """Outcome of a multi-frame trajectory run."""

    scene_name: str
    rx_position: tuple[float, float, float]
    frames: list[PathTraceResult]

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    @property
    def tx_path(self) -> np.ndarray:
        """``(num_frames, 3)`` Tx positions actually traced (handy for plotting)."""
        return np.asarray([f.tx_position for f in self.frames], dtype=np.float64)


def trace_trajectory(
    scene_name: str,
    tx_start: tuple[float, float, float],
    tx_end: tuple[float, float, float],
    rx_position: tuple[float, float, float],
    *,
    num_frames: int = 10,
    max_depth: int = 3,
    frequency_hz: float = 3.5e9,
) -> TrajectoryTrace:
    """Run ``trace_paths`` at ``num_frames`` linearly-interpolated Tx positions."""
    positions = interp_positions(tx_start, tx_end, num_frames)
    frames = [
        trace_paths(
            scene_name,
            tuple(float(c) for c in p),
            rx_position,
            max_depth=max_depth,
            frequency_hz=frequency_hz,
        )
        for p in positions
    ]
    return TrajectoryTrace(
        scene_name=scene_name,
        rx_position=tuple(float(c) for c in rx_position),
        frames=frames,
    )
