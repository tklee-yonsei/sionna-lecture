"""Linear Tx trajectories — run path tracing at N interpolated positions.

The Animation tab uses this to pre-compute every keyframe before rendering,
so playback in the browser (via plotly ``frames``) is instantaneous.

The trajectory animates *one* of the transmitters (Tx 0 by default); the
remaining Tx and all Rx stay at the positions the caller provides. Scene
objects can also be animated alongside the Tx (e.g., 'a car drives down
the canyon while Tx moves the other way') via ``moving_objects``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from src.rt.scenes import PathTraceResult, Position, list_scene_objects, trace_paths
from src.rt.traffic import CarSpec, car_positions_at_frame


@dataclass(frozen=True)
class MovingObject:
    """Animation spec for one scene object.

    The start position is read from the scene at trace time, so the caller
    only supplies an end position (and the object's name).
    """
    name: str
    end_position: Position


@dataclass(frozen=True)
class MovingObjectTrace:
    """Per-frame positions of an animated scene object."""
    name: str
    start_position: Position
    end_position: Position
    positions: np.ndarray  # (num_frames, 3)


def interp_positions(
    start: Position,
    end: Position,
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
class CarTrace:
    """Per-frame positions of one spawned car."""
    name: str
    positions: np.ndarray  # (num_frames, 3)


@dataclass(frozen=True)
class TrajectoryTrace:
    """Outcome of a multi-frame trajectory run."""

    scene_name: str
    rx_positions: list[Position]
    moving_tx_index: int
    static_tx_positions: list[Position]
    moving_objects: list[MovingObjectTrace]
    cars: list[CarTrace]
    frames: list[PathTraceResult]

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    @property
    def tx_path(self) -> np.ndarray:
        """``(num_frames, 3)`` positions of the *moving* Tx — for plotting."""
        return np.asarray(
            [f.tx_positions[self.moving_tx_index] for f in self.frames],
            dtype=np.float64,
        )


def trace_trajectory(
    scene_name: str,
    tx_start: Position,
    tx_end: Position,
    rx_positions: Sequence[Position],
    *,
    other_tx_positions: Sequence[Position] = (),
    moving_tx_index: int = 0,
    moving_objects: Optional[Sequence[MovingObject]] = None,
    cars: Optional[Sequence[CarSpec]] = None,
    num_frames: int = 10,
    max_depth: int = 3,
    frequency_hz: float = 3.5e9,
) -> TrajectoryTrace:
    """Run ``trace_paths`` at ``num_frames`` linearly-interpolated positions of one Tx.

    Args:
        scene_name: bundled Sionna scene.
        tx_start, tx_end: trajectory endpoints for the *moving* Tx.
        rx_positions: one or more receivers, all stationary.
        other_tx_positions: any additional Tx (stationary). Inserted into the
            scene at indices that skip ``moving_tx_index`` so the moving Tx
            ends up at that position in every frame's ``tx_positions``.
        moving_tx_index: index assigned to the moving Tx in the per-frame
            ``PathTraceResult.tx_positions`` list.
        moving_objects: optional scene objects that animate along with the
            Tx. Each :class:`MovingObject` only specifies an end position;
            the start is looked up from the scene.
        num_frames, max_depth, frequency_hz: passed through.
    """
    positions = interp_positions(tx_start, tx_end, num_frames)
    others = [tuple(float(c) for c in p) for p in other_tx_positions]
    rxs = [tuple(float(c) for c in p) for p in rx_positions]
    if not 0 <= moving_tx_index <= len(others):
        raise ValueError(
            f"moving_tx_index {moving_tx_index} out of range "
            f"for {len(others)} stationary Tx"
        )

    # Resolve start positions for any moving scene objects from the scene file.
    obj_traces: list[MovingObjectTrace] = []
    if moving_objects:
        scene_objs = dict(list_scene_objects(scene_name))
        for spec in moving_objects:
            if spec.name not in scene_objs:
                raise ValueError(
                    f"object {spec.name!r} not in scene {scene_name!r}"
                )
            start = scene_objs[spec.name]
            end = tuple(float(c) for c in spec.end_position)
            obj_traces.append(MovingObjectTrace(
                name=spec.name,
                start_position=start,
                end_position=end,
                positions=interp_positions(start, end, num_frames),
            ))

    car_specs = list(cars) if cars else []
    car_traces: list[CarTrace] = []
    if car_specs:
        for spec in car_specs:
            car_traces.append(CarTrace(
                name=spec.name,
                positions=interp_positions(spec.start_position, spec.end_position, num_frames),
            ))

    frames: list[PathTraceResult] = []
    for i, p in enumerate(positions):
        moving = tuple(float(c) for c in p)
        full_tx = list(others)
        full_tx.insert(moving_tx_index, moving)
        overrides = {ot.name: tuple(float(c) for c in ot.positions[i])
                     for ot in obj_traces} if obj_traces else None
        car_positions = (
            car_positions_at_frame(car_specs, i, num_frames) if car_specs else None
        )
        frames.append(trace_paths(
            scene_name, full_tx, rxs,
            object_overrides=overrides,
            cars=car_positions,
            max_depth=max_depth,
            frequency_hz=frequency_hz,
        ))

    return TrajectoryTrace(
        scene_name=scene_name,
        rx_positions=rxs,
        moving_tx_index=moving_tx_index,
        static_tx_positions=others,
        moving_objects=obj_traces,
        cars=car_traces,
        frames=frames,
    )
