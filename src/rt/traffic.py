"""Traffic-pattern helpers for spawning multiple ``low_poly_car`` instances.

Sionna's ``simple_street_canyon_with_cars`` ships every car merged into a
single low-z mesh, which means the user can only ever animate 'all the cars
together'. To get a 'normal traffic' look — N individual vehicles, each
with its own velocity, no collisions — we spawn fresh ``low_poly_car`` shapes
into the *base* scene and animate each independently.

Two-piece API:

- :class:`CarSpec` describes one car: a unique name plus start / end
  positions across the trajectory. Speed is implicit
  (``|end - start| / num_frames``).
- :func:`traffic_pattern` generates a tidy multi-lane pattern for the
  Animation tab's preset buttons.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.rt.scenes import Position


@dataclass(frozen=True)
class CarSpec:
    """One car's animation: a unique name + start / end positions."""
    name: str
    start_position: Position
    end_position: Position


def traffic_pattern(
    num_cars: int = 4,
    pattern: str = "two-way",
    *,
    street_x_range: tuple[float, float] = (-50.0, 50.0),
    lane_y_offsets: tuple[float, float] = (-3.0, 3.0),
    street_z: float = 0.5,
) -> list[CarSpec]:
    """Generate ``num_cars`` :class:`CarSpec` s in a 'street-traffic' layout.

    Patterns:

    - ``"two-way"`` (default): even-indexed cars travel ``+X`` in one lane,
      odd-indexed travel ``-X`` in the opposite lane. Speeds vary so the
      animation has 'natural' rhythm and cars don't sit on top of each other.
    - ``"one-way"``: every car travels ``+X``, in a single lane, staggered
      starts and varying speeds.
    """
    if num_cars < 1:
        raise ValueError(f"num_cars must be >= 1; got {num_cars}")
    if pattern not in ("two-way", "one-way"):
        raise ValueError(f"unknown pattern {pattern!r}")

    x_min, x_max = float(street_x_range[0]), float(street_x_range[1])
    span = x_max - x_min
    out: list[CarSpec] = []

    if pattern == "two-way":
        for i in range(num_cars):
            going_right = (i % 2 == 0)
            lane_y = float(lane_y_offsets[0] if going_right else lane_y_offsets[1])
            speed = 25.0 + (i * 13) % 35
            slot = i // 2
            slots_per_dir = (num_cars + 1) // 2
            stride = span / max(slots_per_dir + 1, 2)
            if going_right:
                start_x = x_min + (slot + 1) * stride
                end_x = start_x + speed
            else:
                start_x = x_max - (slot + 1) * stride
                end_x = start_x - speed
            out.append(CarSpec(
                name=f"car_{i}",
                start_position=(start_x, lane_y, street_z),
                end_position=(end_x, lane_y, street_z),
            ))
    else:  # one-way
        lane_y = float(lane_y_offsets[0])
        stride = span / max(num_cars + 1, 2)
        for i in range(num_cars):
            speed = 30.0 + (i * 11) % 30
            start_x = x_min + (i + 1) * stride
            end_x = start_x + speed
            out.append(CarSpec(
                name=f"car_{i}",
                start_position=(start_x, lane_y, street_z),
                end_position=(end_x, lane_y, street_z),
            ))

    return out


def car_positions_at_frame(specs: Sequence[CarSpec], frame_idx: int, num_frames: int) -> dict[str, Position]:
    """Return ``{name: position}`` for every car at ``frame_idx`` of a
    ``num_frames``-long animation. Linear interpolation between start and end."""
    if num_frames < 1:
        raise ValueError(f"num_frames must be >= 1; got {num_frames}")
    if not 0 <= frame_idx < num_frames:
        raise ValueError(f"frame_idx {frame_idx} out of range [0, {num_frames})")
    if num_frames == 1:
        t = 0.0
    else:
        t = frame_idx / (num_frames - 1)

    out: dict[str, Position] = {}
    for s in specs:
        sx, sy, sz = s.start_position
        ex, ey, ez = s.end_position
        out[s.name] = (
            float(sx + t * (ex - sx)),
            float(sy + t * (ey - sy)),
            float(sz + t * (ez - sz)),
        )
    return out
