"""Traffic-pattern helpers for spawning multiple ``low_poly_car`` instances.

Sionna's bundled scenes either ship every car merged into a single mesh or
ship no cars at all, so we synthesise traffic by adding fresh
``low_poly_car`` shapes into the scene at our own positions. This module
generates the layout: lanes, slots, and per-car velocities.

Two-piece API:

- :class:`CarSpec` — one car: name + start / end positions. Speed is
  implicit (``|end - start| / num_frames``).
- :func:`traffic_pattern` — produces ``num_cars`` :class:`CarSpec` s laid
  out on multiple lanes so cars don't overlap. Speeds vary across cars.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence

from src.rt.scenes import Position


# Approximate dimensions of the bundled ``low_poly_car`` mesh.
CAR_LENGTH_M: float = 5.0
CAR_GAP_M: float = 8.0   # bumper-to-bumper gap target
CAR_STRIDE_M: float = CAR_LENGTH_M + CAR_GAP_M  # slot pitch along the road
DEFAULT_LANE_WIDTH_M: float = 4.0
DEFAULT_BASE_LANE_OFFSET_M: float = 3.0
DEFAULT_STREET_Z: float = 0.5

DEFAULT_SPEED_RANGE_MS: tuple[float, float] = (15.0, 60.0)


@dataclass(frozen=True)
class CarSpec:
    """One car's animation: a unique name + start / end positions."""
    name: str
    start_position: Position
    end_position: Position


def _slots_per_lane(span: float) -> int:
    return max(1, int(span / CAR_STRIDE_M))


def traffic_pattern(
    num_cars: int = 4,
    pattern: str = "two-way",
    *,
    street_length_m: float = 100.0,
    street_center_xy: tuple[float, float] = (0.0, 0.0),
    street_angle_deg: float = 0.0,
    lane_width_m: float = DEFAULT_LANE_WIDTH_M,
    base_lane_offset_m: float = DEFAULT_BASE_LANE_OFFSET_M,
    street_z: float = DEFAULT_STREET_Z,
    speed_range_ms: tuple[float, float] = DEFAULT_SPEED_RANGE_MS,
    seed: int = 0,
) -> list[CarSpec]:
    """Lay out ``num_cars`` cars without overlap on as many lanes as needed.

    Cars are first placed along a local +X axis, centred on the origin,
    then rotated by ``street_angle_deg`` (around Z) and translated by
    ``street_center_xy``. This lets users pin traffic onto an actual road
    in scenes where the canyon isn't axis-aligned (e.g. Munich, SF).

    Args:
        num_cars: total cars across all lanes / directions; ``>= 1``.
        pattern: ``"two-way"`` (half +X / half -X on opposite sides) or
            ``"one-way"`` (every car +X).
        street_length_m: total road length in metres.
        street_center_xy: ``(cx, cy)`` world-coords of the road's midpoint.
        street_angle_deg: rotation of the road around Z, in degrees.
            ``0`` keeps cars travelling along ``+X``.
        lane_width_m, base_lane_offset_m, street_z: lane geometry.
        speed_range_ms: ``(slow, fast)`` displacement per trajectory.
        seed: deterministic random offsets / speeds.
    """
    if num_cars < 1:
        raise ValueError(f"num_cars must be >= 1; got {num_cars}")
    if pattern not in ("two-way", "one-way"):
        raise ValueError(f"unknown pattern {pattern!r}")
    if street_length_m <= 0:
        raise ValueError("street_length_m must be positive")
    if speed_range_ms[1] <= speed_range_ms[0]:
        raise ValueError("speed_range_ms must be increasing")

    rng = random.Random(seed)
    half_len = street_length_m / 2.0
    slots_per_lane = _slots_per_lane(street_length_m)

    angle_rad = math.radians(float(street_angle_deg))
    cos_t = math.cos(angle_rad)
    sin_t = math.sin(angle_rad)
    cx, cy = float(street_center_xy[0]), float(street_center_xy[1])

    def _to_world(xl: float, yl: float) -> tuple[float, float]:
        return (cx + xl * cos_t - yl * sin_t,
                cy + xl * sin_t + yl * cos_t)

    if pattern == "one-way":
        directions = [(+1, num_cars)]
    else:
        half = num_cars // 2
        directions = [(+1, half), (-1, num_cars - half)]

    specs: list[CarSpec] = []
    car_idx = 0
    for direction, count in directions:
        if count == 0:
            continue
        lanes_needed = max(1, math.ceil(count / slots_per_lane))
        for i in range(count):
            lane = i % lanes_needed
            slot = i // lanes_needed
            lane_y_local = direction * (base_lane_offset_m + lane * lane_width_m)
            slot_x_local = -half_len + (slot + 0.5) * (street_length_m / max(slots_per_lane, 1))
            slot_x_local += (lane * 0.4 - 0.2) * CAR_STRIDE_M  # small jitter
            speed = rng.uniform(speed_range_ms[0], speed_range_ms[1])
            start_x_local, end_x_local = slot_x_local, slot_x_local + direction * speed

            sx, sy = _to_world(start_x_local, lane_y_local)
            ex, ey = _to_world(end_x_local, lane_y_local)
            specs.append(CarSpec(
                name=f"car_{car_idx}",
                start_position=(sx, sy, street_z),
                end_position=(ex, ey, street_z),
            ))
            car_idx += 1
    return specs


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


def max_cars_for_road(
    road_length_m: float, *, max_lanes: int = 6, both_directions: bool = True
) -> int:
    """Rough upper bound on cars for a road this long with this many lanes.

    Used by the page to size the 'cars' slider per scene so users can't
    request 500 cars on a 100 m canyon.
    """
    slots_per_lane = _slots_per_lane(road_length_m)
    return slots_per_lane * max_lanes * (2 if both_directions else 1)
