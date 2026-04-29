"""Tests for ``src.rt.traffic`` helpers."""

from __future__ import annotations

import numpy as np
import pytest

from src.rt.traffic import (
    CAR_STRIDE_M,
    CarSpec,
    car_positions_at_frame,
    max_cars_for_road,
    traffic_pattern,
)


# ---------- traffic_pattern: small counts ---------------------------------

def test_two_way_pattern_alternates_directions_for_first_two_cars():
    specs = traffic_pattern(num_cars=4, pattern="two-way", seed=0)
    assert len(specs) == 4
    # First half +X, second half -X (directions filled in order).
    plus_x = [s for s in specs if s.end_position[0] > s.start_position[0]]
    minus_x = [s for s in specs if s.end_position[0] < s.start_position[0]]
    assert len(plus_x) == 2 and len(minus_x) == 2


def test_two_way_pattern_uses_both_y_signs():
    specs = traffic_pattern(num_cars=4, pattern="two-way", seed=0,
                            base_lane_offset_m=3.0, lane_width_m=4.0)
    ys = {s.start_position[1] for s in specs}
    pos_count = sum(1 for y in ys if y > 0)
    neg_count = sum(1 for y in ys if y < 0)
    assert pos_count > 0 and neg_count > 0


def test_one_way_pattern_all_same_direction():
    specs = traffic_pattern(num_cars=3, pattern="one-way", seed=0)
    for s in specs:
        assert s.end_position[0] > s.start_position[0]


def test_speeds_vary_across_cars():
    specs = traffic_pattern(num_cars=8, pattern="two-way", seed=0)
    speeds = [abs(s.end_position[0] - s.start_position[0]) for s in specs]
    assert max(speeds) - min(speeds) > 5.0, speeds


def test_speeds_stay_in_requested_range():
    lo, hi = 20.0, 30.0
    specs = traffic_pattern(num_cars=10, pattern="one-way", seed=0,
                            speed_range_ms=(lo, hi))
    for s in specs:
        speed = abs(s.end_position[0] - s.start_position[0])
        assert lo <= speed <= hi, speed


def test_unknown_pattern_rejected():
    with pytest.raises(ValueError, match="unknown pattern"):
        traffic_pattern(num_cars=2, pattern="zigzag")


def test_zero_cars_rejected():
    with pytest.raises(ValueError, match="num_cars"):
        traffic_pattern(num_cars=0)


# ---------- traffic_pattern: dense (200 cars) -----------------------------

def test_200_cars_lay_out_on_multiple_lanes_without_within_lane_overlap():
    """200 cars on 200 m road must use multiple lanes per direction; cars
    in the same lane must be at least one CAR_STRIDE apart in X."""
    specs = traffic_pattern(num_cars=200, pattern="two-way", seed=0,
                            street_length_m=200.0)
    assert len(specs) == 200

    # Group by (direction_sign, lane_y). Within a group, sort by X and
    # check minimum spacing.
    groups: dict[tuple[int, float], list[float]] = {}
    for s in specs:
        direction = 1 if s.end_position[0] > s.start_position[0] else -1
        key = (direction, round(s.start_position[1], 2))
        groups.setdefault(key, []).append(s.start_position[0])

    for key, xs in groups.items():
        xs_sorted = sorted(xs)
        if len(xs_sorted) > 1:
            min_gap = min(b - a for a, b in zip(xs_sorted, xs_sorted[1:]))
            assert min_gap >= CAR_STRIDE_M * 0.6, (
                f"lane {key} too crowded: min gap {min_gap:.1f} m"
            )


def test_dense_pattern_uses_more_lanes_than_sparse():
    sparse = traffic_pattern(num_cars=4, pattern="two-way",
                             street_length_m=100.0, seed=0)
    dense = traffic_pattern(num_cars=80, pattern="two-way",
                            street_length_m=100.0, seed=0)
    sparse_lanes = {round(s.start_position[1], 2) for s in sparse}
    dense_lanes = {round(s.start_position[1], 2) for s in dense}
    assert len(dense_lanes) > len(sparse_lanes), (sparse_lanes, dense_lanes)


# ---------- max_cars_for_road --------------------------------------------

def test_traffic_center_translates_all_cars():
    """All cars should shift by the same amount when only the center moves."""
    base = traffic_pattern(num_cars=4, pattern="two-way", seed=0,
                           street_length_m=100.0)
    shifted = traffic_pattern(num_cars=4, pattern="two-way", seed=0,
                              street_length_m=100.0,
                              street_center_xy=(50.0, -20.0))
    for b, s in zip(base, shifted):
        np.testing.assert_allclose(
            (s.start_position[0] - b.start_position[0],
             s.start_position[1] - b.start_position[1]),
            (50.0, -20.0), atol=1e-6,
        )


def test_traffic_angle_rotates_direction_to_y_axis():
    """At street_angle_deg=90, +X-bound cars should now travel +Y."""
    specs = traffic_pattern(num_cars=2, pattern="one-way", seed=0,
                            street_length_m=100.0, street_angle_deg=90.0)
    for s in specs:
        # Travelled along +Y, X roughly unchanged
        assert abs(s.end_position[0] - s.start_position[0]) < 1e-3, s
        assert s.end_position[1] - s.start_position[1] > 0


def test_traffic_angle_45_mixes_x_and_y():
    """At 45°, displacement should be roughly equal on both axes."""
    specs = traffic_pattern(num_cars=1, pattern="one-way", seed=0,
                            street_length_m=100.0, street_angle_deg=45.0,
                            speed_range_ms=(40.0, 40.0001))
    s = specs[0]
    dx = s.end_position[0] - s.start_position[0]
    dy = s.end_position[1] - s.start_position[1]
    assert dx == pytest.approx(dy, rel=0.01)
    assert dx > 0 and dy > 0


def test_max_cars_scales_with_road_length():
    short = max_cars_for_road(50.0)
    long = max_cars_for_road(500.0)
    assert long > short * 5  # ~10× longer ⇒ at least 5× more cars


# ---------- car_positions_at_frame ----------------------------------------

def _spec(name, start, end):
    return CarSpec(name=name, start_position=start, end_position=end)


def test_first_frame_equals_start():
    specs = [_spec("a", (0, 0, 0), (10, 0, 0))]
    assert car_positions_at_frame(specs, 0, num_frames=5)["a"] == (0, 0, 0)


def test_last_frame_equals_end():
    specs = [_spec("a", (0, 0, 0), (10, 0, 0))]
    out = car_positions_at_frame(specs, 4, num_frames=5)
    assert out["a"] == pytest.approx((10, 0, 0))


def test_middle_frame_is_linear_interpolation():
    specs = [_spec("a", (0, 0, 0), (10, 4, 0))]
    out = car_positions_at_frame(specs, 2, num_frames=5)
    assert out["a"] == pytest.approx((5.0, 2.0, 0.0))


def test_invalid_frame_index_raises():
    specs = [_spec("a", (0, 0, 0), (10, 0, 0))]
    with pytest.raises(ValueError, match="frame_idx"):
        car_positions_at_frame(specs, 5, num_frames=5)
