"""Tests for ``src.rt.traffic`` helpers."""

from __future__ import annotations

import numpy as np
import pytest

from src.rt.traffic import CarSpec, car_positions_at_frame, traffic_pattern


# ---------- traffic_pattern ------------------------------------------------

def test_two_way_pattern_alternates_directions():
    specs = traffic_pattern(num_cars=4, pattern="two-way")
    assert len(specs) == 4
    # Even-indexed cars travel +X (end_x > start_x), odd-indexed -X.
    for i, s in enumerate(specs):
        sx, _, _ = s.start_position
        ex, _, _ = s.end_position
        if i % 2 == 0:
            assert ex > sx, f"car {i}: even index should travel +X"
        else:
            assert ex < sx, f"car {i}: odd index should travel -X"


def test_two_way_pattern_uses_both_lanes():
    specs = traffic_pattern(num_cars=4, pattern="two-way",
                            lane_y_offsets=(-3.0, 3.0))
    ys = {s.start_position[1] for s in specs}
    assert ys == {-3.0, 3.0}, ys


def test_one_way_pattern_all_same_direction():
    specs = traffic_pattern(num_cars=3, pattern="one-way")
    for s in specs:
        assert s.end_position[0] > s.start_position[0]


def test_pattern_speeds_differ_across_cars():
    specs = traffic_pattern(num_cars=4, pattern="two-way")
    speeds = [abs(s.end_position[0] - s.start_position[0]) for s in specs]
    assert len(set(speeds)) > 1, f"expected varying speeds, got {speeds}"


def test_unknown_pattern_rejected():
    with pytest.raises(ValueError, match="unknown pattern"):
        traffic_pattern(num_cars=2, pattern="zigzag")


def test_zero_cars_rejected():
    with pytest.raises(ValueError, match="num_cars"):
        traffic_pattern(num_cars=0)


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
    out = car_positions_at_frame(specs, 2, num_frames=5)  # halfway
    assert out["a"] == pytest.approx((5.0, 2.0, 0.0))


def test_invalid_frame_index_raises():
    specs = [_spec("a", (0, 0, 0), (10, 0, 0))]
    with pytest.raises(ValueError, match="frame_idx"):
        car_positions_at_frame(specs, 5, num_frames=5)


def test_single_frame_animation_returns_start():
    specs = [_spec("a", (0, 0, 0), (10, 0, 0))]
    out = car_positions_at_frame(specs, 0, num_frames=1)
    assert out["a"] == (0, 0, 0)
