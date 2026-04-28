"""Tests for ``src.rt.trajectory``."""

from __future__ import annotations

import numpy as np
import pytest

from src.rt.trajectory import (
    MovingObject,
    MovingObjectTrace,
    TrajectoryTrace,
    interp_positions,
    trace_trajectory,
)


# ---------- interp_positions (no GPU needed) -------------------------------

def test_interp_endpoints_match_inputs():
    p = interp_positions((1.0, 2.0, 3.0), (10.0, -2.0, 0.5), num_frames=5)
    np.testing.assert_allclose(p[0], (1.0, 2.0, 3.0))
    np.testing.assert_allclose(p[-1], (10.0, -2.0, 0.5))
    assert p.shape == (5, 3)


def test_interp_uniform_spacing():
    p = interp_positions((0, 0, 0), (4, 0, 0), num_frames=5)
    diffs = np.diff(p[:, 0])
    np.testing.assert_allclose(diffs, np.full_like(diffs, 1.0))


def test_interp_rejects_too_few_frames():
    with pytest.raises(ValueError, match="num_frames"):
        interp_positions((0, 0, 0), (1, 1, 1), num_frames=1)


# ---------- trace_trajectory (CUDA) ---------------------------------------

CANYON = "simple_street_canyon"


@pytest.mark.gpu
def test_trace_trajectory_returns_one_frame_per_position(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    traj = trace_trajectory(
        CANYON, tx_start=(-25.0, 0.1, 25.0), tx_end=(25.0, 0.1, 25.0),
        rx_positions=[(0.0, 0.1, 1.5)], num_frames=4, max_depth=2,
    )
    assert isinstance(traj, TrajectoryTrace)
    assert traj.num_frames == 4
    assert traj.tx_path.shape == (4, 3)
    # Tx positions strictly progress along x
    assert (np.diff(traj.tx_path[:, 0]) > 0).all()


@pytest.mark.gpu
def test_each_frame_records_its_own_tx_position(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    traj = trace_trajectory(
        CANYON, tx_start=(-30.0, 0.1, 25.0), tx_end=(30.0, 0.1, 25.0),
        rx_positions=[(0.0, 0.1, 1.5)], num_frames=3, max_depth=2,
    )
    assert traj.frames[0].tx_positions[0] == pytest.approx((-30.0, 0.1, 25.0))
    assert traj.frames[-1].tx_positions[0] == pytest.approx((30.0, 0.1, 25.0))


@pytest.mark.gpu
def test_trajectory_path_count_varies_with_position(has_cuda):
    """Tx near a wall sees fewer paths than Tx in clear LOS — at least one
    frame should differ in path count from another (sanity that the solver
    is actually re-run per frame, not memoized)."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    traj = trace_trajectory(
        CANYON, tx_start=(-40.0, 0.1, 25.0), tx_end=(40.0, 0.1, 25.0),
        rx_positions=[(0.0, 0.1, 1.5)], num_frames=5, max_depth=3,
    )
    counts = {f.num_paths for f in traj.frames}
    assert len(counts) > 1, f"all frames had identical path counts: {counts}"


@pytest.mark.gpu
def test_trajectory_with_static_tx_keeps_them_in_every_frame(has_cuda):
    """When the user supplies extra stationary Tx, every frame contains
    them at the same positions; only the moving Tx changes."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    static = [(40.0, 0.1, 25.0)]
    traj = trace_trajectory(
        CANYON, tx_start=(-30.0, 0.1, 25.0), tx_end=(30.0, 0.1, 25.0),
        rx_positions=[(0.0, 0.1, 1.5)],
        other_tx_positions=static,
        num_frames=3, max_depth=2,
    )
    # Each frame has 2 Tx total: the moving one (index 0) and the static one (index 1)
    for f in traj.frames:
        assert f.num_tx == 2
        assert f.tx_positions[1] == pytest.approx(static[0])
    # Moving Tx still progresses
    moving_xs = [f.tx_positions[0][0] for f in traj.frames]
    assert moving_xs[0] < moving_xs[-1]


@pytest.mark.gpu
def test_trajectory_with_two_rx_runs_solver_per_frame(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    traj = trace_trajectory(
        CANYON, tx_start=(-20.0, 0.1, 25.0), tx_end=(20.0, 0.1, 25.0),
        rx_positions=[(0.0, 0.1, 1.5), (-10.0, 30.0, 1.5)],
        num_frames=3, max_depth=2,
    )
    # Each frame should contain 2 links (1 Tx × 2 Rx)
    for f in traj.frames:
        assert f.num_links == 2


# ---------- moving scene objects ------------------------------------------

@pytest.mark.gpu
def test_moving_object_trace_records_start_end_and_per_frame_positions(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    end_pos = (0.0, 0.1, 13.0)
    traj = trace_trajectory(
        CANYON, tx_start=(-25.0, 0.1, 25.0), tx_end=(25.0, 0.1, 25.0),
        rx_positions=[(0.0, 0.1, 1.5)],
        moving_objects=[MovingObject(name="building_6", end_position=end_pos)],
        num_frames=5, max_depth=2,
    )
    assert len(traj.moving_objects) == 1
    ot = traj.moving_objects[0]
    assert isinstance(ot, MovingObjectTrace)
    assert ot.name == "building_6"
    np.testing.assert_allclose(ot.positions[-1], end_pos, atol=1e-3)
    assert ot.positions.shape == (5, 3)
    # Start position came from the scene
    assert ot.start_position != end_pos


@pytest.mark.gpu
def test_moving_object_actually_moves_across_frames(has_cuda):
    """When an object's path covers a long distance, the per-frame total
    received power must vary — proving the per-frame override hits the solver."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    traj = trace_trajectory(
        CANYON, tx_start=(-25.0, 0.1, 25.0), tx_end=(-25.0, 0.1, 25.0),  # static Tx
        rx_positions=[(25.0, 0.1, 1.5)],
        moving_objects=[MovingObject(name="building_6", end_position=(0.0, 0.1, 13.0))],
        num_frames=5, max_depth=3,
    )
    totals = [float(f.links[0].cir_powers.sum()) for f in traj.frames]
    # First and last total should differ — building_6 traveled a lot
    assert not np.isclose(totals[0], totals[-1], rtol=1e-3), totals


@pytest.mark.gpu
def test_unknown_moving_object_raises(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    with pytest.raises(ValueError, match="not in scene"):
        trace_trajectory(
            CANYON, tx_start=(-25.0, 0.1, 25.0), tx_end=(25.0, 0.1, 25.0),
            rx_positions=[(0.0, 0.1, 1.5)],
            moving_objects=[MovingObject(name="phantom", end_position=(0, 0, 0))],
            num_frames=3, max_depth=2,
        )


# ---------- spawned cars --------------------------------------------------

@pytest.mark.gpu
def test_trajectory_records_one_car_trace_per_spec(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    from src.rt.traffic import CarSpec
    traj = trace_trajectory(
        CANYON, tx_start=(-25.0, 0.1, 25.0), tx_end=(25.0, 0.1, 25.0),
        rx_positions=[(0.0, 0.1, 1.5)],
        cars=[
            CarSpec(name="car_0", start_position=(-30.0, -3.0, 0.5),
                    end_position=(30.0, -3.0, 0.5)),
            CarSpec(name="car_1", start_position=(30.0, 3.0, 0.5),
                    end_position=(-30.0, 3.0, 0.5)),
        ],
        num_frames=3, max_depth=2,
    )
    assert len(traj.cars) == 2
    np.testing.assert_allclose(traj.cars[0].positions[0], (-30.0, -3.0, 0.5), atol=1e-3)
    np.testing.assert_allclose(traj.cars[0].positions[-1], (30.0, -3.0, 0.5), atol=1e-3)
    # Each frame's PathTraceResult records the actual scene (cars added)
    for f in traj.frames:
        # tx_positions has 1, plus cars are scene objects (not Tx), so num_tx == 1
        assert f.num_tx == 1


@pytest.mark.gpu
def test_cars_in_path_change_link_power_across_frames(has_cuda):
    """When a car drives along the LOS line at street level, the link's
    total received power must vary across frames. Tx and Rx are placed at
    pedestrian height (~1.5 m) so the 1.5-m-tall car can actually block."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    from src.rt.traffic import CarSpec
    traj = trace_trajectory(
        CANYON, tx_start=(-25.0, 0.1, 1.5), tx_end=(-25.0, 0.1, 1.5),
        rx_positions=[(25.0, 0.1, 1.5)],
        cars=[
            CarSpec(name="car_los", start_position=(-30.0, 0.1, 0.5),
                    end_position=(30.0, 0.1, 0.5)),
        ],
        num_frames=4, max_depth=3,
    )
    totals = [float(f.links[0].cir_powers.sum()) for f in traj.frames]
    assert max(totals) > 0
    assert max(totals) - min(totals) > 0.05 * max(totals), (
        f"car driving the LOS produced no measurable power change: {totals}"
    )
