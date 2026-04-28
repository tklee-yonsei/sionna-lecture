"""Tests for ``src.rt.trajectory``."""

from __future__ import annotations

import numpy as np
import pytest

from src.rt.trajectory import TrajectoryTrace, interp_positions, trace_trajectory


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
        rx_position=(0.0, 0.1, 1.5), num_frames=4, max_depth=2,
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
        rx_position=(0.0, 0.1, 1.5), num_frames=3, max_depth=2,
    )
    np.testing.assert_allclose(traj.frames[0].tx_position, (-30.0, 0.1, 25.0))
    np.testing.assert_allclose(traj.frames[-1].tx_position, (30.0, 0.1, 25.0))


@pytest.mark.gpu
def test_trajectory_path_count_varies_with_position(has_cuda):
    """Tx near a wall sees fewer paths than Tx in clear LOS — at least one
    frame should differ in path count from another (sanity that we are
    actually re-running the solver per frame, not memoizing)."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    traj = trace_trajectory(
        CANYON, tx_start=(-40.0, 0.1, 25.0), tx_end=(40.0, 0.1, 25.0),
        rx_position=(0.0, 0.1, 1.5), num_frames=5, max_depth=3,
    )
    counts = {f.num_paths for f in traj.frames}
    assert len(counts) > 1, f"all frames had identical path counts: {counts}"
