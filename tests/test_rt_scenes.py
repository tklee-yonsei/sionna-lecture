"""Tests for ``src.rt.scenes`` — path tracing on the small bundled scene."""

from __future__ import annotations

import numpy as np
import pytest

from src.rt.scenes import AVAILABLE_SCENES, PathTraceResult, trace_paths


CANYON = "simple_street_canyon"


def test_unknown_scene_name_raises():
    with pytest.raises(ValueError, match="unknown scene"):
        trace_paths("atlantis", (0, 0, 1.5), (10, 0, 1.5), max_depth=1)


def test_zero_max_depth_rejected():
    with pytest.raises(ValueError, match="max_depth"):
        trace_paths(CANYON, (0, 0, 1.5), (10, 0, 1.5), max_depth=0)


def test_available_scenes_lists_simple_canyon():
    assert CANYON in AVAILABLE_SCENES
    assert isinstance(AVAILABLE_SCENES, dict)


@pytest.mark.gpu
def test_simple_canyon_returns_well_formed_paths(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    res = trace_paths(CANYON, (-25.0, 0.1, 25.0), (25.0, 0.1, 1.5), max_depth=3)

    assert isinstance(res, PathTraceResult)
    assert res.scene_name == CANYON
    assert res.frequency_hz == pytest.approx(3.5e9)
    assert res.num_paths > 0
    assert res.cir_amplitudes.shape == (res.num_paths,)
    assert res.cir_delays_s.shape == (res.num_paths,)
    assert res.cir_amplitudes.dtype.kind == "c"
    assert (res.cir_delays_s >= 0.0).all(), "delays must be non-negative"
    assert (res.cir_powers >= 0.0).all()

    # Polyline shape and validity
    assert res.polylines.shape == (res.num_paths, 3 + 2, 3)  # max_depth + Tx + Rx
    assert (res.polyline_valid_lengths >= 2).all()  # every path has at least Tx + Rx
    assert (res.polyline_valid_lengths <= 5).all()


@pytest.mark.gpu
def test_los_path_has_smallest_delay_and_largest_power(has_cuda):
    """In the simple canyon, LOS exists and dominates."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    res = trace_paths(CANYON, (-25.0, 0.1, 25.0), (25.0, 0.1, 1.5), max_depth=2)
    los_idx = int(np.argmin(res.cir_delays_s))
    strongest_idx = int(np.argmax(res.cir_powers))
    assert los_idx == strongest_idx, (
        f"LOS (smallest delay) should be the strongest path; "
        f"min-delay idx={los_idx}, max-power idx={strongest_idx}"
    )


@pytest.mark.gpu
def test_higher_max_depth_finds_more_paths(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    p1 = trace_paths(CANYON, (-25.0, 0.1, 25.0), (25.0, 0.1, 1.5), max_depth=1)
    p3 = trace_paths(CANYON, (-25.0, 0.1, 25.0), (25.0, 0.1, 1.5), max_depth=3)
    assert p3.num_paths >= p1.num_paths


@pytest.mark.gpu
def test_los_polyline_has_two_vertices(has_cuda):
    """The line-of-sight ray has 0 interactions ⇒ polyline = (Tx, Rx)."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    res = trace_paths(CANYON, (-25.0, 0.1, 25.0), (25.0, 0.1, 1.5), max_depth=3)
    los_idx = int(np.argmin(res.cir_delays_s))
    assert int(res.polyline_valid_lengths[los_idx]) == 2

    # And those two vertices match the configured Tx / Rx
    np.testing.assert_allclose(res.polylines[los_idx, 0], res.tx_position, atol=1e-3)
    np.testing.assert_allclose(res.polylines[los_idx, 1], res.rx_position, atol=1e-3)


@pytest.mark.gpu
def test_polyline_lengths_match_solver_interaction_truth(has_cuda):
    """Each polyline's bounce count must equal the count Sionna reports.

    Regression for an earlier bug where unused interaction slots in
    ``paths.vertices`` carry stale (non-zero) data from prior paths;
    filtering by ``allclose(vertex, 0)`` then let those points leak in
    as fake bounces. We must consult ``paths.interactions[i] != 0`` to
    know which vertex slots are real.
    """
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")

    # Run the solver directly so we have the ground-truth interactions array.
    from sionna.rt import (
        PathSolver, PlanarArray, Receiver, Transmitter, load_scene,
        scene as scene_mod,
    )
    tx, rx = (-25.0, 0.1, 25.0), (25.0, 0.1, 1.5)
    scn = load_scene(scene_mod.simple_street_canyon)
    scn.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scn.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scn.add(Transmitter("tx", position=list(tx)))
    scn.add(Receiver("rx", position=list(rx)))
    paths = PathSolver()(scn, max_depth=3)
    inter = np.asarray(paths.interactions)  # (max_int, 1, 1, num_paths)
    truth_bounces = (inter[:, 0, 0, :] != 0).sum(axis=0)

    res = trace_paths(CANYON, tx, rx, max_depth=3)
    # res may have dropped some NaN-delay paths; assert that whichever paths
    # survived have the right number of bounces.
    assert res.num_paths == len(truth_bounces) or res.num_paths < len(truth_bounces)
    # Interactions are listed in the same order; align by position.
    bounces_in_result = res.polyline_valid_lengths - 2
    np.testing.assert_array_equal(bounces_in_result, truth_bounces[: res.num_paths])
