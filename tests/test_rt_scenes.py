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
