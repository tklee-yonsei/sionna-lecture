"""Tests for ``src.rt.coverage``."""

from __future__ import annotations

import numpy as np
import pytest

from src.rt.coverage import CoverageMap, compute_coverage


CANYON = "simple_street_canyon"


def test_invalid_depth_rejected():
    with pytest.raises(ValueError, match="max_depth"):
        compute_coverage(CANYON, (0, 0, 25), max_depth=0)


@pytest.mark.parametrize("cs", [(0.0, 1.0), (1.0, -2.0)])
def test_invalid_cell_size_rejected(cs):
    with pytest.raises(ValueError, match="cell_size_m"):
        compute_coverage(CANYON, (0, 0, 25), cell_size_m=cs)


@pytest.mark.gpu
def test_simple_canyon_coverage_map_shape_and_extent(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    cm = compute_coverage(CANYON, (-25.0, 0.1, 25.0), max_depth=2, cell_size_m=(1.0, 1.0))

    assert isinstance(cm, CoverageMap)
    assert cm.scene_name == CANYON
    assert cm.shape[0] > 10 and cm.shape[1] > 10

    x_min, x_max, y_min, y_max = cm.extent
    assert x_max - x_min == pytest.approx(cm.shape[1] * cm.cell_size_m[0], abs=2.0)
    assert y_max - y_min == pytest.approx(cm.shape[0] * cm.cell_size_m[1], abs=2.0)


@pytest.mark.gpu
def test_coverage_has_signal_near_the_transmitter(has_cuda):
    """Cell containing the Tx XY projection must have a finite (non-NaN) RSS."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    tx = (-25.0, 0.1, 25.0)
    cm = compute_coverage(CANYON, tx, max_depth=2)

    x_min, x_max, y_min, y_max = cm.extent
    H, W = cm.shape
    col = int((tx[0] - x_min) / cm.cell_size_m[0])
    row = int((tx[1] - y_min) / cm.cell_size_m[1])
    if 0 <= row < H and 0 <= col < W:
        # Take a small neighborhood so the test isn't fragile to which exact
        # cell the Tx falls into.
        r0, r1 = max(row - 2, 0), min(row + 3, H)
        c0, c1 = max(col - 2, 0), min(col + 3, W)
        neighborhood = cm.rss_db[r0:r1, c0:c1]
        assert np.isfinite(neighborhood).any(), (
            "no finite RSS in cells around the Tx — solver/extent disagree"
        )


@pytest.mark.gpu
def test_some_cells_are_shadowed(has_cuda):
    """In a street canyon, ray tracing must produce *some* NaN (shadow) cells."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    cm = compute_coverage(CANYON, (-25.0, 0.1, 25.0), max_depth=1)
    nan_count = int(np.isnan(cm.rss_db).sum())
    assert nan_count > 0, "expected at least one shadowed cell at max_depth=1"
    finite_count = int(np.isfinite(cm.rss_db).sum())
    assert finite_count > 0, "expected at least one illuminated cell"
