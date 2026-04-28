"""Tests for ``src.rt.coverage``."""

from __future__ import annotations

import numpy as np
import pytest

from src.rt.coverage import CoverageMap, compute_coverage


CANYON = "simple_street_canyon"
TX = (-25.0, 0.1, 25.0)


def test_invalid_depth_rejected():
    with pytest.raises(ValueError, match="max_depth"):
        compute_coverage(CANYON, [TX], max_depth=0)


@pytest.mark.parametrize("cs", [(0.0, 1.0), (1.0, -2.0)])
def test_invalid_cell_size_rejected(cs):
    with pytest.raises(ValueError, match="cell_size_m"):
        compute_coverage(CANYON, [TX], cell_size_m=cs)


def test_empty_tx_list_rejected():
    with pytest.raises(ValueError, match="tx_positions"):
        compute_coverage(CANYON, [], max_depth=1)


# ---------- single Tx -----------------------------------------------------

@pytest.mark.gpu
def test_single_tx_coverage_map_shape_and_extent(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    cm = compute_coverage(CANYON, [TX], max_depth=2, cell_size_m=(1.0, 1.0))

    assert isinstance(cm, CoverageMap)
    assert cm.num_tx == 1
    assert cm.rss_db_per_tx.shape[0] == 1
    H, W = cm.shape
    assert H > 10 and W > 10

    x_min, x_max, y_min, y_max = cm.extent
    assert x_max - x_min == pytest.approx(W * cm.cell_size_m[0], abs=2.0)
    assert y_max - y_min == pytest.approx(H * cm.cell_size_m[1], abs=2.0)


@pytest.mark.gpu
def test_single_tx_aggregate_equals_the_only_tx_layer(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    cm = compute_coverage(CANYON, [TX], max_depth=2)
    np.testing.assert_array_equal(cm.aggregate_db, cm.rss_db_per_tx[0],
                                  err_msg="single-Tx aggregate must equal layer 0")


@pytest.mark.gpu
def test_single_tx_coverage_has_finite_signal_near_tx(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    cm = compute_coverage(CANYON, [TX], max_depth=2)

    x_min, _, y_min, _ = cm.extent
    H, W = cm.shape
    col = int((TX[0] - x_min) / cm.cell_size_m[0])
    row = int((TX[1] - y_min) / cm.cell_size_m[1])
    if 0 <= row < H and 0 <= col < W:
        r0, r1 = max(row - 2, 0), min(row + 3, H)
        c0, c1 = max(col - 2, 0), min(col + 3, W)
        neighborhood = cm.rss_db_per_tx[0, r0:r1, c0:c1]
        assert np.isfinite(neighborhood).any()


# ---------- multi-Tx -------------------------------------------------------

@pytest.mark.gpu
def test_two_tx_coverage_returns_two_layers(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    txs = [(-30.0, 0.1, 25.0), (30.0, 0.1, 25.0)]
    cm = compute_coverage(CANYON, txs, max_depth=2)
    assert cm.num_tx == 2
    assert cm.rss_db_per_tx.shape[0] == 2
    assert cm.tx_positions == [pytest.approx(t) for t in txs]


@pytest.mark.gpu
def test_aggregate_dominates_each_tx_layer(has_cuda):
    """Best-server aggregate is the per-cell max ⇒ >= any individual Tx layer."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    txs = [(-30.0, 0.1, 25.0), (30.0, 0.1, 25.0)]
    cm = compute_coverage(CANYON, txs, max_depth=2)
    agg = cm.aggregate_db
    for layer in cm.rss_db_per_tx:
        finite_both = np.isfinite(agg) & np.isfinite(layer)
        assert (agg[finite_both] >= layer[finite_both] - 1e-6).all()


@pytest.mark.gpu
def test_best_server_index_picks_the_strongest_tx_per_cell(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    txs = [(-30.0, 0.1, 25.0), (30.0, 0.1, 25.0)]
    cm = compute_coverage(CANYON, txs, max_depth=2)
    bs = cm.best_server_index
    # Cells with at least one finite layer must point at the bigger one.
    finite_any = np.isfinite(cm.rss_db_per_tx).any(axis=0)
    masked = np.where(np.isfinite(cm.rss_db_per_tx), cm.rss_db_per_tx, -np.inf)
    expected = np.argmax(masked, axis=0)
    assert (bs[finite_any] == expected[finite_any]).all()
    # Cells where every Tx is shadowed are -1
    all_nan = ~finite_any
    assert (bs[all_nan] == -1).all()


@pytest.mark.gpu
def test_two_tx_at_different_locations_have_different_layers(has_cuda):
    """Sanity: two Tx far apart shouldn't yield identical RSS layers."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    txs = [(-40.0, 0.1, 25.0), (40.0, 0.1, 25.0)]
    cm = compute_coverage(CANYON, txs, max_depth=2)
    diff = np.where(
        np.isfinite(cm.rss_db_per_tx[0]) & np.isfinite(cm.rss_db_per_tx[1]),
        np.abs(cm.rss_db_per_tx[0] - cm.rss_db_per_tx[1]),
        0.0,
    )
    assert diff.max() > 5.0, "the two Tx layers look suspiciously identical"
