"""Tests for ``src.rt.scenes`` — multi-Tx/Rx path tracing on bundled scenes."""

from __future__ import annotations

import numpy as np
import pytest

from src.rt.scenes import (
    AVAILABLE_SCENES,
    LinkPaths,
    PathTraceResult,
    trace_paths,
)


CANYON = "simple_street_canyon"
TX = (-25.0, 0.1, 25.0)
RX = (25.0, 0.1, 1.5)


# ---------- input validation -----------------------------------------------

def test_unknown_scene_name_raises():
    with pytest.raises(ValueError, match="unknown scene"):
        trace_paths("atlantis", [(0, 0, 1.5)], [(10, 0, 1.5)], max_depth=1)


def test_zero_max_depth_rejected():
    with pytest.raises(ValueError, match="max_depth"):
        trace_paths(CANYON, [TX], [RX], max_depth=0)


def test_empty_tx_or_rx_list_rejected():
    with pytest.raises(ValueError, match="tx_positions"):
        trace_paths(CANYON, [], [RX], max_depth=1)
    with pytest.raises(ValueError, match="rx_positions"):
        trace_paths(CANYON, [TX], [], max_depth=1)


def test_available_scenes_lists_simple_canyon():
    assert CANYON in AVAILABLE_SCENES


# ---------- single Tx, single Rx (the SISO baseline) -----------------------

@pytest.mark.gpu
def test_siso_returns_one_link_with_well_formed_paths(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    res = trace_paths(CANYON, [TX], [RX], max_depth=3)

    assert isinstance(res, PathTraceResult)
    assert res.num_tx == 1 and res.num_rx == 1 and res.num_links == 1

    link = res.links[0]
    assert isinstance(link, LinkPaths)
    assert link.tx_index == 0 and link.rx_index == 0
    assert link.tx_position == pytest.approx(TX)
    assert link.rx_position == pytest.approx(RX)

    assert link.num_paths > 0
    assert link.cir_amplitudes.shape == (link.num_paths,)
    assert link.cir_delays_s.shape == (link.num_paths,)
    assert link.cir_amplitudes.dtype.kind == "c"
    assert (link.cir_delays_s >= 0.0).all()
    assert link.polylines.shape == (link.num_paths, 3 + 2, 3)
    assert (link.polyline_valid_lengths >= 2).all()
    assert (link.polyline_valid_lengths <= 5).all()


@pytest.mark.gpu
def test_siso_los_has_smallest_delay_and_largest_power(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    link = trace_paths(CANYON, [TX], [RX], max_depth=2).links[0]
    los_idx = int(np.argmin(link.cir_delays_s))
    strongest_idx = int(np.argmax(link.cir_powers))
    assert los_idx == strongest_idx


@pytest.mark.gpu
def test_siso_los_polyline_is_exactly_tx_then_rx(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    link = trace_paths(CANYON, [TX], [RX], max_depth=3).links[0]
    los_idx = int(np.argmin(link.cir_delays_s))
    assert int(link.polyline_valid_lengths[los_idx]) == 2
    np.testing.assert_allclose(link.polylines[los_idx, 0], TX, atol=1e-3)
    np.testing.assert_allclose(link.polylines[los_idx, 1], RX, atol=1e-3)


@pytest.mark.gpu
def test_siso_higher_max_depth_finds_more_paths(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    p1 = trace_paths(CANYON, [TX], [RX], max_depth=1).links[0]
    p3 = trace_paths(CANYON, [TX], [RX], max_depth=3).links[0]
    assert p3.num_paths >= p1.num_paths


# ---------- regression for the polyline-vertex bug -------------------------

@pytest.mark.gpu
def test_polyline_lengths_match_solver_interaction_truth(has_cuda):
    """Each polyline's bounce count must equal Sionna's reported interactions
    count. Regression for the 'vertex slot leak' bug fixed in 14ffa1c."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    from sionna.rt import (
        PathSolver, PlanarArray, Receiver, Transmitter, load_scene,
        scene as scene_mod,
    )
    scn = load_scene(scene_mod.simple_street_canyon)
    scn.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scn.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scn.add(Transmitter("tx_0", position=list(TX)))
    scn.add(Receiver("rx_0", position=list(RX)))
    paths = PathSolver()(scn, max_depth=3)
    truth = (np.asarray(paths.interactions)[:, 0, 0, :] != 0).sum(axis=0)

    link = trace_paths(CANYON, [TX], [RX], max_depth=3).links[0]
    bounces = link.polyline_valid_lengths - 2
    # Sionna's per-path ordering can drift between solver runs, so compare
    # the sorted multisets — the bug we're catching (stale vertex slots
    # leaking in as fake bounces) bumps the overall counts, which a sorted
    # comparison still catches.
    np.testing.assert_array_equal(np.sort(bounces), np.sort(truth[: link.num_paths]))


# ---------- multi-Tx / multi-Rx -------------------------------------------

@pytest.mark.gpu
def test_two_rx_yields_two_links_with_correct_endpoints(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    rx_a = (25.0, 0.1, 1.5)
    rx_b = (-15.0, 30.0, 1.5)
    res = trace_paths(CANYON, [TX], [rx_a, rx_b], max_depth=3)
    assert res.num_tx == 1 and res.num_rx == 2 and res.num_links == 2

    link_a = res.link(rx_index=0, tx_index=0)
    link_b = res.link(rx_index=1, tx_index=0)
    assert link_a.rx_position == pytest.approx(rx_a)
    assert link_b.rx_position == pytest.approx(rx_b)
    # Each LOS polyline ends at its Rx, not at the other one
    if link_a.num_paths:
        np.testing.assert_allclose(link_a.polylines[0, link_a.polyline_valid_lengths[0] - 1], rx_a, atol=1e-3)
    if link_b.num_paths:
        np.testing.assert_allclose(link_b.polylines[0, link_b.polyline_valid_lengths[0] - 1], rx_b, atol=1e-3)


@pytest.mark.gpu
def test_two_tx_two_rx_yields_four_links(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    txs = [(-25.0, 0.1, 25.0), (25.0, 0.1, 25.0)]
    rxs = [(0.0, 0.1, 1.5), (-10.0, 30.0, 1.5)]
    res = trace_paths(CANYON, txs, rxs, max_depth=2)
    assert res.num_links == 4
    seen = {(link.rx_index, link.tx_index) for link in res.links}
    assert seen == {(r, t) for r in range(2) for t in range(2)}


@pytest.mark.gpu
def test_multi_link_total_path_count_aggregates_correctly(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    res = trace_paths(
        CANYON, [TX, (15.0, 0.1, 25.0)], [RX, (-15.0, 0.1, 1.5)], max_depth=2,
    )
    assert res.num_paths == sum(l.num_paths for l in res.links)
    assert res.num_paths > 0


# ---------- object overrides ----------------------------------------------

@pytest.mark.gpu
def test_list_scene_objects_returns_named_positions(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    from src.rt.scenes import list_scene_objects
    objs = list_scene_objects(CANYON)
    assert len(objs) >= 2
    names = [n for n, _ in objs]
    assert "floor" in names
    for name, pos in objs:
        assert isinstance(name, str)
        assert len(pos) == 3 and all(isinstance(c, float) for c in pos)


@pytest.mark.gpu
def test_object_override_propagates_into_path_tracing(has_cuda):
    """Moving a big scatterer directly between Tx and Rx must change the
    total received power — sanity that the override reaches the solver's
    BVH (sionna's position setter calls ``scene_geometry_updated()``).
    """
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    base = trace_paths(CANYON, [TX], [RX], max_depth=3).links[0]
    # Drop building_6 right onto the Tx-Rx line of sight.
    blocked = trace_paths(
        CANYON, [TX], [RX], max_depth=3,
        object_overrides={"building_6": (0.0, 0.1, 13.0)},
    ).links[0]
    base_total = float(base.cir_powers.sum())
    blocked_total = float(blocked.cir_powers.sum())
    assert base_total > 0 and blocked_total >= 0
    assert not np.isclose(base_total, blocked_total, rtol=1e-3), (
        f"override didn't reach the solver: {base_total} vs {blocked_total}"
    )


@pytest.mark.gpu
def test_unknown_override_target_raises(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    with pytest.raises(ValueError, match="not in scene"):
        trace_paths(CANYON, [TX], [RX],
                    object_overrides={"phantom_object": (0, 0, 0)})


@pytest.mark.gpu
def test_override_works_on_anonymous_shape_via_vp_key_match(has_cuda):
    """Sionna 2.0.1's built-in setter is broken for ``no-name-N`` shapes;
    the in-house vertex-buffer-match override path makes them movable.
    Drop the canyon's car mesh onto the LOS line and the link's total
    received power should change vs. the baseline."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    cars_scene = "simple_street_canyon_with_cars"
    base_tx = (-25.0, 0.1, 25.0)
    base_rx = (25.0, 0.1, 1.5)

    base = trace_paths(cars_scene, [base_tx], [base_rx], max_depth=3).links[0]

    # The low scatterer in this scene is the only object with z_max < 5 m.
    from src.rt.geometry import movable_objects
    target_name, _ = movable_objects(cars_scene)[0]

    moved = trace_paths(
        cars_scene, [base_tx], [base_rx], max_depth=3,
        object_overrides={target_name: (0.0, 0.1, 13.0)},  # parked on LOS
    ).links[0]

    base_total = float(base.cir_powers.sum())
    moved_total = float(moved.cir_powers.sum())
    assert base_total > 0 and moved_total >= 0
    rel_diff = abs(base_total - moved_total) / max(base_total, moved_total)
    assert rel_diff > 0.05, (
        f"override on anonymous shape didn't reach the solver: "
        f"{base_total} vs {moved_total} (rel diff {rel_diff:.2%})"
    )


