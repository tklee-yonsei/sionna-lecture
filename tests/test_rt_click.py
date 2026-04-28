"""Tests for ``src.rt.click`` — the pure click-reducer behind 'click on the
coverage map to place Tx/Rx'.

Streamlit-free, so these run on any host (no ``gpu`` mark).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.rt.click import update_for_click


def _state(points):
    return SimpleNamespace(selection=SimpleNamespace(points=points))


# ---------- happy path -----------------------------------------------------

def test_fresh_click_to_tx0_returns_tx0_session_updates():
    pt = {"curve_number": 0, "point_number": 17, "x": 12.5, "y": -3.0}
    out = update_for_click(_state([pt]), target="Tx 0", last_sig=None)
    assert out["rt_tx_0_x"] == pytest.approx(12.5)
    assert out["rt_tx_0_y"] == pytest.approx(-3.0)
    assert "rt_rx_0_x" not in out
    assert out["_rt_last_click_sig"] == (0, 17, 12.5, -3.0)


def test_fresh_click_to_tx1_routes_to_tx1_keys():
    pt = {"curve_number": 0, "point_number": 4, "x": 7.0, "y": 8.0}
    out = update_for_click(_state([pt]), target="Tx 1", last_sig=None)
    assert "rt_tx_1_x" in out and out["rt_tx_1_x"] == 7.0
    assert "rt_tx_0_x" not in out


def test_fresh_click_to_rx2_routes_to_rx2_keys():
    pt = {"curve_number": 0, "point_number": 3, "x": -1.0, "y": 5.0}
    out = update_for_click(_state([pt]), target="Rx 2", last_sig=None)
    assert out["rt_rx_2_x"] == -1.0
    assert out["rt_rx_2_y"] == 5.0


# ---------- nothing to do --------------------------------------------------

def test_no_selection_state_returns_empty():
    assert update_for_click(None, target="Tx 0") == {}


def test_empty_points_list_returns_empty():
    assert update_for_click(_state([]), target="Tx 0") == {}


def test_repeated_click_with_matching_signature_is_skipped():
    pt = {"curve_number": 0, "point_number": 17, "x": 12.5, "y": -3.0}
    sig = (0, 17, 12.5, -3.0)
    assert update_for_click(_state([pt]), target="Tx 0", last_sig=sig) == {}


def test_click_on_marker_trace_is_ignored():
    pt = {"curve_number": 1, "point_number": 0, "x": 0.0, "y": 0.0}
    assert update_for_click(_state([pt]), target="Tx 0") == {}


# ---------- target parsing ------------------------------------------------

@pytest.mark.parametrize("bad_target", [
    "tx 0",          # lowercase Tx
    "Tx",            # missing index
    "Tx zero",       # non-numeric index
    "Bob 0",         # unknown kind
    "Tx -1",         # negative index
    "",
    None,
    42,
])
def test_unparseable_target_returns_empty(bad_target):
    pt = {"curve_number": 0, "point_number": 0, "x": 1.0, "y": 1.0}
    assert update_for_click(_state([pt]), target=bad_target) == {}


@pytest.mark.parametrize("bad", [{"curve_number": 0, "point_number": 0, "x": "n/a", "y": 0.0},
                                  {"curve_number": 0, "point_number": 0, "y": 0.0}])
def test_malformed_point_returns_empty(bad):
    assert update_for_click(_state([bad]), target="Tx 0") == {}


def test_signature_uses_rounded_coordinates():
    pt = {"curve_number": 0, "point_number": 1, "x": 1.123456789, "y": 2.987654321}
    out = update_for_click(_state([pt]), target="Tx 0")
    assert out["_rt_last_click_sig"] == (0, 1, 1.1235, 2.9877)
