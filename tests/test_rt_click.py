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

def test_fresh_tx_click_returns_tx_session_updates():
    pt = {"curve_number": 0, "point_number": 17, "x": 12.5, "y": -3.0}
    out = update_for_click(_state([pt]), target="Tx", last_sig=None)
    assert out["rt_tx_x"] == pytest.approx(12.5)
    assert out["rt_tx_y"] == pytest.approx(-3.0)
    assert "rt_rx_x" not in out and "rt_rx_y" not in out
    # Signature returned so caller can stash it
    assert out["_rt_last_click_sig"] == (0, 17, 12.5, -3.0)


def test_fresh_rx_click_routes_to_rx_keys():
    pt = {"curve_number": 0, "point_number": 4, "x": 7.0, "y": 8.0}
    out = update_for_click(_state([pt]), target="Rx", last_sig=None)
    assert out["rt_rx_x"] == 7.0
    assert out["rt_rx_y"] == 8.0
    assert "rt_tx_x" not in out


# ---------- nothing to do --------------------------------------------------

def test_no_selection_state_returns_empty():
    assert update_for_click(None, target="Tx") == {}


def test_empty_points_list_returns_empty():
    assert update_for_click(_state([]), target="Tx") == {}


def test_repeated_click_with_matching_signature_is_skipped():
    pt = {"curve_number": 0, "point_number": 17, "x": 12.5, "y": -3.0}
    sig = (0, 17, 12.5, -3.0)
    assert update_for_click(_state([pt]), target="Tx", last_sig=sig) == {}


def test_click_on_marker_trace_is_ignored():
    """Tx-star or Rx-square clicks are on curve_number != 0 and must not move anything."""
    pt = {"curve_number": 1, "point_number": 0, "x": 0.0, "y": 0.0}
    assert update_for_click(_state([pt]), target="Tx") == {}


# ---------- defensive ------------------------------------------------------

def test_unknown_target_returns_empty():
    pt = {"curve_number": 0, "point_number": 0, "x": 1.0, "y": 1.0}
    assert update_for_click(_state([pt]), target="Bob") == {}


@pytest.mark.parametrize("bad", [{"curve_number": 0, "point_number": 0, "x": "n/a", "y": 0.0},
                                  {"curve_number": 0, "point_number": 0, "y": 0.0}])
def test_malformed_point_returns_empty(bad):
    assert update_for_click(_state([bad]), target="Tx") == {}


def test_signature_uses_rounded_coordinates():
    """Floating-point rounding to 4 dp keeps the signature stable across reruns."""
    pt = {"curve_number": 0, "point_number": 1, "x": 1.123456789, "y": 2.987654321}
    out = update_for_click(_state([pt]), target="Tx")
    sig = out["_rt_last_click_sig"]
    assert sig == (0, 1, 1.1235, 2.9877)
