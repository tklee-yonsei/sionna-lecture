"""Tests for ``src.viz.channel_response``."""

from __future__ import annotations

import numpy as np
import pytest

from src.viz.channel_response import EXAMPLE_CIRS, frequency_response


def test_single_tap_response_is_flat():
    res = frequency_response([0.7 + 0.4j], [0], num_freq=64)
    expected = 0.7 + 0.4j
    np.testing.assert_allclose(res.H, np.full_like(res.H, expected), atol=1e-12)


def test_delta_cir_response_is_one_everywhere():
    res = frequency_response([1.0 + 0j], [0], num_freq=128)
    np.testing.assert_allclose(np.abs(res.H), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.angle(res.H), 0.0, atol=1e-12)


def test_two_tap_unit_taps_have_cosine_magnitude_pattern():
    """h = [1, 1] at delays [0, 4] gives |H(f)| = 2|cos(4π f)|."""
    res = frequency_response([1.0 + 0j, 1.0 + 0j], [0, 4], num_freq=256)
    expected = 2.0 * np.abs(np.cos(4.0 * np.pi * res.freqs_normalized))
    np.testing.assert_allclose(np.abs(res.H), expected, atol=1e-10)


def test_dc_value_equals_sum_of_taps():
    """H(0) = Σ h_l independent of delays."""
    taps = [1.0 + 0j, 0.6 - 0.3j, 0.2 + 0.1j]
    delays = [0, 3, 7]
    res = frequency_response(taps, delays, num_freq=512)
    dc_idx = int(np.argmin(np.abs(res.freqs_normalized)))
    expected = sum(taps)
    assert res.H[dc_idx] == pytest.approx(expected, rel=0, abs=1e-10)


def test_response_is_linear_in_taps():
    """frequency_response is a linear functional of taps."""
    taps_a = [1.0 + 0j, 0.5 + 0j]
    taps_b = [0.3 - 0.2j, 0.1 + 0.4j]
    delays = [0, 6]
    A = frequency_response(taps_a, delays, num_freq=64).H
    B = frequency_response(taps_b, delays, num_freq=64).H
    sum_taps = [a + b for a, b in zip(taps_a, taps_b)]
    AB = frequency_response(sum_taps, delays, num_freq=64).H
    np.testing.assert_allclose(AB, A + B, atol=1e-12)


def test_shape_and_grid():
    res = frequency_response([1.0 + 0j, 0.5 + 0j], [0, 3], num_freq=33)
    assert res.H.shape == (33,)
    assert res.freqs_normalized.shape == (33,)
    assert res.freqs_normalized[0] == pytest.approx(-0.5)
    assert res.freqs_normalized[-1] < 0.5  # endpoint=False


@pytest.mark.parametrize("name", list(EXAMPLE_CIRS))
def test_every_example_cir_is_well_formed(name):
    taps, delays = EXAMPLE_CIRS[name]
    res = frequency_response(taps, delays, num_freq=128)
    assert res.H.shape == (128,)
    assert np.isfinite(res.H).all()


def test_validates_mismatched_taps_and_delays():
    with pytest.raises(ValueError, match="same length"):
        frequency_response([1.0, 0.5], [0], num_freq=32)


def test_validates_empty_taps():
    with pytest.raises(ValueError, match="at least one tap"):
        frequency_response([], [], num_freq=32)


def test_validates_negative_delay():
    with pytest.raises(ValueError, match="non-negative"):
        frequency_response([1.0, 0.5], [0, -1], num_freq=32)


def test_validates_num_freq():
    with pytest.raises(ValueError, match="num_freq"):
        frequency_response([1.0], [0], num_freq=1)
