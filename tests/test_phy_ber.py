"""Tests for the BER vs Eb/N0 sweep helper."""

from __future__ import annotations

import numpy as np
import pytest

from src.phy.ber import ber_vs_ebno


@pytest.mark.gpu
def test_sweep_shapes_match(has_cuda):
    if not has_cuda:
        pytest.skip("CUDA required")
    res = ber_vs_ebno("QPSK", 0.0, 10.0, num_points=6, bits_per_point=10_000)
    assert res.ebno_db.shape == res.ber.shape == (6,)
    assert res.modulation == "QPSK"


@pytest.mark.gpu
def test_sweep_is_mostly_decreasing(has_cuda):
    """At any pair of Eb/N0 points, BER must not increase by more than a small
    margin — Monte Carlo noise can flip very low BERs but not by much."""
    if not has_cuda:
        pytest.skip("CUDA required")
    res = ber_vs_ebno("QPSK", -2.0, 12.0, num_points=8, bits_per_point=20_000)
    diffs = np.diff(res.ber)
    assert (diffs <= 0.005).all(), f"BER curve not monotone: diffs={diffs}"


@pytest.mark.gpu
def test_sweep_endpoints_bracket_qpsk_waterfall(has_cuda):
    """-2 dB QPSK is well into the wall, +12 dB is well into the floor."""
    if not has_cuda:
        pytest.skip("CUDA required")
    res = ber_vs_ebno("QPSK", -2.0, 12.0, num_points=5, bits_per_point=50_000)
    assert res.ber[0] > 0.05, f"BER at -2 dB should be > 5%, got {res.ber[0]}"
    assert res.ber[-1] < 1e-3, f"BER at 12 dB should be < 1e-3, got {res.ber[-1]}"


@pytest.mark.gpu
def test_higher_order_qam_curves_lie_above_qpsk(has_cuda):
    """At any Eb/N0 in the waterfall, 64QAM BER >= 16QAM BER >= QPSK BER."""
    if not has_cuda:
        pytest.skip("CUDA required")
    eb = np.linspace(2.0, 10.0, 5)
    qpsk = ber_vs_ebno("QPSK", 2.0, 10.0, 5, bits_per_point=20_000).ber
    qam16 = ber_vs_ebno("16QAM", 2.0, 10.0, 5, bits_per_point=20_000).ber
    qam64 = ber_vs_ebno("64QAM", 2.0, 10.0, 5, bits_per_point=20_000).ber
    assert (qpsk <= qam16).all(), (qpsk, qam16)
    assert (qam16 <= qam64).all(), (qam16, qam64)


# ---------- channel kwarg --------------------------------------------------

@pytest.mark.gpu
def test_sweep_records_channel_choice(has_cuda):
    if not has_cuda:
        pytest.skip("CUDA required")
    res = ber_vs_ebno("QPSK", 0.0, 10.0, 4, bits_per_point=10_000, channel="rayleigh-flat")
    assert res.channel == "rayleigh-flat"
    assert res.ber.shape == res.ebno_db.shape == (4,)


@pytest.mark.gpu
def test_rayleigh_sweep_lies_uniformly_above_awgn_in_waterfall(has_cuda):
    """At every Eb/N0 in the waterfall, Rayleigh BER > AWGN BER."""
    if not has_cuda:
        pytest.skip("CUDA required")
    awgn = ber_vs_ebno("QPSK", 4.0, 12.0, 5, bits_per_point=50_000, channel="awgn").ber
    rayl = ber_vs_ebno("QPSK", 4.0, 12.0, 5, bits_per_point=50_000, channel="rayleigh-flat").ber
    assert (rayl > awgn).all(), list(zip(awgn, rayl))
