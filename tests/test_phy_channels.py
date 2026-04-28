"""Tests for the channel selection in :mod:`src.phy.chains`."""

from __future__ import annotations

import numpy as np
import pytest

from src.phy.channels import AVAILABLE_CHANNELS
from src.phy.chains import simulate_link


# ---------- input validation ----------------------------------------------

def test_simulate_link_rejects_unknown_channel():
    with pytest.raises(ValueError, match="unsupported channel"):
        simulate_link("QPSK", 10.0, num_bits=100, channel="cdl-z")


# ---------- Rayleigh ground truth -----------------------------------------

def _theoretical_qpsk_rayleigh_ber(ebno_db: float) -> float:
    """SISO Rayleigh BER for Gray-coded QPSK with optimal demapping."""
    g = 10.0 ** (ebno_db / 10.0)
    return 0.5 * (1.0 - np.sqrt(g / (1.0 + g)))


@pytest.mark.gpu
@pytest.mark.parametrize("ebno_db", [0.0, 5.0, 10.0, 15.0])
def test_rayleigh_ber_matches_theory(ebno_db, has_cuda):
    if not has_cuda:
        pytest.skip("CUDA required")
    res = simulate_link("QPSK", ebno_db, num_bits=200_000, channel="rayleigh-flat", seed=0)
    expected = _theoretical_qpsk_rayleigh_ber(ebno_db)
    # 200k symbols → empirical BER within ~10% relative of theory in the waterfall
    assert res.ber == pytest.approx(expected, rel=0.15, abs=1e-4), (
        f"ebno={ebno_db} dB: empirical {res.ber:.4e} vs theory {expected:.4e}"
    )


# ---------- AWGN vs Rayleigh ordering -------------------------------------

@pytest.mark.gpu
def test_rayleigh_ber_is_much_worse_than_awgn_at_high_snr(has_cuda):
    """At Eb/N0 = 12 dB, AWGN QPSK BER ~ 1e-9 while Rayleigh ~ 5e-3."""
    if not has_cuda:
        pytest.skip("CUDA required")
    eb = 12.0
    awgn = simulate_link("QPSK", eb, 200_000, channel="awgn", seed=0).ber
    rayl = simulate_link("QPSK", eb, 200_000, channel="rayleigh-flat", seed=0).ber
    assert rayl > 100 * max(awgn, 1e-9), f"awgn={awgn}  rayleigh={rayl}"


@pytest.mark.gpu
def test_rayleigh_ber_decays_slower_than_awgn(has_cuda):
    """Slope on log-log: Rayleigh ~ 1/SNR (slope -1), AWGN ~ exp(-SNR) (much steeper).

    Concretely, going from Eb/N0 = 5 → 15 dB (10× SNR), Rayleigh BER drops
    by ~10×, while AWGN drops by orders of magnitude.
    """
    if not has_cuda:
        pytest.skip("CUDA required")
    rayl_low = simulate_link("QPSK", 5.0, 200_000, channel="rayleigh-flat", seed=0).ber
    rayl_high = simulate_link("QPSK", 15.0, 200_000, channel="rayleigh-flat", seed=0).ber
    awgn_low = simulate_link("QPSK", 5.0, 200_000, channel="awgn", seed=0).ber
    awgn_high = simulate_link("QPSK", 15.0, 200_000, channel="awgn", seed=0).ber

    rayl_drop = rayl_low / max(rayl_high, 1e-9)
    awgn_drop = awgn_low / max(awgn_high, 1e-9)

    # Rayleigh drops by ~10× (1 decade); AWGN drops by orders of magnitude (>1e3×)
    assert 5 < rayl_drop < 25, f"unexpected Rayleigh drop ratio: {rayl_drop}"
    assert awgn_drop > 100 * rayl_drop, (awgn_drop, rayl_drop)


# ---------- LinkResult plumbing -------------------------------------------

@pytest.mark.gpu
def test_rayleigh_link_result_records_channel(has_cuda):
    if not has_cuda:
        pytest.skip("CUDA required")
    res = simulate_link("QPSK", 8.0, 5_000, channel="rayleigh-flat", seed=0)
    assert res.channel == "rayleigh-flat"
    assert res.modulation == "QPSK"
    assert res.rx_symbols.shape == res.tx_symbols.shape


@pytest.mark.gpu
def test_rayleigh_rx_symbols_are_smeared_relative_to_awgn(has_cuda):
    """Visual sanity: pre-equalization Rayleigh rx symbols spread over a
    much wider amplitude range than AWGN (because |h| varies)."""
    if not has_cuda:
        pytest.skip("CUDA required")
    awgn = simulate_link("QPSK", 20.0, 50_000, channel="awgn", seed=0)
    rayl = simulate_link("QPSK", 20.0, 50_000, channel="rayleigh-flat", seed=0)

    awgn_radius_std = np.abs(awgn.rx_symbols).std()
    rayl_radius_std = np.abs(rayl.rx_symbols).std()
    assert rayl_radius_std > 5 * awgn_radius_std, (rayl_radius_std, awgn_radius_std)


def test_available_channels_is_a_tuple_of_known_names():
    assert "awgn" in AVAILABLE_CHANNELS
    assert "rayleigh-flat" in AVAILABLE_CHANNELS
    assert isinstance(AVAILABLE_CHANNELS, tuple)
