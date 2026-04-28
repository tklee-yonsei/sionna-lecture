"""Tests for ``src.phy.chains``.

Each test that actually runs Sionna is marked ``gpu`` and skipped on hosts
without CUDA. The validation-only test (rejects unknown modulation) runs
unconditionally so the suite still catches mistakes on a CPU-only checkout.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.phy.chains import SUPPORTED_MODULATIONS, simulate_awgn


def test_simulate_awgn_rejects_unknown_modulation():
    with pytest.raises(ValueError, match="unsupported modulation"):
        simulate_awgn("8PSK", ebno_db=0.0, num_bits=100)


@pytest.mark.gpu
@pytest.mark.parametrize("modulation", list(SUPPORTED_MODULATIONS))
def test_simulate_awgn_returns_a_well_formed_result(modulation, has_cuda):
    if not has_cuda:
        pytest.skip("CUDA required")
    res = simulate_awgn(modulation, ebno_db=10.0, num_bits=10_000, seed=0)

    assert res.modulation == modulation
    assert 0.0 <= res.ber <= 0.5, f"BER out of range: {res.ber}"
    assert res.num_bits > 0
    assert res.rx_symbols.dtype.kind == "c"
    assert res.tx_symbols.shape == res.rx_symbols.shape
    assert res.rx_symbols.ndim == 1


@pytest.mark.gpu
def test_simulate_awgn_high_snr_drives_ber_to_zero(has_cuda):
    """20 dB Eb/N0 on QPSK ⇒ theoretical BER ≪ 1e-6, observed ~0."""
    if not has_cuda:
        pytest.skip("CUDA required")
    res = simulate_awgn("QPSK", ebno_db=20.0, num_bits=200_000, seed=0)
    assert res.ber < 1e-3


@pytest.mark.gpu
def test_simulate_awgn_low_snr_keeps_ber_high(has_cuda):
    """At -10 dB Eb/N0, QPSK BER trends toward 0.5 (random guessing)."""
    if not has_cuda:
        pytest.skip("CUDA required")
    res = simulate_awgn("QPSK", ebno_db=-10.0, num_bits=20_000, seed=0)
    assert 0.2 < res.ber <= 0.5


@pytest.mark.gpu
def test_simulate_awgn_higher_order_qam_has_higher_ber_at_fixed_ebno(has_cuda):
    """At a moderate Eb/N0, 64QAM > 16QAM > QPSK BER (denser constellation)."""
    if not has_cuda:
        pytest.skip("CUDA required")
    eb = 8.0
    qpsk = simulate_awgn("QPSK", eb, 50_000, seed=1).ber
    qam16 = simulate_awgn("16QAM", eb, 50_000, seed=1).ber
    qam64 = simulate_awgn("64QAM", eb, 50_000, seed=1).ber
    assert qpsk <= qam16 <= qam64, (qpsk, qam16, qam64)


@pytest.mark.gpu
def test_simulate_awgn_seed_makes_runs_reproducible(has_cuda):
    if not has_cuda:
        pytest.skip("CUDA required")
    a = simulate_awgn("QPSK", ebno_db=4.0, num_bits=10_000, seed=42)
    b = simulate_awgn("QPSK", ebno_db=4.0, num_bits=10_000, seed=42)
    assert a.ber == b.ber
    assert np.array_equal(a.rx_symbols, b.rx_symbols)
