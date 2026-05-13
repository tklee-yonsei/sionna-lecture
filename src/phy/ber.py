"""BER vs Eb/N0 sweep — drives the classic waterfall plot in session 3."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.phy.chains import simulate_link


@dataclass(frozen=True)
class BerSweepResult:
    """Parallel arrays for plotting a BER curve."""

    modulation: str
    channel: str
    coding: str
    ebno_db: np.ndarray
    ber: np.ndarray


def ber_vs_ebno(
    modulation: str,
    ebno_db_min: float = -2.0,
    ebno_db_max: float = 14.0,
    num_points: int = 9,
    bits_per_point: int = 200_000,
    *,
    channel: str = "awgn",
    coding: str = "none",
    seed: int = 0,
) -> BerSweepResult:
    """Sweep Eb/N0 for ``modulation`` over ``channel`` and return parallel arrays.

    Args:
        modulation: passed through to :func:`simulate_link`.
        ebno_db_min, ebno_db_max, num_points: linspace over Eb/N0.
        bits_per_point: bits transmitted per Eb/N0 step. Tradeoff between
            sweep latency and BER floor visibility.
        channel: one of :data:`~src.phy.channels.AVAILABLE_CHANNELS`.
        coding: ``"none"`` or ``"ldpc"`` (R=1/2 5G NR LDPC).
        seed: reproducible bits across Eb/N0 points so the curve is smooth.
    """
    ebno = np.linspace(ebno_db_min, ebno_db_max, num_points)
    ber = np.empty_like(ebno)
    for i, val in enumerate(ebno):
        result = simulate_link(
            modulation,
            ebno_db=float(val),
            num_bits=bits_per_point,
            channel=channel,
            coding=coding,
            seed=seed,
        )
        ber[i] = result.ber
    return BerSweepResult(
        modulation=modulation, channel=channel, coding=coding,
        ebno_db=ebno, ber=ber,
    )
