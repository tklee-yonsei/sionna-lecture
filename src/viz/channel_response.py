"""Channel impulse response → frequency response.

Discrete CIR with sample-spaced (or sample-index) tap delays. The DTFT is
evaluated on a uniform normalized-frequency grid in ``[-0.5, 0.5)``, which
is what every textbook plot of ``|H(f)|`` uses.

The example CIRs below are hand-picked to make the lecture demo's lesson
visible: 'single-tap is flat', '2-tap notches at certain frequencies',
'5-tap urban canyon has the wiggly multipath profile you've seen before'.
Real CIRs from Sionna RT / TDL come in feature/channel-models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


EXAMPLE_CIRS: dict[str, tuple[list[complex], list[int]]] = {
    "single tap (flat)": ([1.0 + 0j], [0]),
    "two tap (notch)": ([1.0 + 0j, 1.0 + 0j], [0, 4]),
    "indoor (3 tap)": ([1.0 + 0j, 0.6 + 0j, 0.3 + 0j], [0, 2, 5]),
    "urban canyon (5 tap)": (
        [1.0 + 0j, 0.5j, 0.4 - 0.2j, 0.2 + 0.1j, 0.15 + 0j],
        [0, 3, 8, 12, 18],
    ),
}


@dataclass(frozen=True)
class ChannelResponse:
    """Discrete CIR alongside its DTFT on a uniform freq grid."""

    cir_taps: np.ndarray          # complex128, shape (L,)
    cir_delays_samples: np.ndarray  # int64, shape (L,)
    freqs_normalized: np.ndarray  # float64, in [-0.5, 0.5), shape (num_freq,)
    H: np.ndarray                 # complex128, shape (num_freq,)


def frequency_response(
    taps: Iterable[complex],
    delays_samples: Iterable[int],
    num_freq: int = 512,
) -> ChannelResponse:
    """Compute ``H(f) = Σ_l h_l · exp(-j 2π f τ_l)`` on ``[-0.5, 0.5)``.

    Args:
        taps: complex tap weights ``h_l``.
        delays_samples: tap delays in samples (need not be unit-spaced).
        num_freq: number of frequency bins on the unit interval.
    """
    taps_arr = np.asarray(list(taps), dtype=np.complex128)
    delays_arr = np.asarray(list(delays_samples), dtype=np.int64)

    if taps_arr.shape != delays_arr.shape:
        raise ValueError(
            f"taps and delays_samples must have the same length; "
            f"got {taps_arr.shape} vs {delays_arr.shape}"
        )
    if taps_arr.size == 0:
        raise ValueError("at least one tap is required")
    if num_freq < 2:
        raise ValueError(f"num_freq must be >= 2; got {num_freq}")
    if (delays_arr < 0).any():
        raise ValueError("delays must be non-negative")

    f = np.linspace(-0.5, 0.5, num_freq, endpoint=False, dtype=np.float64)
    # Outer-sum vectorization: shape (num_freq, L) then sum over taps
    phase = np.exp(-2j * np.pi * np.outer(f, delays_arr.astype(np.float64)))
    H = (phase * taps_arr).sum(axis=1)

    return ChannelResponse(
        cir_taps=taps_arr,
        cir_delays_samples=delays_arr,
        freqs_normalized=f,
        H=H,
    )
