"""Eye diagram from a noisy, raised-cosine-shaped BPSK waveform.

Self-contained numpy implementation — no Sionna dependency, so the
visualization page can render fast and we can unit-test the math without
touching CUDA. The full Mapper/AWGN/Demapper chain lives in ``src.phy``;
this module is purely for the *picture*.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EyeDiagramData:
    """Overlapping symbol-period windows ready to be plotted as eye traces."""

    time_axis: np.ndarray  # shape (trace_len,), unit = symbol periods, range [-1, 1]
    traces: np.ndarray     # shape (num_traces, trace_len)
    sps: int
    ebno_db: float


def raised_cosine_pulse(span_symbols: int, sps: int, alpha: float) -> np.ndarray:
    """Raised-cosine impulse response, length ``2*span_symbols*sps + 1``.

    Args:
        span_symbols: half-duration in symbol periods. The pulse is truncated
            beyond this in either direction.
        sps: samples per symbol (oversampling factor); must be >= 2.
        alpha: roll-off factor in [0, 1]. ``alpha=0`` reduces to ``sinc``.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1]; got {alpha}")
    if span_symbols < 1 or sps < 2:
        raise ValueError("require span_symbols >= 1 and sps >= 2")

    n = np.arange(-span_symbols * sps, span_symbols * sps + 1)
    t = n / sps  # normalized time in symbol periods
    h = np.empty_like(t, dtype=np.float64)

    # Two analytic singularities to handle: the origin, and t = ±1/(2α)
    origin = np.isclose(t, 0.0)
    alpha_sing = (alpha > 0.0) & np.isclose(np.abs(t), 1.0 / (2.0 * alpha)) if alpha > 0.0 else np.zeros_like(t, dtype=bool)
    normal = ~origin & ~alpha_sing

    h[origin] = 1.0
    if alpha > 0.0:
        h[alpha_sing] = (np.pi / 4.0) * np.sinc(1.0 / (2.0 * alpha))

    tn = t[normal]
    h[normal] = np.sinc(tn) * np.cos(np.pi * alpha * tn) / (1.0 - (2.0 * alpha * tn) ** 2)

    return h


def generate_eye_diagram(
    ebno_db: float,
    sps: int = 16,
    num_symbols: int = 200,
    alpha: float = 0.35,
    span_symbols: int = 6,
    *,
    seed: int = 0,
) -> EyeDiagramData:
    """Run BPSK → RC pulse-shape → AWGN, then slice into eye traces.

    Each row of ``traces`` spans two symbol periods so the centre sample is
    the decision instant of the middle symbol; the eye 'opens' there.
    """
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=num_symbols)
    symbols = 2.0 * bits.astype(np.float64) - 1.0  # ±1 BPSK

    upsampled = np.zeros(num_symbols * sps, dtype=np.float64)
    upsampled[::sps] = symbols

    h = raised_cosine_pulse(span_symbols, sps, alpha)
    h /= np.max(np.abs(h))  # normalize peak to 1
    waveform = np.convolve(upsampled, h, mode="same")

    snr_lin = 10.0 ** (ebno_db / 10.0)
    sigma = np.sqrt(0.5 / snr_lin)  # BPSK with unit symbol energy → N0/2 = 1/(2*Eb/N0)
    noisy = waveform + rng.normal(0.0, sigma, size=waveform.shape)

    trace_len = 2 * sps + 1
    settle = span_symbols * sps
    n_traces = max(1, (len(noisy) - settle - trace_len) // sps)
    traces = np.empty((n_traces, trace_len), dtype=np.float64)
    for i in range(n_traces):
        start = settle + i * sps
        traces[i] = noisy[start:start + trace_len]

    time_axis = np.linspace(-1.0, 1.0, trace_len)
    return EyeDiagramData(time_axis=time_axis, traces=traces, sps=sps, ebno_db=ebno_db)
