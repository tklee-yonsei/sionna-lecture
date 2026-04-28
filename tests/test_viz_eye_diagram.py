"""Tests for ``src.viz.eye_diagram``."""

from __future__ import annotations

import numpy as np
import pytest

from src.viz.eye_diagram import (
    EyeDiagramData,
    generate_eye_diagram,
    raised_cosine_pulse,
)


# ---------- raised-cosine pulse --------------------------------------------

def test_raised_cosine_peak_at_origin_is_one():
    h = raised_cosine_pulse(span_symbols=6, sps=8, alpha=0.35)
    centre = len(h) // 2
    assert h[centre] == pytest.approx(1.0)


def test_raised_cosine_satisfies_nyquist_zero_crossings():
    """h[k*sps] = 0 for all k != 0 (Nyquist criterion)."""
    sps = 8
    span = 6
    h = raised_cosine_pulse(span, sps, alpha=0.35)
    centre = len(h) // 2
    for k in range(1, span + 1):
        assert h[centre + k * sps] == pytest.approx(0.0, abs=1e-10)
        assert h[centre - k * sps] == pytest.approx(0.0, abs=1e-10)


def test_raised_cosine_alpha_zero_reduces_to_sinc():
    sps = 8
    span = 4
    h = raised_cosine_pulse(span, sps, alpha=0.0)
    n = np.arange(-span * sps, span * sps + 1) / sps
    assert h == pytest.approx(np.sinc(n))


@pytest.mark.parametrize("alpha", [-0.1, 1.5])
def test_raised_cosine_rejects_alpha_out_of_range(alpha):
    with pytest.raises(ValueError, match="alpha"):
        raised_cosine_pulse(span_symbols=4, sps=8, alpha=alpha)


def test_raised_cosine_rejects_degenerate_dimensions():
    with pytest.raises(ValueError):
        raised_cosine_pulse(span_symbols=0, sps=8, alpha=0.5)
    with pytest.raises(ValueError):
        raised_cosine_pulse(span_symbols=4, sps=1, alpha=0.5)


# ---------- eye diagram -----------------------------------------------------

def test_eye_diagram_shapes():
    data = generate_eye_diagram(ebno_db=20.0, sps=16, num_symbols=200, seed=0)
    assert isinstance(data, EyeDiagramData)
    assert data.traces.shape[1] == 2 * 16 + 1
    assert data.traces.shape[0] > 50
    assert data.time_axis.shape == (data.traces.shape[1],)
    assert data.time_axis[0] == pytest.approx(-1.0)
    assert data.time_axis[-1] == pytest.approx(1.0)


def test_eye_diagram_high_snr_decision_centre_clusters_near_pm_one():
    """At 25 dB SNR, the decision-instant samples are tight around ±1."""
    data = generate_eye_diagram(ebno_db=25.0, sps=16, num_symbols=400, seed=0)
    centre = data.traces.shape[1] // 2
    samples = data.traces[:, centre]
    near_unit_magnitude = np.abs(np.abs(samples) - 1.0)
    assert near_unit_magnitude.max() < 0.15, near_unit_magnitude.max()


def test_eye_diagram_low_snr_closes_the_eye():
    """Mean distance of decision-instant samples from the nearest BPSK level
    rises with noise — this is what 'eye closing' means visually."""
    centre = 16  # trace_len // 2 with sps=16

    def deviation_from_pm_one(data) -> float:
        samples = data.traces[:, centre]
        return float(np.abs(np.abs(samples) - 1.0).mean())

    open_eye = generate_eye_diagram(ebno_db=25.0, sps=16, num_symbols=400, seed=0)
    closed = generate_eye_diagram(ebno_db=0.0, sps=16, num_symbols=400, seed=0)
    assert deviation_from_pm_one(closed) > 3 * deviation_from_pm_one(open_eye)


def test_eye_diagram_seed_reproducibility():
    a = generate_eye_diagram(ebno_db=10.0, sps=8, num_symbols=100, seed=7)
    b = generate_eye_diagram(ebno_db=10.0, sps=8, num_symbols=100, seed=7)
    assert np.array_equal(a.traces, b.traces)
