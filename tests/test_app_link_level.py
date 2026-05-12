"""Streamlit AppTest smoke for the Link-Level page.

The page calls ``simulate_awgn`` at module load (default Eb/N0 = 8 dB,
default modulation QPSK), so this test needs CUDA. It catches breakage from
edits to ``src.phy`` or to the page layout itself before the lecture demo.
"""

from __future__ import annotations

from pathlib import Path

import pytest


PAGE_PATH = Path(__file__).resolve().parent.parent / "app" / "pages" / "1_Link_Level.py"


@pytest.mark.gpu
def test_link_level_page_runs_without_exception(has_cuda):
    if not has_cuda:
        pytest.skip("CUDA required (page calls simulate_awgn on load)")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run()
    assert not at.exception, f"page raised: {at.exception}"


@pytest.mark.gpu
def test_link_level_page_renders_title(has_cuda):
    if not has_cuda:
        pytest.skip("CUDA required")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run()
    # Title rendered via app/_ui.py hero — scan markdown blocks too.
    rendered = " ".join([t.value for t in at.title] + [m.value for m in at.markdown])
    assert "Link-Level" in rendered, rendered


@pytest.mark.gpu
def test_link_level_page_reacts_to_modulation_change(has_cuda):
    """Switching the modulation selectbox should re-run without error and
    relabel the Modulation metric."""
    if not has_cuda:
        pytest.skip("CUDA required")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run()
    at.selectbox(key="modulation").set_value("64QAM").run()
    assert not at.exception, f"page raised after switching modulation: {at.exception}"
    metric_values = [m.value for m in at.metric]
    assert "64QAM" in metric_values, metric_values


@pytest.mark.gpu
def test_link_level_page_reacts_to_channel_change(has_cuda):
    """Switching channel from AWGN to Rayleigh re-runs without error and
    yields a noticeably worse BER at the default Eb/N0 (8 dB)."""
    if not has_cuda:
        pytest.skip("CUDA required")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run()

    def _ber_metric(at) -> str:
        # The first metric on the page is BER; its formatted value lives in metric.value.
        return at.metric[0].value

    awgn_ber_str = _ber_metric(at)
    at.radio(key="channel").set_value("rayleigh-flat").run()
    assert not at.exception, f"page raised after switching channel: {at.exception}"
    rayleigh_ber_str = _ber_metric(at)

    # At 8 dB QPSK, AWGN BER is ~0 (often '0.00e+00') while Rayleigh BER is
    # in the percent range. As long as the rendered string differs, the
    # selector is reaching simulate_link.
    assert awgn_ber_str != rayleigh_ber_str, (awgn_ber_str, rayleigh_ber_str)
