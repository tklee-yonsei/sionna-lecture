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
    titles = [t.value for t in at.title]
    assert any("Link-Level" in t for t in titles), titles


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
