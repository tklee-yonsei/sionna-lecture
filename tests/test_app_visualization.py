"""Streamlit AppTest smoke for the Visualization page.

CPU-only — eye diagram, channel response, and publication-style demos
all run without touching Sionna/CUDA, so this test is fast and can run
on any host.
"""

from __future__ import annotations

from pathlib import Path

import pytest


PAGE_PATH = Path(__file__).resolve().parent.parent / "app" / "pages" / "3_Visualization.py"


def test_visualization_page_runs_without_exception():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run()
    assert not at.exception, f"page raised: {at.exception}"


def test_visualization_page_has_three_tabs():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run()
    # The page renders st.tabs(...) with 3 labels.
    tab_labels = [t.label for t in at.tabs]
    assert len(tab_labels) == 3, tab_labels
    joined = " ".join(tab_labels).lower()
    assert "eye" in joined
    assert "frequency" in joined or "channel" in joined
    assert "style" in joined or "publication" in joined


def test_visualization_page_responds_to_eye_snr_change():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run()
    at.slider(key="eye_ebno").set_value(0.0).run()
    assert not at.exception, f"page raised after Eb/N0 change: {at.exception}"


def test_visualization_page_responds_to_cir_preset_change():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run()
    at.selectbox(key="chf_preset").set_value("urban canyon (5 tap)").run()
    assert not at.exception, f"page raised after CIR change: {at.exception}"
