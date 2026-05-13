"""AppTest smoke for the Beyond / 세션 6 page.

Pure content page (no compute), so this test is fast and CPU-only.
"""

from __future__ import annotations

from pathlib import Path

import pytest


PAGE_PATH = Path(__file__).resolve().parent.parent / "app" / "pages" / "8_Beyond.py"


def test_beyond_page_runs_without_exception():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run()
    assert not at.exception, f"page raised: {at.exception}"


def test_beyond_page_has_three_tabs_for_session_6():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run()
    labels = " ".join(t.label for t in at.tabs).lower()
    assert "ai" in labels or "ml" in labels
    assert "분산" in labels or "k8s" in labels.lower() or "클라우드" in labels
    assert "q&a" in labels or "자료" in labels


def test_beyond_page_renders_session_title():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run()
    # Title rendered via app/_ui.py hero — scan markdown blocks too.
    rendered = " ".join([t.value for t in at.title] + [m.value for m in at.markdown])
    assert "더 나아가서" in rendered or "Beyond" in rendered, rendered
