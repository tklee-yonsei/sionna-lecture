"""Streamlit AppTest smoke: Home page loads and shows the lecture title.

Streamlit's ``AppTest`` runs the page module headlessly (no browser) and
exposes the resulting widget tree, so we can assert against it without
needing the live server.
"""

from __future__ import annotations

from pathlib import Path

import pytest


HOME_PATH = Path(__file__).resolve().parent.parent / "app" / "Home.py"


def test_home_page_runs_without_exception():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(HOME_PATH)).run()
    assert not at.exception, f"Home.py raised: {at.exception}"


def test_home_page_shows_lecture_title():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(HOME_PATH)).run()
    titles = [t.value for t in at.title]
    assert any("Sionna" in t for t in titles), f"unexpected titles: {titles}"
