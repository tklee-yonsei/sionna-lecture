"""Streamlit AppTest smoke for the Ray Tracing page.

Default Tx/Rx land inside ``simple_street_canyon`` so the page traces a
real CIR + coverage map on load. Marked GPU because Sionna RT needs CUDA.
"""

from __future__ import annotations

from pathlib import Path

import pytest


PAGE_PATH = Path(__file__).resolve().parent.parent / "app" / "pages" / "3_Ray_Tracing.py"


@pytest.mark.gpu
def test_ray_tracing_page_runs_without_exception(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run(timeout=60)
    assert not at.exception, f"page raised: {at.exception}"


@pytest.mark.gpu
def test_ray_tracing_page_renders_three_tabs(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run(timeout=60)
    labels = " ".join(t.label for t in at.tabs).lower()
    assert "path" in labels
    assert "coverage" in labels
    assert "cir" in labels


@pytest.mark.gpu
def test_ray_tracing_page_reacts_to_max_depth(has_cuda):
    """Bumping max-bounces re-runs the solver without crashing."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run(timeout=60)
    at.slider(key="rt_depth").set_value(1).run(timeout=60)
    assert not at.exception, f"page raised after lowering depth: {at.exception}"


@pytest.mark.gpu
def test_ray_tracing_page_runs_with_floor_coverage_disabled(has_cuda):
    """Toggling 'show coverage on floor' off must fall back to the gray
    floor mesh path without raising."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run(timeout=60)
    at.checkbox(key="rt_floor_rss").set_value(False).run(timeout=60)
    assert not at.exception, f"page raised after disabling floor coverage: {at.exception}"
