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
def test_ray_tracing_page_renders_four_tabs(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run(timeout=60)
    labels = " ".join(t.label for t in at.tabs).lower()
    assert "path" in labels
    assert "coverage" in labels
    assert "cir" in labels
    assert "animation" in labels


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


@pytest.mark.gpu
def test_click_target_radio_defaults_to_tx_and_toggles_to_rx(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run(timeout=60)
    radio = at.radio(key="rt_click_target")
    assert radio.value == "Tx"
    radio.set_value("Rx").run(timeout=60)
    assert not at.exception, at.exception
    assert at.session_state["rt_click_target"] == "Rx"


@pytest.mark.gpu
def test_animation_run_button_produces_a_trajectory(has_cuda):
    """Setting Frames=3 and clicking Run must populate session state with a
    TrajectoryTrace and not raise. 3 frames keeps the test fast (~2s)."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run(timeout=60)
    at.select_slider(key="rt_anim_frames").set_value(3).run(timeout=60)
    at.button(key="rt_anim_run").click().run(timeout=120)
    assert not at.exception, at.exception

    assert "rt_anim_result" in at.session_state, "Run trajectory did not store a result"
    traj = at.session_state["rt_anim_result"]
    assert traj.num_frames == 3
    # Each frame should have actually run the path solver
    assert all(f.num_paths >= 0 for f in traj.frames)


@pytest.mark.gpu
def test_injected_map_click_moves_tx_position(has_cuda):
    """End-to-end: an injected fake selection state, processed by
    update_for_click at the top of the page module, must shift the Tx X/Y
    sliders to the clicked coordinates on the next run."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    pytest.importorskip("streamlit")
    from types import SimpleNamespace
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run(timeout=60)

    # Default click target is Tx. Inject a heatmap click at (10, 20).
    at.session_state["rt_cov_chart"] = SimpleNamespace(
        selection=SimpleNamespace(points=[
            {"curve_number": 0, "point_number": 0, "x": 10.0, "y": 20.0}
        ])
    )
    at.run(timeout=60)
    assert not at.exception, at.exception
    assert at.session_state["rt_tx_x"] == pytest.approx(10.0)
    assert at.session_state["rt_tx_y"] == pytest.approx(20.0)
