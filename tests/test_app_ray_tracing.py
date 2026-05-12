"""Streamlit AppTest smoke for the (multi-Tx/Rx) Ray Tracing page.

Default fleet on first load: 1 Tx, 1 Rx. The Add buttons grow the lists
and dynamic per-endpoint sliders use composite keys (rt_tx_0_x, rt_tx_1_x,
…).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


PAGE_PATH = Path(__file__).resolve().parent.parent / "app" / "pages" / "4_Ray_Tracing.py"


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
    assert "path" in labels and "coverage" in labels
    assert "cir" in labels and "animation" in labels


@pytest.mark.gpu
def test_default_page_is_one_tx_and_one_rx(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(PAGE_PATH)).run(timeout=60)
    assert at.session_state["rt_num_tx"] == 1
    assert at.session_state["rt_num_rx"] == 1
    # Default click target is "Tx 0"
    options = at.selectbox(key="rt_click_target").options
    assert "Tx 0" in options and "Rx 0" in options
    assert at.selectbox(key="rt_click_target").value == "Tx 0"


@pytest.mark.gpu
def test_add_tx_button_grows_the_fleet(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(PAGE_PATH)).run(timeout=60)
    at.button(key="rt_tx_add").click().run(timeout=60)
    assert not at.exception, at.exception
    assert at.session_state["rt_num_tx"] == 2
    # Click-target options should now include "Tx 1"
    assert "Tx 1" in at.selectbox(key="rt_click_target").options


@pytest.mark.gpu
def test_max_depth_slider_still_reruns_solver(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(PAGE_PATH)).run(timeout=60)
    at.slider(key="rt_depth").set_value(1).run(timeout=60)
    assert not at.exception, at.exception


@pytest.mark.gpu
def test_floor_coverage_toggle_works_off(has_cuda):
    """The floor-coverage checkbox now lives inline in the 3D Paths tab,
    not the sidebar. Toggling it off must still flip the rendering path."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(PAGE_PATH)).run(timeout=60)
    at.checkbox(key="rt_floor_rss").set_value(False).run(timeout=60)
    assert not at.exception, at.exception
    assert at.session_state["rt_floor_rss"] is False


@pytest.mark.gpu
def test_textured_snapshot_controls_render_in_3d_paths_tab(has_cuda):
    """The 'Mitsuba textured snapshot' expander exposes spp / camera eye
    inputs and a Run button — wired but not clicked here (render takes
    too long for a unit test). The button click is exercised end-to-end
    by tests in test_rt_textured_render.py."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(PAGE_PATH)).run(timeout=60)

    select_slider_keys = {w.key for w in at.select_slider}
    assert "rt_snap_spp" in select_slider_keys
    number_keys = {w.key for w in at.number_input}
    assert "rt_snap_eye_x" in number_keys and "rt_snap_eye_z" in number_keys
    button_keys = {w.key for w in at.button}
    assert "rt_snap_run" in button_keys


@pytest.mark.gpu
def test_animation_run_button_produces_a_trajectory(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(PAGE_PATH)).run(timeout=60)
    at.select_slider(key="rt_anim_frames").set_value(5).run(timeout=60)
    at.button(key="rt_anim_run").click().run(timeout=120)
    assert not at.exception, at.exception
    assert "rt_anim_result" in at.session_state
    traj = at.session_state["rt_anim_result"]
    assert traj.num_frames == 5
    assert len(traj.moving_objects) == 0  # no scene objects animated by default


@pytest.mark.gpu
def test_movable_multiselect_only_appears_for_scenes_with_low_objects(has_cuda):
    """Plain canyon ⇒ no movable objects ⇒ no multiselect rendered."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run(timeout=60)
    keys_present = {w.key for w in at.multiselect}
    assert "rt_anim_moving_objs__simple_street_canyon" not in keys_present


@pytest.mark.gpu
def test_animation_traffic_demo_spawns_individual_cars(has_cuda):
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run(timeout=60)
    at.toggle(key="rt_traffic_on").set_value(True).run(timeout=60)
    at.slider(key="rt_traffic_n").set_value(4).run(timeout=60)
    at.select_slider(key="rt_anim_frames").set_value(5).run(timeout=60)
    at.button(key="rt_anim_run").click().run(timeout=180)
    assert not at.exception, at.exception

    traj = at.session_state["rt_anim_result"]
    assert len(traj.cars) == 4
    for ct in traj.cars:
        assert ct.positions.shape == (5, 3)
    spans = [
        float(np.linalg.norm(ct.positions[-1] - ct.positions[0]))
        for ct in traj.cars
    ]
    assert len(set(round(s, 1) for s in spans)) > 1, spans


@pytest.mark.gpu
def test_animation_tx_static_keeps_tx_position_constant(has_cuda):
    """When the 'Tx 정지' toggle is on, every frame's Tx position equals the
    current sidebar Tx. Cars (or other dynamics) drive any per-frame change."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run(timeout=60)
    at.toggle(key="rt_anim_tx_static").set_value(True).run(timeout=60)
    at.select_slider(key="rt_anim_frames").set_value(5).run(timeout=60)
    at.button(key="rt_anim_run").click().run(timeout=120)
    assert not at.exception, at.exception

    traj = at.session_state["rt_anim_result"]
    first_tx = traj.frames[0].tx_positions[0]
    last_tx = traj.frames[-1].tx_positions[0]
    assert first_tx == pytest.approx(last_tx)


def _run_minimal_trajectory(at):
    """Common: run a 5-frame trajectory so the camera-preset block renders."""
    at.select_slider(key="rt_anim_frames").set_value(5).run(timeout=60)
    at.button(key="rt_anim_run").click().run(timeout=120)


@pytest.mark.gpu
def test_animation_camera_preset_renders_only_after_run(has_cuda):
    """Preset radio is positioned next to the figure, so it only appears
    after the trajectory has been computed and the figure is up."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run(timeout=60)
    radio_keys_before = {w.key for w in at.radio}
    assert "rt_anim_cam_preset" not in radio_keys_before

    _run_minimal_trajectory(at)
    assert not at.exception, at.exception

    radio = at.radio(key="rt_anim_cam_preset")
    assert "Top-down" in radio.options and "Custom" in radio.options
    assert radio.value == "Isometric"


@pytest.mark.gpu
def test_animation_custom_camera_exposes_eye_center_and_projection(has_cuda):
    """Switching preset to 'Custom' reveals eye_x/y/z + center_x/y/z + a
    perspective/orthographic radio."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run(timeout=60)
    _run_minimal_trajectory(at)
    at.radio(key="rt_anim_cam_preset").set_value("Custom").run(timeout=60)
    assert not at.exception, at.exception

    number_keys = {w.key for w in at.number_input}
    for k in ("rt_anim_cam_eye_x", "rt_anim_cam_eye_y", "rt_anim_cam_eye_z",
              "rt_anim_cam_ctr_x", "rt_anim_cam_ctr_y", "rt_anim_cam_ctr_z"):
        assert k in number_keys, k

    radio_keys = {w.key for w in at.radio}
    assert "rt_anim_cam_proj" in radio_keys

    at.number_input(key="rt_anim_cam_eye_z").set_value(2.5).run(timeout=60)
    at.radio(key="rt_anim_cam_proj").set_value("orthographic").run(timeout=60)
    assert not at.exception, at.exception
    assert at.session_state["rt_anim_cam_eye_z"] == pytest.approx(2.5)
    assert at.session_state["rt_anim_cam_proj"] == "orthographic"


@pytest.mark.gpu
def test_traffic_demo_with_center_and_angle_translates_cars(has_cuda):
    """The user can shift the entire traffic to a non-origin centre + angle
    so it lines up with whatever road the scene actually has."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run(timeout=60)
    at.toggle(key="rt_traffic_on").set_value(True).run(timeout=60)
    at.slider(key="rt_traffic_n").set_value(2).run(timeout=60)
    at.number_input(key="rt_traffic_cx").set_value(40.0).run(timeout=60)
    at.slider(key="rt_traffic_angle").set_value(90).run(timeout=60)
    at.select_slider(key="rt_anim_frames").set_value(5).run(timeout=60)
    at.button(key="rt_anim_run").click().run(timeout=120)
    assert not at.exception, at.exception

    traj = at.session_state["rt_anim_result"]
    # With center.x = 40 and angle = 90°, cars should travel in ±Y direction
    # and have X near 40.
    for ct in traj.cars:
        assert abs(ct.positions[0][0] - 40.0) < 30.0
        # Y motion dominates over X motion
        dy = ct.positions[-1][1] - ct.positions[0][1]
        dx = ct.positions[-1][0] - ct.positions[0][0]
        assert abs(dy) > abs(dx)


@pytest.mark.gpu
def test_animation_can_animate_a_low_object_alongside_tx(has_cuda):
    """Switch to the cars scene, pick the (anonymous) low scatterer, run
    a short trajectory, and verify the resulting TrajectoryTrace holds
    one MovingObjectTrace whose start position matches the scene file."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    pytest.importorskip("streamlit")
    from src.rt.geometry import movable_objects
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run(timeout=60)
    at.selectbox(key="rt_scene").set_value("simple_street_canyon_with_cars").run(timeout=60)

    movables = movable_objects("simple_street_canyon_with_cars")
    assert movables, "scene unexpectedly has no movables"
    target_name, _ = movables[0]

    multiselect_key = "rt_anim_moving_objs__simple_street_canyon_with_cars"
    at.multiselect(key=multiselect_key).set_value([target_name]).run(timeout=60)
    at.select_slider(key="rt_anim_frames").set_value(5).run(timeout=60)
    at.button(key="rt_anim_run").click().run(timeout=120)
    assert not at.exception, at.exception

    traj = at.session_state["rt_anim_result"]
    assert len(traj.moving_objects) == 1
    ot = traj.moving_objects[0]
    assert ot.name == target_name
    assert ot.positions.shape == (5, 3)
    assert ot.start_position != ot.end_position


@pytest.mark.gpu
def test_injected_map_click_moves_tx0(has_cuda):
    """Default click target is 'Tx 0'; injecting a heatmap selection updates
    rt_tx_0_x / rt_tx_0_y."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    pytest.importorskip("streamlit")
    from types import SimpleNamespace
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE_PATH)).run(timeout=60)
    at.session_state["rt_cov_chart"] = SimpleNamespace(
        selection=SimpleNamespace(points=[
            {"curve_number": 0, "point_number": 0, "x": 10.0, "y": 20.0}
        ])
    )
    at.run(timeout=60)
    assert not at.exception, at.exception
    assert at.session_state["rt_tx_0_x"] == pytest.approx(10.0)
    assert at.session_state["rt_tx_0_y"] == pytest.approx(20.0)


@pytest.mark.gpu
def test_coverage_view_radio_supports_per_tx_when_multi(has_cuda):
    """With two Tx in play, the Coverage view radio should expose 'Tx 0 only',
    'Tx 1 only', and 'Best-server index'."""
    if not has_cuda:
        pytest.skip("Sionna RT requires CUDA")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(PAGE_PATH)).run(timeout=60)
    at.button(key="rt_tx_add").click().run(timeout=120)
    options = at.radio(key="rt_cov_view").options
    assert "Best server (max)" in options
    assert "Tx 0 only" in options and "Tx 1 only" in options
    assert "Best-server index" in options
