"""Session-4 demo: Sionna RT — multi-Tx / multi-Rx scenes, path tracing, coverage.

Sidebar lets users grow / shrink the Tx and Rx fleets dynamically. All
heavy computations (`trace_paths`, `compute_coverage`, `extract_scene_geometry`,
`trace_trajectory`) are wrapped in ``@st.cache_data`` so adjusting one
endpoint only recomputes when its inputs change.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _ui import apply_style, hero  # noqa: E402

from src.rt.click import update_for_click  # noqa: E402
from src.rt.coverage import compute_coverage  # noqa: E402
from src.rt.fast_coverage import fast_coverage  # noqa: E402
from src.rt.geometry import extract_scene_geometry, movable_objects  # noqa: E402
from src.rt.scenes import AVAILABLE_SCENES, list_scene_objects, trace_paths  # noqa: E402
from src.rt.traffic import (  # noqa: E402
    CarSpec, max_cars_for_road, traffic_pattern,
)
from src.rt.trajectory import MovingObject, trace_trajectory  # noqa: E402


# Tab-stable colour palettes
_TX_COLORS = ["#ff8800", "#ffd000", "#ff5566", "#cc66ff", "#33aa33"]
_RX_COLORS = ["#00aaff", "#33ccaa", "#5577dd", "#ee77aa", "#999999"]
_BOUNCE_PALETTE = ["#ff6b6b", "#0072B2", "#009E73", "#D55E00", "#CC79A7"]


def _tx_color(i: int) -> str:
    return _TX_COLORS[i % len(_TX_COLORS)]


def _rx_color(j: int) -> str:
    return _RX_COLORS[j % len(_RX_COLORS)]


st.set_page_config(page_title="Ray Tracing | Sionna Lecture", page_icon="🏙️", layout="wide")
apply_style()

hero(
    crumb="세션 4 · DAY 2",
    title="🏙️ Sionna RT",
    subtitle="Mitsuba scene · path tracing · coverage map · CIR 추출 · animation",
)


# --- session-state defaults & click consumer ------------------------------

st.session_state.setdefault("rt_num_tx", 1)
st.session_state.setdefault("rt_num_rx", 1)


def _slider_default(prefix: str, axis: str, idx: int) -> float:
    """Reasonable initial position so a freshly-added Tx/Rx isn't on top of others."""
    if prefix == "tx" and axis == "x":
        return -25.0 + 30.0 * idx
    if prefix == "tx" and axis == "y":
        return 0.1
    if prefix == "tx" and axis == "z":
        return 25.0
    if prefix == "rx" and axis == "x":
        return 25.0 - 30.0 * idx
    if prefix == "rx" and axis == "y":
        return 0.1 + 5.0 * idx
    if prefix == "rx" and axis == "z":
        return 1.5
    return 0.0


def _consume_click():
    target = st.session_state.get("rt_click_target", "Tx 0")
    updates = update_for_click(
        st.session_state.get("rt_cov_chart"),
        target=target,
        last_sig=st.session_state.get("_rt_last_click_sig"),
    )
    for k, v in updates.items():
        st.session_state[k] = v


_consume_click()


# --- cached compute --------------------------------------------------------

@st.cache_data(show_spinner="Path tracing…")
def _trace(scene_name, txs_t, rxs_t, max_depth, freq_hz):
    return trace_paths(
        scene_name,
        [tuple(p) for p in txs_t],
        [tuple(p) for p in rxs_t],
        max_depth=int(max_depth),
        frequency_hz=float(freq_hz),
    )


@st.cache_data(show_spinner="Computing coverage…")
def _coverage(scene_name, txs_t, max_depth, freq_hz, cell_size):
    return compute_coverage(
        scene_name,
        [tuple(p) for p in txs_t],
        max_depth=int(max_depth),
        frequency_hz=float(freq_hz),
        cell_size_m=tuple(cell_size),
    )


@st.cache_data(show_spinner="Loading scene mesh…")
def _scene_mesh(scene_name):
    out_b: list[dict] = []
    out_f: list[dict] = []
    for m in extract_scene_geometry(scene_name):
        bucket = out_f if m.kind == "floor" else out_b
        bucket.append({
            "name": m.name, "v": m.vertices, "f": m.faces,
            "material": m.material_name,
            "color": m.display_color,
        })
    return out_b, out_f


@st.cache_data(show_spinner=False)
def _scene_objects(scene_name):
    """``[(name, current_position), ...]`` for the named scene."""
    return list_scene_objects(scene_name)


@st.cache_data(show_spinner=False)
def _movable_objects(scene_name):
    """``[(name, current_position), ...]`` of likely-movable objects only
    (passes :func:`src.rt.geometry.movable_objects` heuristic)."""
    return movable_objects(scene_name)


@st.cache_data(show_spinner=False)
def _car_template_mesh():
    """Vertices and faces of a single ``low_poly_car`` placed at the origin.
    Cached once — every car instance just shifts these vertices."""
    meshes = extract_scene_geometry(
        "simple_street_canyon",
        cars={"_template_car": (0.0, 0.0, 0.0)},
    )
    for m in meshes:
        if m.name == "_template_car":
            return m.vertices.copy(), m.faces.copy()
    raise RuntimeError("car template extraction failed")


# --- sidebar ---------------------------------------------------------------

def _render_endpoint_block(prefix: str, idx: int, label: str) -> tuple[float, float, float]:
    with st.expander(f"{label} {idx}", expanded=(idx == 0)):
        x = st.slider(
            "X", -150.0, 150.0,
            float(st.session_state.get(f"rt_{prefix}_{idx}_x",
                                       _slider_default(prefix, "x", idx))),
            1.0, key=f"rt_{prefix}_{idx}_x",
        )
        y = st.slider(
            "Y", -150.0, 150.0,
            float(st.session_state.get(f"rt_{prefix}_{idx}_y",
                                       _slider_default(prefix, "y", idx))),
            1.0, key=f"rt_{prefix}_{idx}_y",
        )
        z = st.slider(
            "Z", 0.5, 60.0,
            float(st.session_state.get(f"rt_{prefix}_{idx}_z",
                                       _slider_default(prefix, "z", idx))),
            0.5, key=f"rt_{prefix}_{idx}_z",
        )
    return (x, y, z)


with st.container(border=True):
    st.markdown("**🎛️ 컨트롤**")
    top = st.columns([1.4, 1.2, 1.4])
    with top[0]:
        scene_name = st.selectbox(
            "Bundled scene",
            list(AVAILABLE_SCENES),
            format_func=lambda n: AVAILABLE_SCENES[n],
            index=0, key="rt_scene",
        )
    with top[1]:
        freq_ghz = st.slider("Frequency (GHz)", 1.0, 60.0, 3.5, 0.5, key="rt_freq")
    with top[2]:
        click_options = (
            [f"Tx {i}" for i in range(st.session_state["rt_num_tx"])]
            + [f"Rx {j}" for j in range(st.session_state["rt_num_rx"])]
        )
        if st.session_state.get("rt_click_target") not in click_options:
            st.session_state["rt_click_target"] = click_options[0]
        st.selectbox(
            "Coverage 클릭 → 옮길 대상",
            options=click_options, key="rt_click_target",
            help="Coverage Map 탭에서 셀을 클릭하면 (X, Y) 가 여기 선택된 단말로 들어갑니다.",
        )

    solver = st.columns([1, 1])
    with solver[0]:
        max_depth = st.slider("Max bounces", 1, 5, 3, 1, key="rt_depth")
    with solver[1]:
        cell_size = st.select_slider(
            "Coverage cell size (m)",
            options=[0.5, 1.0, 2.0, 5.0], value=1.0,
            key="rt_cell",
        )

    ep_left, ep_right = st.columns(2)
    with ep_left:
        with st.expander(
            f"📡 Transmitters ({st.session_state['rt_num_tx']})", expanded=False
        ):
            btx_add, btx_rm = st.columns(2)
            if btx_add.button("➕ Add Tx", use_container_width=True, key="rt_tx_add"):
                st.session_state["rt_num_tx"] += 1
                st.rerun()
            if btx_rm.button(
                "➖ Remove last", use_container_width=True, key="rt_tx_rm",
                disabled=st.session_state["rt_num_tx"] <= 1,
            ):
                st.session_state["rt_num_tx"] -= 1
                st.rerun()
            tx_positions = [
                _render_endpoint_block("tx", i, "Tx")
                for i in range(st.session_state["rt_num_tx"])
            ]

    with ep_right:
        with st.expander(
            f"📥 Receivers ({st.session_state['rt_num_rx']})", expanded=False
        ):
            brx_add, brx_rm = st.columns(2)
            if brx_add.button("➕ Add Rx", use_container_width=True, key="rt_rx_add"):
                st.session_state["rt_num_rx"] += 1
                st.rerun()
            if brx_rm.button(
                "➖ Remove last", use_container_width=True, key="rt_rx_rm",
                disabled=st.session_state["rt_num_rx"] <= 1,
            ):
                st.session_state["rt_num_rx"] -= 1
                st.rerun()
            rx_positions = [
                _render_endpoint_block("rx", j, "Rx")
                for j in range(st.session_state["rt_num_rx"])
            ]
    # NOTE: 'show coverage on 3D floor' toggle has moved into the 3D Paths
    # tab itself — it's contextual to that view, not a global solver knob.


freq_hz = freq_ghz * 1e9
tx_positions_t = tuple(tx_positions)
rx_positions_t = tuple(rx_positions)
paths_res = _trace(scene_name, tx_positions_t, rx_positions_t, max_depth, freq_hz)


# --- helpers for plotting --------------------------------------------------

def _add_scene_meshes(fig: go.Figure, *, drop_floor: bool):
    buildings, floors = _scene_mesh(scene_name)
    if not drop_floor:
        for m in floors:
            v, f = m["v"], m["f"]
            fig.add_trace(go.Mesh3d(
                x=v[:, 0], y=v[:, 1], z=v[:, 2],
                i=f[:, 0], j=f[:, 1], k=f[:, 2],
                color="#cccccc", opacity=0.25, flatshading=True,
                name=m["name"], showlegend=False, hoverinfo="skip",
            ))
    for m in buildings:
        v, f = m["v"], m["f"]
        fig.add_trace(go.Mesh3d(
            x=v[:, 0], y=v[:, 1], z=v[:, 2],
            i=f[:, 0], j=f[:, 1], k=f[:, 2],
            color=m.get("color", "#9aa6b8"), opacity=0.30, flatshading=True,
            name=f"{m['name']}" + (f" ({m['material']})" if m.get("material") else ""),
            showlegend=False,
            hoverinfo="skip",
        ))


def _add_coverage_floor(fig: go.Figure, cov, scene_z: float):
    finite_mask = np.isfinite(cov.aggregate_db)
    if not finite_mask.any():
        return
    H, W = cov.shape
    x_axis = np.linspace(cov.extent[0], cov.extent[1], W)
    y_axis = np.linspace(cov.extent[2], cov.extent[3], H)
    z_plane = np.full((H, W), scene_z, dtype=np.float32)
    vmin = float(np.nanpercentile(cov.aggregate_db, 5))
    vmax = float(np.nanmax(cov.aggregate_db))
    fig.add_trace(go.Surface(
        x=x_axis, y=y_axis, z=z_plane,
        surfacecolor=cov.aggregate_db,
        colorscale="Viridis", cmin=vmin, cmax=vmax,
        opacity=0.85, showscale=True,
        colorbar=dict(title="RSS (dB)", x=0.02, xanchor="left", thickness=12, len=0.6),
        name="coverage", hoverinfo="skip",
    ))


def _add_endpoint_markers_3d(fig: go.Figure, txs: Sequence, rxs: Sequence):
    for i, t in enumerate(txs):
        fig.add_trace(go.Scatter3d(
            x=[t[0]], y=[t[1]], z=[t[2]],
            mode="markers+text",
            marker=dict(size=8, color=_tx_color(i), symbol="diamond"),
            text=[f"Tx {i}"], textposition="top center",
            name=f"Tx {i}",
        ))
    for j, r in enumerate(rxs):
        fig.add_trace(go.Scatter3d(
            x=[r[0]], y=[r[1]], z=[r[2]],
            mode="markers+text",
            marker=dict(size=8, color=_rx_color(j), symbol="square"),
            text=[f"Rx {j}"], textposition="top center",
            name=f"Rx {j}",
        ))


# --- tabs ------------------------------------------------------------------

tab_paths, tab_cov, tab_cir, tab_anim = st.tabs([
    "🌐 3D Paths", "🗺️ Coverage Map", "📈 CIR", "🎬 Animation",
])


# ============================================================== 3D Paths

with tab_paths:
    total_paths = paths_res.num_paths
    st.caption(
        f"{paths_res.num_links} link(s) · {total_paths} total paths · "
        f"max-depth = {paths_res.max_depth} · freq = {paths_res.frequency_hz/1e9:.1f} GHz"
    )

    # Material legend + floor-coverage toggle in one row, right above the
    # plot — both are contextual to this 3D view.
    buildings_for_legend, floors_for_legend = _scene_mesh(scene_name)
    legend_items: dict[str, str] = {}
    for m in floors_for_legend + buildings_for_legend:
        if m.get("material"):
            legend_items.setdefault(m["material"], m["color"])

    legend_col, toggle_col = st.columns([3, 1])
    with toggle_col:
        show_floor_rss = st.checkbox(
            "바닥에 coverage 색", value=True, key="rt_floor_rss",
            help="3D 바닥 평면을 best-server RSS 히트맵으로 칠합니다.",
        )
    with legend_col:
        if legend_items:
            chips = "  ".join(
                f"<span style='display:inline-block; padding:2px 10px; margin-right:6px; "
                f"border-radius:4px; background:{color}; color:#222; font-size:0.85em;'>"
                f"{name}</span>"
                for name, color in sorted(legend_items.items())
            )
            st.markdown(
                f"**Materials**: {chips}",
                unsafe_allow_html=True,
            )

    if total_paths == 0:
        st.warning("이 Tx/Rx 조합에서는 광선이 도달하지 못했습니다. 위치를 조정해 보세요.")
    else:
        fig = go.Figure()

        if show_floor_rss:
            cov_for_floor = _coverage(
                scene_name, tx_positions_t, max_depth, freq_hz,
                (cell_size, cell_size),
            )
            _add_coverage_floor(fig, cov_for_floor, cov_for_floor.measurement_height_m)

        _add_scene_meshes(fig, drop_floor=show_floor_rss)

        # One Scatter3d per (link, bounce_count) — color by bounce count, dash style by Tx index
        seen_legend: set[int] = set()
        sep = np.full((1, 3), np.nan)
        for link in paths_res.links:
            if link.num_paths == 0:
                continue
            bounces = link.polyline_valid_lengths - 2
            for b in range(int(bounces.max()) + 1):
                mask = bounces == b
                if not mask.any():
                    continue
                xyz_blocks = [np.vstack([p, sep]) for p in link.polylines[mask]]
                xyz = np.concatenate(xyz_blocks, axis=0)
                show_in_legend = b not in seen_legend
                seen_legend.add(b)
                label = "LOS (direct)" if b == 0 else f"{b}-bounce"
                fig.add_trace(go.Scatter3d(
                    x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
                    mode="lines",
                    line=dict(width=4 if b == 0 else 2,
                              color=_BOUNCE_PALETTE[b % len(_BOUNCE_PALETTE)]),
                    opacity=0.9 if b == 0 else 0.55,
                    name=label, showlegend=show_in_legend,
                    hoverinfo="skip",
                ))

        _add_endpoint_markers_3d(fig, tx_positions, rx_positions)

        fig.update_layout(
            height=560, margin=dict(l=0, r=0, t=10, b=0),
            scene=dict(
                xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)",
                aspectmode="data", uirevision="rt_paths_3d",
            ),
            legend=dict(yanchor="top", y=0.98, xanchor="right", x=0.98),
        )
        st.plotly_chart(fig, width="stretch", key="rt_paths_chart")

    # ----- Textured Mitsuba snapshot (optional inline render) ----------
    with st.expander("🎨 Mitsuba 텍스처 스냅샷 — 같은 scene, 텍스처 입혀서 별도 렌더", expanded=False):
        st.caption(
            "plotly Mesh3d 는 이미지 텍스처를 지원하지 않아 위 3D 뷰에서는 단색만 가능합니다. "
            "같은 scene 의 mesh 들을 *별도 Mitsuba 프로세스* 에 textured BSDF 로 다시 올려서 "
            "한 컷 렌더해 봅니다. RT 시뮬 결과엔 영향 없음."
        )
        snap_cols = st.columns([1, 1, 1])
        with snap_cols[0]:
            snap_spp = st.select_slider(
                "Quality (spp)", options=[16, 32, 64, 128], value=32,
                key="rt_snap_spp",
                help="samples-per-pixel — 16 빠름·노이즈 많음, 128 깔끔·느림",
            )
        with snap_cols[1]:
            snap_eye_x = st.number_input(
                "Camera eye X", value=40.0, step=5.0, key="rt_snap_eye_x",
            )
        with snap_cols[2]:
            snap_eye_z = st.number_input(
                "Camera eye Z", value=55.0, step=5.0, key="rt_snap_eye_z",
            )
        if st.button(
            "▶ Render textured snapshot", key="rt_snap_run", width="stretch",
        ):
            from src.rt.textured_render import render_with_textures
            snap_path = (
                Path("/workspace/assets/blender_renders") / f"{scene_name}_inline.png"
            )
            with st.spinner("Mitsuba 렌더 중 (subprocess)…"):
                render_with_textures(
                    scene_name,
                    snap_path,
                    work_dir=Path("/tmp/sionna_textured_work") / f"inline_{scene_name}",
                    camera_eye=(float(snap_eye_x), -90.0, float(snap_eye_z)),
                    camera_target=(0.0, 0.0, 8.0),
                    resolution=(800, 500),
                    spp=int(snap_spp),
                )
            st.session_state["rt_snap_last"] = str(snap_path)

        last_snap = st.session_state.get("rt_snap_last")
        if last_snap and Path(last_snap).exists():
            st.image(
                last_snap,
                caption=f"Mitsuba textured render · {Path(last_snap).name}",
                width="stretch",
            )


# =============================================================== Coverage

with tab_cov:
    method = st.radio(
        "Compute method",
        options=["Sionna RT (정확, 수~수십초)", "Fast 2D approximation (RadioUNet-style, ms)"],
        horizontal=True, key="rt_cov_method",
        help=(
            "Sionna RT = path tracing (정확). Fast 2D = building bounding-box "
            "+ LOS ray-cast 으로 만든 image-domain heuristic — RadioUNet 같은 "
            "학습 모델이 ms 안에 출력하는 결과의 placeholder."
        ),
    )
    use_fast = method.startswith("Fast")

    cov = _coverage(scene_name, tx_positions_t, max_depth, freq_hz, (cell_size, cell_size))

    if use_fast:
        # Build building vertex list from the cached scene mesh and run the
        # image-domain heuristic over the *same* extent as Sionna RT for an
        # apples-to-apples comparison.
        buildings_meta, _ = _scene_mesh(scene_name)
        building_vertices = [b["v"] for b in buildings_meta]
        fast = fast_coverage(
            building_vertices=building_vertices,
            tx_positions=list(tx_positions_t),
            extent=cov.extent,
            cell_size_m=float(cell_size),
            frequency_hz=freq_hz,
        )
        st.info(
            f"⚡ Fast 2D approximation 완료 — **{fast.elapsed_ms:.1f} ms**. "
            "RadioUNet 같은 학습 모델이 같은 입출력 자리에서 더 빠르고 *덜 거친* "
            "근사를 낼 수 있습니다 (학습 데이터가 충분하다면). "
            "이 placeholder 는 bounding-box 빌딩 + 직선 LOS 만 보고, 회절·반사 무시."
        )

    view_options = ["Best server (max)"] + [f"Tx {i} only" for i in range(cov.num_tx)]
    if cov.num_tx > 1 and not use_fast:
        view_options.append("Best-server index")
    cov_view = st.radio(
        "View", options=view_options, horizontal=True, key="rt_cov_view",
    )

    if use_fast:
        # Fast version: single best-server map already; per-Tx not available
        rss = fast.rss_db
        is_index_view = False
    elif cov_view == "Best server (max)":
        rss = cov.aggregate_db
        is_index_view = False
    elif cov_view == "Best-server index":
        rss = cov.best_server_index.astype(np.float32)
        is_index_view = True
    else:
        i = int(cov_view.split()[1])
        rss = cov.rss_db_per_tx[i]
        is_index_view = False

    finite = np.isfinite(rss) if not is_index_view else (cov.best_server_index >= 0)
    if not finite.any():
        st.warning("커버리지 셀이 모두 그림자입니다. Tx 위치를 바꿔보세요.")
    else:
        x_min, x_max, y_min, y_max = cov.extent
        H, W = cov.shape
        if is_index_view:
            heatmap_kwargs = dict(
                z=np.where(finite, rss, np.nan),
                colorscale="Plasma", zmin=-0.5, zmax=cov.num_tx - 0.5,
                colorbar=dict(title="winning Tx index", tickmode="array",
                              tickvals=list(range(cov.num_tx))),
                hovertemplate="x=%{x:.1f} m<br>y=%{y:.1f} m<br>winning Tx=%{z:.0f}<extra></extra>",
            )
        else:
            floor = float(np.nanpercentile(rss, 5))
            ceil = float(np.nanmax(rss))
            heatmap_kwargs = dict(
                z=np.where(finite, rss, np.nan),
                colorscale="Viridis", zmin=floor, zmax=ceil,
                colorbar=dict(title="RSS (dB)"),
                hovertemplate="x=%{x:.1f} m<br>y=%{y:.1f} m<br>RSS=%{z:.1f} dB<extra></extra>",
            )

        fig = go.Figure(go.Heatmap(
            x=np.linspace(x_min, x_max, W),
            y=np.linspace(y_min, y_max, H),
            **heatmap_kwargs,
        ))
        # Mark every Tx and every Rx on top of the map
        for i, t in enumerate(tx_positions):
            fig.add_trace(go.Scatter(
                x=[t[0]], y=[t[1]],
                mode="markers+text",
                marker=dict(symbol="star", size=18, color=_tx_color(i),
                            line=dict(color="black", width=1)),
                text=[f"Tx {i}"], textposition="top center",
                showlegend=False,
            ))
        for j, r in enumerate(rx_positions):
            fig.add_trace(go.Scatter(
                x=[r[0]], y=[r[1]],
                mode="markers+text",
                marker=dict(symbol="square", size=14, color=_rx_color(j),
                            line=dict(color="black", width=1)),
                text=[f"Rx {j}"], textposition="top center",
                showlegend=False,
            ))
        fig.update_layout(
            height=520, margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(title="X (m)", scaleanchor="y"),
            yaxis=dict(title="Y (m)"),
            uirevision="rt_coverage_2d",
        )
        st.caption(
            f"히트맵의 셀을 클릭하면 (X, Y) 가 사이드바의 **{st.session_state.get('rt_click_target','Tx 0')}** 슬라이더로 들어갑니다."
        )
        st.plotly_chart(
            fig, width="stretch",
            on_select="rerun", selection_mode="points", key="rt_cov_chart",
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Cells", f"{H} × {W}")
        c2.metric("Cell size", f"{cov.cell_size_m[0]:g} m")
        if use_fast:
            c3.metric("Method", "Fast 2D",
                      help="Bounding-box buildings + LOS ray-cast (numpy 한 줄).")
            c4.metric("Compute time", f"{fast.elapsed_ms:.1f} ms",
                      help="Sionna RT 와 비교하면 보통 1000× 이상 빠릅니다.")
        else:
            c3.metric("# Tx layers", cov.num_tx)
            c4.metric("Shadow cells", f"{int((~finite).sum()):,} / {finite.size:,}")


# =================================================================== CIR

with tab_cir:
    if paths_res.num_links == 0:
        st.warning("표시할 link 가 없습니다.")
    else:
        link_options = [f"Rx {l.rx_index} ← Tx {l.tx_index} ({l.num_paths} paths)" for l in paths_res.links]
        idx = st.selectbox("Link", range(len(link_options)),
                           format_func=lambda i: link_options[i], key="rt_cir_link")
        link = paths_res.links[idx]

        if link.num_paths == 0:
            st.warning("이 link 에서 도달한 path 가 없습니다.")
        else:
            powers_db = 10.0 * np.log10(np.maximum(link.cir_powers, 1e-30))
            floor = float(np.percentile(powers_db, 5)) - 5.0

            fig = go.Figure()
            for tau, p_db in zip(link.cir_delays_ns, powers_db):
                fig.add_trace(go.Scatter(
                    x=[tau, tau], y=[floor, p_db],
                    mode="lines", line=dict(color="#0072B2", width=2),
                    showlegend=False, hoverinfo="skip",
                ))
            fig.add_trace(go.Scatter(
                x=link.cir_delays_ns, y=powers_db,
                mode="markers", marker=dict(color="#0072B2", size=8),
                name="paths",
                hovertemplate="τ=%{x:.2f} ns<br>|a|²=%{y:.1f} dB<extra></extra>",
            ))
            fig.update_layout(
                height=440, margin=dict(l=10, r=10, t=10, b=10),
                xaxis=dict(title="delay (ns)"),
                yaxis=dict(title="|a|² (dB)"),
                showlegend=False,
            )
            st.plotly_chart(fig, width="stretch", key="rt_cir_chart")

            c1, c2, c3 = st.columns(3)
            los_idx = int(np.argmin(link.cir_delays_s))
            rms_delay = float(np.sqrt(np.average(
                (link.cir_delays_s - link.cir_delays_s[los_idx]) ** 2,
                weights=link.cir_powers,
            ))) * 1e9
            c1.metric("Paths", link.num_paths)
            c2.metric("LOS delay", f"{link.cir_delays_ns[los_idx]:.2f} ns")
            c3.metric("RMS delay spread", f"{rms_delay:.2f} ns")

            # ===== Flat vs frequency-selective =================================
            st.write("")
            with st.container(border=True):
                st.subheader("📊 평탄(flat) vs 출렁임(frequency-selective)")
                st.markdown(
                    "**핵심**: CIR 자체만 보고는 채널이 평탄한지 출렁이는지 결정 안 됩니다. "
                    "**신호 대역폭과 비교** 해서 결정돼요."
                )
                st.latex(
                    r"\text{delay spread } \sigma_\tau \;\;(\text{RMS, ns}), \qquad "
                    r"\text{coherence BW } B_c \approx \frac{1}{\sigma_\tau}"
                )
                st.markdown(
                    "- 신호 BW ≪ $B_c$ → **flat** (대역 안에서 |H(f)| 거의 일정)\n"
                    "- 신호 BW ≫ $B_c$ → **frequency-selective** (대역 안에 dip / fade 발생)\n"
                    "- 같은 CIR 이라도 **어떤 시스템으로 보느냐에 따라** 평탄해 보이기도, 출렁이기도 합니다."
                )

                # coherence bandwidth — using the simplest rule of thumb Bc ≈ 1/στ
                rms_delay_s = rms_delay * 1e-9
                Bc_hz = 1.0 / rms_delay_s if rms_delay_s > 0 else np.inf
                Bc_mhz = Bc_hz / 1e6

                _BW_PRESETS = {
                    "narrow tone (1 MHz)": 1e6,
                    "LTE (20 MHz)": 20e6,
                    "5G NR (100 MHz)": 100e6,
                    "mmWave (400 MHz)": 400e6,
                }
                bw_label = st.select_slider(
                    "신호 대역폭으로 채널 보기",
                    options=list(_BW_PRESETS),
                    value="5G NR (100 MHz)",
                    key="rt_bw_view",
                    help="같은 CIR 을 이 BW 의 신호가 본다고 가정했을 때 |H(f)|.",
                )
                bw_hz = _BW_PRESETS[bw_label]

                # Compute H(f) across the chosen bandwidth, centred at 0 baseband
                a = link.cir_amplitudes
                tau = link.cir_delays_s
                # subtract LOS delay so the "centre" of the impulse response is at 0
                tau0 = tau - tau[los_idx]
                num_f = 1024
                f = np.linspace(-bw_hz / 2, bw_hz / 2, num_f)
                H = np.sum(
                    a[None, :] * np.exp(-1j * 2 * np.pi * f[:, None] * tau0[None, :]),
                    axis=1,
                )
                H_db = 20 * np.log10(np.maximum(np.abs(H), 1e-12))
                # normalize so the band-centre is 0 dB for easier reading
                H_db = H_db - np.max(H_db)

                peak_to_trough = float(H_db.max() - H_db.min())
                verdict = (
                    "flat (≲ 3 dB)" if peak_to_trough <= 3.0
                    else "약한 selectivity (3-10 dB)" if peak_to_trough <= 10.0
                    else "강한 frequency-selective (> 10 dB)"
                )

                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=f / 1e6, y=H_db, mode="lines",
                    line=dict(color="#0072B2", width=2),
                    hovertemplate="f=%{x:.2f} MHz<br>|H|=%{y:.1f} dB<extra></extra>",
                    showlegend=False,
                ))
                # 3 dB threshold for flat
                fig.add_hrect(
                    y0=-3, y1=0,
                    fillcolor="rgba(0,158,115,0.15)", line_width=0,
                    annotation_text="flat zone (±3 dB)",
                    annotation_position="top right",
                )
                fig.update_layout(
                    height=340, margin=dict(l=10, r=10, t=10, b=10),
                    xaxis=dict(title="frequency offset (MHz)",
                               gridcolor="rgba(128,128,128,0.15)"),
                    yaxis=dict(title="|H(f)| (dB, peak-normalized)",
                               gridcolor="rgba(128,128,128,0.15)"),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig, width="stretch", key="rt_hf_chart")

                mA, mB, mC = st.columns(3)
                mA.metric("Coherence BW $B_c$", f"{Bc_mhz:.1f} MHz",
                          help="$B_c \\approx 1/\\sigma_\\tau$ — 채널이 거의 평탄한 폭의 단순 추정")
                mB.metric("|H(f)| peak-to-trough", f"{peak_to_trough:.1f} dB",
                          help="이 BW 안에서 가장 강한 주파수 vs 가장 약한 주파수의 차이")
                mC.metric("판정", verdict)

                # BW-vs-Bc table
                st.markdown("**같은 채널, 다른 시스템:**")
                rows = []
                for lbl, b in _BW_PRESETS.items():
                    ratio = b / Bc_hz if np.isfinite(Bc_hz) else 0.0
                    if ratio < 0.1:
                        v = "✅ flat"
                    elif ratio < 1.0:
                        v = "🟡 거의 flat"
                    elif ratio < 3.0:
                        v = "🟠 경계 — 약한 selectivity"
                    else:
                        v = "🔴 selective"
                    rows.append(
                        f"| {lbl} | {b/1e6:.0f} MHz | {ratio:.2f}× | {v} |"
                    )
                st.markdown(
                    "| 시스템 | 대역폭 | BW / $B_c$ | 결과 |\n"
                    "|:---|:---|:---|:---|\n" + "\n".join(rows)
                )

                st.markdown("##### 그래서 OFDM 이 하는 일")
                st.markdown(
                    "5G NR 100 MHz 채널을 그대로 single-carrier 로 쓰면 selective → ISI 발생. "
                    "OFDM 은 이걸 **15/30/60/120 kHz 의 부반송파 ~수천 개** 로 쪼갬. "
                    "각 부반송파의 폭이 $B_c$ 보다 훨씬 좁으므로 그 안에서는 H 가 *flat* → "
                    "**부반송파별로 단일 곱셈만** 으로 등화 끝.  \n"
                    f"→ 이 CIR 의 경우, 15 kHz 부반송파의 폭 / $B_c$ ≈ "
                    f"{15e3 / Bc_hz:.4f} ⇒ 부반송파 한 칸 안에서 완전히 flat. "
                    "이게 5G NR 의 numerology 가 작동하는 본질입니다."
                )


# ============================================================== Animation

def _animation_dynamic_traces(frame, traj, frame_idx, moving_tx_index, mesh_lookup,
                              car_template_v=None, car_template_f=None):
    """Per-frame traces: combined paths + moving Tx + each moving object mesh
    + each spawned car's mesh."""
    sep = np.full((1, 3), np.nan)
    if frame.num_paths > 0:
        blocks = []
        for link in frame.links:
            for path in link.polylines:
                blocks.append(np.vstack([path, sep]))
        xyz = np.concatenate(blocks, axis=0)
    else:
        xyz = np.full((0, 3), np.nan)

    moving_tx = frame.tx_positions[moving_tx_index]
    traces = [
        go.Scatter3d(
            x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
            mode="lines",
            line=dict(color="#0072B2", width=2),
            name="paths", hoverinfo="skip", showlegend=False,
        ),
        go.Scatter3d(
            x=[moving_tx[0]], y=[moving_tx[1]], z=[moving_tx[2]],
            mode="markers+text",
            marker=dict(size=8, color=_tx_color(moving_tx_index), symbol="diamond"),
            text=[f"Tx {moving_tx_index}"], textposition="top center",
            name=f"Tx {moving_tx_index}", showlegend=False,
        ),
    ]
    for ot in traj.moving_objects:
        mesh = mesh_lookup.get(ot.name)
        if mesh is None:
            continue
        offset = np.asarray(ot.positions[frame_idx]) - np.asarray(ot.start_position)
        v = mesh["v"] + offset
        f = mesh["f"]
        traces.append(go.Mesh3d(
            x=v[:, 0], y=v[:, 1], z=v[:, 2],
            i=f[:, 0], j=f[:, 1], k=f[:, 2],
            color="#ff5577", opacity=0.55, flatshading=True,
            name=ot.name, showlegend=False, hoverinfo="skip",
        ))
    if car_template_v is not None and traj.cars:
        for ci, ct in enumerate(traj.cars):
            pos = np.asarray(ct.positions[frame_idx])
            v = car_template_v + pos  # template centered at origin → translate
            traces.append(go.Mesh3d(
                x=v[:, 0], y=v[:, 1], z=v[:, 2],
                i=car_template_f[:, 0], j=car_template_f[:, 1], k=car_template_f[:, 2],
                color=_TX_COLORS[(ci + 2) % len(_TX_COLORS)],
                opacity=0.7, flatshading=True,
                name=ct.name, showlegend=False, hoverinfo="skip",
            ))
    return traces


_CAM_PRESETS: dict[str, dict] = {
    "Top-down": dict(eye=dict(x=0.0, y=0.0, z=2.5),
                     up=dict(x=0, y=1, z=0)),
    "Side":     dict(eye=dict(x=2.5, y=0.0, z=0.6),
                     up=dict(x=0, y=0, z=1)),
    "Isometric":dict(eye=dict(x=1.5, y=1.5, z=1.0),
                     up=dict(x=0, y=0, z=1)),
}


def _resolve_camera(
    preset: str,
    custom_eye: tuple[float, float, float],
    custom_center: tuple[float, float, float],
) -> dict:
    if preset == "Custom":
        return dict(
            eye=dict(x=float(custom_eye[0]), y=float(custom_eye[1]), z=float(custom_eye[2])),
            center=dict(x=float(custom_center[0]), y=float(custom_center[1]), z=float(custom_center[2])),
            up=dict(x=0, y=0, z=1),
        )
    base = _CAM_PRESETS.get(preset, _CAM_PRESETS["Isometric"])
    return dict(eye=base["eye"], center=dict(x=0, y=0, z=0), up=base["up"])


def _build_animation_figure(traj, moving_tx_index, scene_name,
                            cam_preset="Isometric",
                            custom_eye=(1.5, 1.5, 1.0),
                            custom_center=(0.0, 0.0, 0.0),
                            custom_proj="perspective"):
    rxs = traj.rx_positions
    static_tx = traj.static_tx_positions
    moving_names = {ot.name for ot in traj.moving_objects}

    static_traces = []
    buildings, floors = _scene_mesh(scene_name)
    mesh_lookup = {m["name"]: m for m in buildings + floors}

    if traj.cars:
        car_template_v, car_template_f = _car_template_mesh()
    else:
        car_template_v, car_template_f = None, None
    for m in floors:
        if m["name"] in moving_names:
            continue
        v, f = m["v"], m["f"]
        static_traces.append(go.Mesh3d(
            x=v[:, 0], y=v[:, 1], z=v[:, 2],
            i=f[:, 0], j=f[:, 1], k=f[:, 2],
            color="#cccccc", opacity=0.25, flatshading=True,
            showlegend=False, hoverinfo="skip",
        ))
    for m in buildings:
        if m["name"] in moving_names:
            continue
        v, f = m["v"], m["f"]
        static_traces.append(go.Mesh3d(
            x=v[:, 0], y=v[:, 1], z=v[:, 2],
            i=f[:, 0], j=f[:, 1], k=f[:, 2],
            color=m.get("color", "#9aa6b8"), opacity=0.30, flatshading=True,
            showlegend=False, hoverinfo="skip",
        ))
    # Object trajectories — orange-pink dotted lines so the user sees where
    # each moving object came from and where it's headed.
    for ot in traj.moving_objects:
        static_traces.append(go.Scatter3d(
            x=ot.positions[:, 0], y=ot.positions[:, 1], z=ot.positions[:, 2],
            mode="lines",
            line=dict(color="#ff5577", dash="dot", width=2),
            name=f"{ot.name} trajectory", hoverinfo="skip",
        ))
    txp = traj.tx_path
    static_traces.append(go.Scatter3d(
        x=txp[:, 0], y=txp[:, 1], z=txp[:, 2],
        mode="lines", line=dict(color=_tx_color(moving_tx_index), dash="dot", width=2),
        name=f"Tx {moving_tx_index} trajectory", hoverinfo="skip",
    ))
    # Static Tx markers (other than the moving one)
    for i, t in enumerate(static_tx):
        static_traces.append(go.Scatter3d(
            x=[t[0]], y=[t[1]], z=[t[2]],
            mode="markers+text",
            marker=dict(size=8, color=_tx_color(i + 1), symbol="diamond"),
            text=[f"Tx {i+1}"], textposition="top center",
            name=f"Tx {i+1} (static)",
        ))
    for j, r in enumerate(rxs):
        static_traces.append(go.Scatter3d(
            x=[r[0]], y=[r[1]], z=[r[2]],
            mode="markers+text",
            marker=dict(size=8, color=_rx_color(j), symbol="square"),
            text=[f"Rx {j}"], textposition="top center",
            name=f"Rx {j}",
        ))

    # Add a dotted line per-car showing each car's full trajectory
    for ct in traj.cars:
        static_traces.append(go.Scatter3d(
            x=ct.positions[:, 0], y=ct.positions[:, 1], z=ct.positions[:, 2],
            mode="lines",
            line=dict(color="#aa4488", dash="dot", width=1.5),
            name=f"{ct.name} trajectory", hoverinfo="skip", showlegend=False,
        ))

    num_dynamic = 2 + len(traj.moving_objects) + len(traj.cars)
    dynamic_indices = list(range(num_dynamic))
    initial = _animation_dynamic_traces(
        traj.frames[0], traj, 0, moving_tx_index, mesh_lookup,
        car_template_v=car_template_v, car_template_f=car_template_f,
    )
    fig = go.Figure(
        data=initial + static_traces,
        frames=[
            go.Frame(
                name=f"f{i}",
                data=_animation_dynamic_traces(
                    f, traj, i, moving_tx_index, mesh_lookup,
                    car_template_v=car_template_v, car_template_f=car_template_f,
                ),
                traces=dynamic_indices,
            )
            for i, f in enumerate(traj.frames)
        ],
    )
    # Compute a fixed aspect ratio from all static geometry once. With
    # aspectmode='manual' plotly stops auto-recomputing the scene cube
    # on every frame transition, which (combined with uirevision below)
    # is what keeps the camera angle stable as you scrub frames.
    all_v = [m["v"] for m in (buildings + floors)]
    if all_v:
        stacked = np.concatenate(all_v, axis=0)
        spans = stacked.max(axis=0) - stacked.min(axis=0)
        max_span = float(spans.max()) or 1.0
        ratio = (spans / max_span).tolist()
    else:
        ratio = [1.0, 1.0, 1.0]

    # Frame timing: ~60 fps for smooth playback during the lecture.
    frame_ms = 17

    cam_cfg = _resolve_camera(cam_preset, custom_eye, custom_center)
    # uirevision encodes the preset signature so plotly snaps to the new
    # view whenever the user changes a knob, and preserves small drift
    # within identical values.
    if cam_preset == "Custom":
        cam_signature = (
            f"Custom_{custom_eye[0]:.3f}_{custom_eye[1]:.3f}_{custom_eye[2]:.3f}"
            f"__{custom_center[0]:.3f}_{custom_center[1]:.3f}_{custom_center[2]:.3f}"
            f"__{custom_proj}"
        )
    else:
        cam_signature = cam_preset
    camera_layout = dict(
        eye=cam_cfg["eye"],
        center=cam_cfg["center"],
        up=cam_cfg["up"],
        projection=dict(type=custom_proj if cam_preset == "Custom" else "perspective"),
    )
    fig.update_layout(
        height=560, margin=dict(l=0, r=0, t=10, b=80),
        uirevision=f"rt_anim__{cam_signature}",
        scene=dict(
            xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)",
            aspectmode="manual",
            aspectratio=dict(x=ratio[0], y=ratio[1], z=ratio[2]),
            camera=camera_layout,
            uirevision=f"rt_anim_3d__{cam_signature}",
        ),
        updatemenus=[{
            "type": "buttons", "showactive": False,
            "x": 0.05, "y": 0, "xanchor": "left", "yanchor": "top",
            "buttons": [
                {"label": "▶ Play", "method": "animate",
                 "args": [None, {
                     "frame": {"duration": frame_ms, "redraw": True},
                     "transition": {"duration": 0},
                     "fromcurrent": True,
                 }]},
                {"label": "⏸ Pause", "method": "animate",
                 "args": [[None], {"frame": {"duration": 0}, "mode": "immediate"}]},
            ],
        }],
        sliders=[{
            "active": 0, "x": 0.18, "y": 0, "len": 0.78,
            "currentvalue": {"prefix": "frame "},
            "transition": {"duration": 0},
            "steps": [
                {"method": "animate", "label": str(i),
                 "args": [[f"f{i}"], {
                     "frame": {"duration": 0, "redraw": True},
                     "transition": {"duration": 0},
                     "mode": "immediate",
                 }]}
                for i in range(traj.num_frames)
            ],
        }],
    )
    return fig


with tab_anim:
    st.subheader("Tx 이동 시나리오")
    st.caption("이동할 Tx 인덱스를 정한 뒤 끝 위치와 frame 수를 결정 → ▶ 실행. "
               "선택된 Tx 만 움직이고 다른 Tx 와 모든 Rx 는 정지 상태입니다.")

    tx_static = st.toggle(
        "Tx 정지 (차량만 이동)",
        value=False, key="rt_anim_tx_static",
        help="켜면 Tx 는 사이드바 위치에 고정됩니다 — 트래픽 효과만 보고 싶을 때 유용.",
    )
    moving_idx = st.selectbox(
        "Moving Tx", range(st.session_state["rt_num_tx"]),
        format_func=lambda i: f"Tx {i}", key="rt_anim_moving",
        disabled=tx_static,
    )
    start = tx_positions[moving_idx]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        end_x = st.number_input(
            "End X", value=float(start[0] + 30.0), step=1.0, key="rt_anim_end_x",
            disabled=tx_static,
        )
    with c2:
        end_y = st.number_input(
            "End Y", value=float(start[1]), step=1.0, key="rt_anim_end_y",
            disabled=tx_static,
        )
    with c3:
        end_z = st.number_input(
            "End Z", value=float(start[2]), step=0.5, key="rt_anim_end_z",
            disabled=tx_static,
        )
    with c4:
        n_frames = st.select_slider(
            "Frames", options=[5, 10, 20, 30, 60, 120, 240], value=30,
            key="rt_anim_frames",
            help="60 fps 재생이라 60 프레임 = 1 초. 더 많은 프레임은 path tracing 시간이 길어집니다.",
        )

    with st.expander("Traffic demo · 개별 차량 시뮬레이션 (선택)", expanded=False):
        st.caption(
            "low_poly_car 인스턴스를 N대 spawn 해서 다차선·다속도로 이동시킵니다. "
            "도로가 길어지면 자동으로 차선 수가 늘어 차량이 겹치지 않습니다 (~5 m 차길이 + ~8 m 간격)."
        )
        traffic_on = st.toggle(
            "차량 트래픽 생성", value=False, key="rt_traffic_on",
            help="켜면 spawn 된 차량들이 path tracing 에 모두 들어갑니다 (시간 비례).",
        )
        if traffic_on:
            trow1 = st.columns([1.2, 1])
            with trow1[0]:
                traffic_pat = st.radio(
                    "패턴", options=["two-way", "one-way"], horizontal=True,
                    key="rt_traffic_pattern",
                )
            with trow1[1]:
                traffic_span = st.select_slider(
                    "도로 길이 (m)",
                    options=[40, 60, 100, 160, 240, 400, 800],
                    value=100, key="rt_traffic_span",
                )
            max_n = max_cars_for_road(float(traffic_span))
            max_n = min(max_n, 200)
            traffic_n = st.slider(
                "차량 수",
                min_value=2, max_value=max(max_n, 4),
                value=min(max_n, 8), step=1, key="rt_traffic_n",
                help=f"이 도로 길이에서 충돌없이 배치 가능한 최대치는 ~{max_n} 대.",
            )
            trow2 = st.columns(2)
            with trow2[0]:
                traffic_speed_lo = st.slider(
                    "최저 속도 (m/궤적)", 5, 100, 15, 5, key="rt_traffic_speed_lo",
                )
            with trow2[1]:
                traffic_speed_hi = st.slider(
                    "최고 속도 (m/궤적)", 10, 200, 60, 5, key="rt_traffic_speed_hi",
                )
            if traffic_speed_hi <= traffic_speed_lo:
                traffic_speed_hi = traffic_speed_lo + 5
            st.caption(
                "도로 위치 / 방향: scene 의 도로가 원점·X축이 아닐 때 "
                "(Munich, SF 등) 중심점과 각도로 traffic 을 그 도로에 맞춰 배치합니다."
            )
            trow3 = st.columns(3)
            with trow3[0]:
                traffic_cx = st.number_input(
                    "Center X", value=0.0, step=5.0, key="rt_traffic_cx",
                )
            with trow3[1]:
                traffic_cy = st.number_input(
                    "Center Y", value=0.0, step=5.0, key="rt_traffic_cy",
                )
            with trow3[2]:
                traffic_angle = st.slider(
                    "Angle (°)", 0, 359, 0, 5, key="rt_traffic_angle",
                    help="0° = +X 방향, 90° = +Y, 180° = -X, …",
                )
            traffic_specs = traffic_pattern(
                num_cars=int(traffic_n),
                pattern=str(traffic_pat),
                street_length_m=float(traffic_span),
                street_center_xy=(float(traffic_cx), float(traffic_cy)),
                street_angle_deg=float(traffic_angle),
                speed_range_ms=(float(traffic_speed_lo), float(traffic_speed_hi)),
                seed=0,
            )
            st.caption(
                f"📦 spawn 예정: {len(traffic_specs)} 대 · "
                f"속도 {traffic_speed_lo}~{traffic_speed_hi} m/궤적 · "
                f"중심 ({traffic_cx:g}, {traffic_cy:g}) · 각도 {traffic_angle}°"
            )
        else:
            traffic_specs = []

    with st.expander("Moving scene objects (선택)", expanded=False):
        st.caption(
            "z_max < 5 m 인 낮은 scatter (자동차 등) 들만 후보로 노출합니다. "
            "선택한 object 들은 모두 같은 방향·거리로 함께 이동합니다."
        )
        try:
            movable_pairs = _movable_objects(scene_name)
        except Exception as e:
            movable_pairs = []
            st.warning(f"scene object 를 불러오지 못했어요: {e}")
        movable_names = [name for name, _ in movable_pairs]
        obj_lookup = dict(movable_pairs)

        if not movable_names:
            st.info("이 scene 에는 이동시킬 만한 낮은 object 가 없습니다.")
            selected_names: list[str] = []
            obj_dir = "+X"
            obj_dist = 30
        else:
            # Scene-namespaced key so changing scene drops stale selections.
            selected_names = st.multiselect(
                "이동시킬 object",
                options=movable_names, default=[],
                key=f"rt_anim_moving_objs__{scene_name}",
            )
            ccol1, ccol2 = st.columns([2, 3])
            with ccol1:
                obj_dir = st.radio(
                    "Direction",
                    options=["+X", "-X", "+Y", "-Y"], horizontal=True,
                    key="rt_anim_obj_dir",
                )
            with ccol2:
                obj_dist = st.select_slider(
                    "Distance (m)",
                    options=[5, 10, 20, 30, 50, 100], value=30,
                    key="rt_anim_obj_dist",
                )

        dir_vec = {
            "+X": (obj_dist, 0.0, 0.0), "-X": (-obj_dist, 0.0, 0.0),
            "+Y": (0.0, obj_dist, 0.0), "-Y": (0.0, -obj_dist, 0.0),
        }[obj_dir]
        moving_specs: list[MovingObject] = []
        for name in selected_names:
            start_pos = obj_lookup.get(name, (0.0, 0.0, 0.0))
            end = (
                float(start_pos[0]) + dir_vec[0],
                float(start_pos[1]) + dir_vec[1],
                float(start_pos[2]) + dir_vec[2],
            )
            moving_specs.append(MovingObject(name=name, end_position=end))

    run_anim = st.button(
        "▶ Run trajectory", type="primary", key="rt_anim_run", width="stretch",
    )

    if run_anim:
        other_tx = [p for i, p in enumerate(tx_positions) if i != moving_idx]
        if tx_static:
            tx_start_p = tuple(start)
            tx_end_p = tuple(start)
        else:
            tx_start_p = tuple(start)
            tx_end_p = (float(end_x), float(end_y), float(end_z))
        with st.spinner(f"Tracing {int(n_frames)} keyframes…"):
            traj = trace_trajectory(
                scene_name,
                tx_start=tx_start_p,
                tx_end=tx_end_p,
                rx_positions=rx_positions,
                other_tx_positions=other_tx,
                moving_tx_index=int(moving_idx),
                moving_objects=moving_specs if moving_specs else None,
                cars=traffic_specs if traffic_specs else None,
                num_frames=int(n_frames),
                max_depth=int(max_depth),
                frequency_hz=float(freq_hz),
            )
        st.session_state["rt_anim_result"] = traj
        st.session_state["rt_anim_scene"] = scene_name
        st.session_state["rt_anim_moving_idx"] = int(moving_idx)

    saved = st.session_state.get("rt_anim_result")
    saved_scene = st.session_state.get("rt_anim_scene")
    if saved is None:
        st.info("끝 위치와 frame 수를 정한 뒤 **▶ Run trajectory** 를 누르면 애니메이션이 만들어집니다.")
    elif saved_scene != scene_name:
        st.warning("현재 scene 이 저장된 trajectory 의 scene 과 달라요. 다시 ▶ Run trajectory 를 눌러주세요.")
    else:
        # Camera controls live next to the figure they affect.
        st.divider()
        cam_preset = st.radio(
            "Camera preset",
            options=["Top-down", "Side", "Isometric", "Custom"],
            index=2, horizontal=True, key="rt_anim_cam_preset",
            help="frame 전환 시 시점이 reset 되는 plotly 한계 때문에 preset 으로 고정합니다. "
                 "Custom 으로 eye/center/projection 직접 조정 가능.",
        )
        if cam_preset == "Custom":
            with st.expander("Custom camera 정밀 조정", expanded=True):
                eye_cols = st.columns(3)
                with eye_cols[0]:
                    st.number_input(
                        "eye_x", value=1.5, step=0.1, format="%.2f",
                        key="rt_anim_cam_eye_x",
                        help="카메라 위치 X. eye 의 |거리| 가 작을수록 zoom-in.",
                    )
                with eye_cols[1]:
                    st.number_input(
                        "eye_y", value=1.5, step=0.1, format="%.2f",
                        key="rt_anim_cam_eye_y",
                    )
                with eye_cols[2]:
                    st.number_input(
                        "eye_z", value=1.0, step=0.1, format="%.2f",
                        key="rt_anim_cam_eye_z",
                    )
                ctr_cols = st.columns(3)
                with ctr_cols[0]:
                    st.number_input(
                        "center_x", value=0.0, step=0.1, format="%.2f",
                        key="rt_anim_cam_ctr_x",
                        help="카메라가 *바라보는* 점의 X (default 0). 시야 중심 이동.",
                    )
                with ctr_cols[1]:
                    st.number_input(
                        "center_y", value=0.0, step=0.1, format="%.2f",
                        key="rt_anim_cam_ctr_y",
                    )
                with ctr_cols[2]:
                    st.number_input(
                        "center_z", value=0.0, step=0.1, format="%.2f",
                        key="rt_anim_cam_ctr_z",
                    )
                st.radio(
                    "Projection",
                    options=["perspective", "orthographic"],
                    horizontal=True, index=0, key="rt_anim_cam_proj",
                    help="orthographic 은 원근감 없이 평행 투영 — 거리감 없는 도면 스타일.",
                )

        custom_eye = (
            float(st.session_state.get("rt_anim_cam_eye_x", 1.5)),
            float(st.session_state.get("rt_anim_cam_eye_y", 1.5)),
            float(st.session_state.get("rt_anim_cam_eye_z", 1.0)),
        )
        custom_center = (
            float(st.session_state.get("rt_anim_cam_ctr_x", 0.0)),
            float(st.session_state.get("rt_anim_cam_ctr_y", 0.0)),
            float(st.session_state.get("rt_anim_cam_ctr_z", 0.0)),
        )
        custom_proj = str(st.session_state.get("rt_anim_cam_proj", "perspective"))

        st.plotly_chart(
            _build_animation_figure(
                saved,
                st.session_state.get("rt_anim_moving_idx", 0),
                scene_name,
                cam_preset=cam_preset,
                custom_eye=custom_eye,
                custom_center=custom_center,
                custom_proj=custom_proj,
            ),
            width="stretch", key="rt_anim_chart",
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("Frames", saved.num_frames)
        c2.metric("Path range",
                  f"{min(f.num_paths for f in saved.frames)} → {max(f.num_paths for f in saved.frames)}")
        c3.metric("Tx travel",
                  f"{np.linalg.norm(saved.tx_path[-1] - saved.tx_path[0]):.1f} m")
