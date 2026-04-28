"""Session-4 demo: Sionna RT — Mitsuba scene, path tracing, coverage map.

The page calls ``trace_paths`` and ``compute_coverage`` (both numpy-out)
through ``@st.cache_data`` so dragging Tx/Rx sliders only recomputes when
inputs change. The 3D path view uses plotly Scatter3d with NaN separators;
the coverage map uses plotly imshow.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.rt.click import update_for_click
from src.rt.coverage import compute_coverage
from src.rt.geometry import extract_scene_geometry
from src.rt.scenes import AVAILABLE_SCENES, trace_paths
from src.rt.trajectory import trace_trajectory


st.set_page_config(page_title="Ray Tracing | Sionna Lecture", page_icon="🏙️", layout="wide")

st.title("🏙️ Sionna RT")
st.caption("세션 4 — Mitsuba scene · path tracing · coverage map · CIR 추출")


# --- cached compute --------------------------------------------------------

@st.cache_data(show_spinner="Path tracing…")
def _trace(scene_name, tx, rx, max_depth, freq_hz):
    return trace_paths(
        scene_name, tuple(tx), tuple(rx),
        max_depth=int(max_depth),
        frequency_hz=float(freq_hz),
    )


@st.cache_data(show_spinner="Computing coverage…")
def _coverage(scene_name, tx, max_depth, freq_hz, cell_size):
    return compute_coverage(
        scene_name, tuple(tx),
        max_depth=int(max_depth),
        frequency_hz=float(freq_hz),
        cell_size_m=tuple(cell_size),
    )


@st.cache_data(show_spinner="Loading scene mesh…")
def _scene_mesh(scene_name):
    """Return ``(building_meshes, floor_meshes)`` as plain dicts of numpy arrays."""
    out_b: list[dict] = []
    out_f: list[dict] = []
    for m in extract_scene_geometry(scene_name):
        bucket = out_f if m.kind == "floor" else out_b
        bucket.append({"name": m.name, "v": m.vertices, "f": m.faces})
    return out_b, out_f


# Process any pending Coverage-map click *before* the Tx/Rx sliders run, so
# the slider widgets pick up the new session-state values on this rerun.
_click_updates = update_for_click(
    st.session_state.get("rt_cov_chart"),
    target=st.session_state.get("rt_click_target", "Tx"),
    last_sig=st.session_state.get("_rt_last_click_sig"),
)
for _k, _v in _click_updates.items():
    st.session_state[_k] = _v


# --- sidebar ---------------------------------------------------------------

with st.sidebar:
    st.subheader("Scene")
    scene_name = st.selectbox(
        "Bundled scene",
        list(AVAILABLE_SCENES),
        format_func=lambda n: AVAILABLE_SCENES[n],
        index=0,
        key="rt_scene",
    )
    freq_ghz = st.slider("Frequency (GHz)", 1.0, 60.0, 3.5, 0.5, key="rt_freq")

    st.subheader("Tx / Rx")
    st.radio(
        "Coverage 맵 클릭 → 옮길 대상",
        options=["Tx", "Rx"], index=0, horizontal=True,
        key="rt_click_target",
        help="Coverage Map 탭의 히트맵에서 셀을 클릭하면 X/Y 좌표가 여기 선택된 단말로 들어갑니다.",
    )
    tx_x = st.slider("Tx X", -150.0, 150.0, -25.0, 1.0, key="rt_tx_x")
    tx_y = st.slider("Tx Y", -150.0, 150.0, 0.1, 1.0, key="rt_tx_y")
    tx_z = st.slider("Tx Z", 0.5, 60.0, 25.0, 0.5, key="rt_tx_z")
    rx_x = st.slider("Rx X", -150.0, 150.0, 25.0, 1.0, key="rt_rx_x")
    rx_y = st.slider("Rx Y", -150.0, 150.0, 0.1, 1.0, key="rt_rx_y")
    rx_z = st.slider("Rx Z", 0.5, 60.0, 1.5, 0.5, key="rt_rx_z")

    st.subheader("Solver")
    max_depth = st.slider("Max bounces", 1, 5, 3, 1, key="rt_depth")
    cell_size = st.select_slider(
        "Coverage cell size (m)",
        options=[0.5, 1.0, 2.0, 5.0], value=1.0,
        key="rt_cell",
    )
    show_floor_rss = st.checkbox(
        "3D 바닥에 coverage 표시", value=True, key="rt_floor_rss",
        help="3D Paths 탭에서 바닥 평면을 RSS 히트맵으로 칠합니다.",
    )


tx_pos = (tx_x, tx_y, tx_z)
rx_pos = (rx_x, rx_y, rx_z)
freq_hz = freq_ghz * 1e9


# --- tabs ------------------------------------------------------------------

tab_paths, tab_cov, tab_cir, tab_anim = st.tabs([
    "🌐 3D Paths",
    "🗺️ Coverage Map",
    "📈 CIR",
    "🎬 Animation",
])

paths_res = _trace(scene_name, tx_pos, rx_pos, max_depth, freq_hz)


# ============================================================== 3D Paths

with tab_paths:
    st.caption(
        f"{paths_res.num_paths} paths found from Tx → Rx · "
        f"max-depth = {paths_res.max_depth} · "
        f"freq = {paths_res.frequency_hz/1e9:.1f} GHz"
    )

    if paths_res.num_paths == 0:
        st.warning("이 Tx/Rx 조합에서는 광선이 도달하지 못했습니다. 위치를 조정해 보세요.")
    else:
        # Color paths by number of bounces (interactions = valid_len - 2)
        bounces = paths_res.polyline_valid_lengths - 2
        max_b = max(int(bounces.max()), 1)
        palette = ["#ff6b6b", "#0072B2", "#009E73", "#D55E00", "#CC79A7"]

        fig = go.Figure()

        # Scene meshes — buildings always; floor is replaced by the coverage
        # RSS surface when the floor-coverage toggle is on.
        buildings, floors = _scene_mesh(scene_name)

        if show_floor_rss:
            cov_floor = _coverage(scene_name, tx_pos, max_depth, freq_hz, (cell_size, cell_size))
            H, W = cov_floor.shape
            x_min, x_max, y_min, y_max = cov_floor.extent
            x_axis = np.linspace(x_min, x_max, W)
            y_axis = np.linspace(y_min, y_max, H)
            z_plane = np.full((H, W), cov_floor.measurement_height_m, dtype=np.float32)

            finite_mask = np.isfinite(cov_floor.rss_db)
            if finite_mask.any():
                vmin = float(np.nanpercentile(cov_floor.rss_db, 5))
                vmax = float(np.nanmax(cov_floor.rss_db))
            else:
                vmin, vmax = -100.0, -50.0
            fig.add_trace(go.Surface(
                x=x_axis, y=y_axis, z=z_plane,
                surfacecolor=cov_floor.rss_db,
                colorscale="Viridis",
                cmin=vmin, cmax=vmax,
                opacity=0.85,
                showscale=True,
                colorbar=dict(title="RSS (dB)", x=0.02, xanchor="left", thickness=12, len=0.6),
                name="coverage",
                hoverinfo="skip",
            ))
        else:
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
                color="#9aa6b8", opacity=0.30, flatshading=True,
                name=m["name"], showlegend=False, hoverinfo="skip",
            ))

        for b in range(max_b + 1):
            mask = bounces == b
            if not mask.any():
                continue
            pls = paths_res.polylines[mask]
            sep = np.full((1, 3), np.nan)
            xyz_blocks = []
            for path in pls:
                # Trim trailing NaN rows beyond valid length
                xyz_blocks.append(np.vstack([path, sep]))
            xyz = np.concatenate(xyz_blocks, axis=0)
            label = "LOS (direct)" if b == 0 else f"{b}-bounce"
            fig.add_trace(go.Scatter3d(
                x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
                mode="lines",
                line=dict(width=4 if b == 0 else 2,
                          color=palette[b % len(palette)]),
                name=label,
                opacity=0.9 if b == 0 else 0.6,
                hoverinfo="skip",
            ))

        # Tx / Rx markers
        fig.add_trace(go.Scatter3d(
            x=[tx_pos[0]], y=[tx_pos[1]], z=[tx_pos[2]],
            mode="markers+text",
            marker=dict(size=8, color="#ff8800", symbol="diamond"),
            text=["Tx"], textposition="top center",
            name="Tx",
        ))
        fig.add_trace(go.Scatter3d(
            x=[rx_pos[0]], y=[rx_pos[1]], z=[rx_pos[2]],
            mode="markers+text",
            marker=dict(size=8, color="#00aaff", symbol="square"),
            text=["Rx"], textposition="top center",
            name="Rx",
        ))

        fig.update_layout(
            height=560,
            margin=dict(l=0, r=0, t=10, b=0),
            scene=dict(
                xaxis_title="X (m)",
                yaxis_title="Y (m)",
                zaxis_title="Z (m)",
                aspectmode="data",
                # uirevision keeps the camera/zoom/rotation across re-renders
                # as long as the value is unchanged — survives slider tweaks.
                uirevision="rt_paths_3d",
            ),
            legend=dict(yanchor="top", y=0.98, xanchor="right", x=0.98),
        )
        st.plotly_chart(fig, width="stretch", key="rt_paths_chart")


# =============================================================== Coverage

with tab_cov:
    cov = _coverage(scene_name, tx_pos, max_depth, freq_hz, (cell_size, cell_size))
    finite = np.isfinite(cov.rss_db)
    if not finite.any():
        st.warning("커버리지 셀이 모두 그림자입니다. Tx 위치를 바꿔보세요.")
    else:
        rss = np.where(finite, cov.rss_db, np.nan)
        floor = float(np.nanpercentile(rss, 5))
        ceil = float(np.nanmax(rss))
        x_min, x_max, y_min, y_max = cov.extent
        H, W = cov.shape

        fig = go.Figure(go.Heatmap(
            z=rss,
            x=np.linspace(x_min, x_max, W),
            y=np.linspace(y_min, y_max, H),
            colorscale="Viridis",
            zmin=floor, zmax=ceil,
            colorbar=dict(title="RSS (dB)"),
            hovertemplate="x=%{x:.1f} m<br>y=%{y:.1f} m<br>RSS=%{z:.1f} dB<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=[tx_pos[0]], y=[tx_pos[1]],
            mode="markers+text",
            marker=dict(symbol="star", size=18, color="#ff8800",
                        line=dict(color="black", width=1)),
            text=["Tx"], textposition="top center",
            name="Tx", showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=[rx_pos[0]], y=[rx_pos[1]],
            mode="markers+text",
            marker=dict(symbol="square", size=14, color="#00aaff",
                        line=dict(color="black", width=1)),
            text=["Rx"], textposition="top center",
            name="Rx", showlegend=False,
        ))
        fig.update_layout(
            height=520,
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(title="X (m)", scaleanchor="y"),
            yaxis=dict(title="Y (m)"),
            # 2D zoom/pan persists across reruns triggered by clicks elsewhere.
            uirevision="rt_coverage_2d",
        )
        st.caption(
            f"히트맵의 셀을 클릭하면 그 (X, Y) 좌표가 사이드바의 **{st.session_state.get('rt_click_target', 'Tx')}** 슬라이더로 들어갑니다."
        )
        st.plotly_chart(
            fig, width="stretch",
            on_select="rerun",
            selection_mode="points",
            key="rt_cov_chart",
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Cells", f"{H} × {W}")
        c2.metric("Cell size", f"{cov.cell_size_m[0]:g} m")
        c3.metric("RSS peak", f"{ceil:.1f} dB")
        c4.metric("Shadow cells", f"{int((~finite).sum()):,} / {finite.size:,}")


# =================================================================== CIR

with tab_cir:
    if paths_res.num_paths == 0:
        st.warning("표시할 경로가 없습니다.")
    else:
        powers_db = 10.0 * np.log10(np.maximum(paths_res.cir_powers, 1e-30))
        floor = float(np.percentile(powers_db, 5)) - 5.0

        fig = go.Figure()
        for tau, p_db in zip(paths_res.cir_delays_ns, powers_db):
            fig.add_trace(go.Scatter(
                x=[tau, tau], y=[floor, p_db],
                mode="lines",
                line=dict(color="#0072B2", width=2),
                showlegend=False, hoverinfo="skip",
            ))
        fig.add_trace(go.Scatter(
            x=paths_res.cir_delays_ns, y=powers_db,
            mode="markers",
            marker=dict(color="#0072B2", size=8),
            name="paths",
            hovertemplate="τ=%{x:.2f} ns<br>|a|²=%{y:.1f} dB<extra></extra>",
        ))
        fig.update_layout(
            height=440,
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(title="delay (ns)"),
            yaxis=dict(title="|a|² (dB)"),
            showlegend=False,
        )
        st.plotly_chart(fig, width="stretch")

        c1, c2, c3 = st.columns(3)
        los_idx = int(np.argmin(paths_res.cir_delays_s))
        rms_delay = float(np.sqrt(
            np.average(
                (paths_res.cir_delays_s - paths_res.cir_delays_s[los_idx]) ** 2,
                weights=paths_res.cir_powers,
            )
        )) * 1e9
        c1.metric("Paths", paths_res.num_paths)
        c2.metric("LOS delay", f"{paths_res.cir_delays_ns[los_idx]:.2f} ns")
        c3.metric("RMS delay spread", f"{rms_delay:.2f} ns")

        with st.expander("Path 별 정보 표"):
            import pandas as pd  # only loaded when expanded
            df = pd.DataFrame({
                "delay (ns)": paths_res.cir_delays_ns,
                "|a|² (dB)": powers_db,
                "interactions": paths_res.polyline_valid_lengths - 2,
            }).sort_values("delay (ns)").reset_index(drop=True)
            st.dataframe(df, width="stretch")


# ============================================================== Animation

def _animation_dynamic_traces(frame, scene_name):
    """Per-frame traces (paths combined into one Scatter3d, plus Tx marker)."""
    if frame.num_paths > 0:
        sep = np.full((1, 3), np.nan)
        blocks = [np.vstack([path, sep]) for path in frame.polylines]
        xyz = np.concatenate(blocks, axis=0)
    else:
        xyz = np.full((0, 3), np.nan)
    return [
        go.Scatter3d(
            x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
            mode="lines",
            line=dict(color="#0072B2", width=2),
            name="paths", hoverinfo="skip", showlegend=False,
        ),
        go.Scatter3d(
            x=[frame.tx_position[0]],
            y=[frame.tx_position[1]],
            z=[frame.tx_position[2]],
            mode="markers+text",
            marker=dict(size=8, color="#ff8800", symbol="diamond"),
            text=["Tx"], textposition="top center",
            name="Tx", showlegend=False,
        ),
    ]


def _build_animation_figure(traj, scene_name):
    buildings, floors = _scene_mesh(scene_name)
    rx = traj.rx_position

    # Static traces — buildings + floor + Tx-path polyline + Rx marker.
    static_traces = []
    for m in floors:
        v, f = m["v"], m["f"]
        static_traces.append(go.Mesh3d(
            x=v[:, 0], y=v[:, 1], z=v[:, 2],
            i=f[:, 0], j=f[:, 1], k=f[:, 2],
            color="#cccccc", opacity=0.25, flatshading=True,
            showlegend=False, hoverinfo="skip",
        ))
    for m in buildings:
        v, f = m["v"], m["f"]
        static_traces.append(go.Mesh3d(
            x=v[:, 0], y=v[:, 1], z=v[:, 2],
            i=f[:, 0], j=f[:, 1], k=f[:, 2],
            color="#9aa6b8", opacity=0.30, flatshading=True,
            showlegend=False, hoverinfo="skip",
        ))
    txp = traj.tx_path
    static_traces.append(go.Scatter3d(
        x=txp[:, 0], y=txp[:, 1], z=txp[:, 2],
        mode="lines", line=dict(color="#ff8800", dash="dot", width=2),
        name="Tx trajectory", hoverinfo="skip",
    ))
    static_traces.append(go.Scatter3d(
        x=[rx[0]], y=[rx[1]], z=[rx[2]],
        mode="markers+text",
        marker=dict(size=8, color="#00aaff", symbol="square"),
        text=["Rx"], textposition="top center",
        name="Rx",
    ))

    initial = _animation_dynamic_traces(traj.frames[0], scene_name)
    fig = go.Figure(
        data=initial + static_traces,
        frames=[
            go.Frame(
                name=f"f{i}",
                data=_animation_dynamic_traces(f, scene_name),
                traces=[0, 1],  # update only the dynamic two
            )
            for i, f in enumerate(traj.frames)
        ],
    )
    fig.update_layout(
        height=560,
        margin=dict(l=0, r=0, t=10, b=80),
        scene=dict(
            xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)",
            aspectmode="data",
            # Keep camera state across frame transitions — without this,
            # plotly's animate method snaps back to the default view on
            # every frame change.
            uirevision="rt_anim_3d",
        ),
        updatemenus=[{
            "type": "buttons",
            "showactive": False,
            "x": 0.05, "y": 0,
            "xanchor": "left", "yanchor": "top",
            "buttons": [
                {"label": "▶ Play", "method": "animate",
                 "args": [None, {"frame": {"duration": 500, "redraw": True}, "fromcurrent": True}]},
                {"label": "⏸ Pause", "method": "animate",
                 "args": [[None], {"frame": {"duration": 0}, "mode": "immediate"}]},
            ],
        }],
        sliders=[{
            "active": 0,
            "x": 0.18, "y": 0, "len": 0.78,
            "currentvalue": {"prefix": "frame "},
            "steps": [
                {"method": "animate", "label": str(i),
                 "args": [[f"f{i}"], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}]}
                for i in range(traj.num_frames)
            ],
        }],
    )
    return fig


with tab_anim:
    st.subheader("Tx 이동 시나리오")
    st.caption("시작 위치 = 사이드바의 현재 Tx. 끝 위치와 프레임 수를 정한 뒤 ▶ 실행.")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        end_x = st.number_input("End X", value=float(tx_pos[0] + 30.0), step=1.0, key="rt_anim_end_x")
    with c2:
        end_y = st.number_input("End Y", value=float(tx_pos[1]), step=1.0, key="rt_anim_end_y")
    with c3:
        end_z = st.number_input("End Z", value=float(tx_pos[2]), step=0.5, key="rt_anim_end_z")
    with c4:
        n_frames = st.select_slider(
            "Frames", options=[3, 5, 10, 15, 20], value=10, key="rt_anim_frames",
        )
    run_anim = st.button(
        "▶ Run trajectory", type="primary", key="rt_anim_run", width="stretch",
    )

    if run_anim:
        with st.spinner(f"Tracing {int(n_frames)} keyframes…"):
            traj = trace_trajectory(
                scene_name,
                tx_start=tuple(tx_pos),
                tx_end=(float(end_x), float(end_y), float(end_z)),
                rx_position=tuple(rx_pos),
                num_frames=int(n_frames),
                max_depth=int(max_depth),
                frequency_hz=float(freq_hz),
            )
        st.session_state["rt_anim_result"] = traj
        st.session_state["rt_anim_scene"] = scene_name

    saved = st.session_state.get("rt_anim_result")
    saved_scene = st.session_state.get("rt_anim_scene")
    if saved is None:
        st.info("끝 위치와 frame 수를 정한 뒤 **▶ Run trajectory** 를 누르면 애니메이션이 만들어집니다.")
    elif saved_scene != scene_name:
        st.warning("현재 scene 이 저장된 trajectory 의 scene 과 달라요. 다시 ▶ Run trajectory 를 눌러주세요.")
    else:
        st.plotly_chart(
            _build_animation_figure(saved, scene_name),
            width="stretch", key="rt_anim_chart",
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("Frames", saved.num_frames)
        c2.metric("Path range", f"{min(f.num_paths for f in saved.frames)} → {max(f.num_paths for f in saved.frames)}")
        c3.metric("Tx travel",
                  f"{np.linalg.norm(saved.tx_path[-1] - saved.tx_path[0]):.1f} m")
