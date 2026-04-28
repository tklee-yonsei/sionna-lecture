"""Session-4 demo: Sionna RT — multi-Tx / multi-Rx scenes, path tracing, coverage.

Sidebar lets users grow / shrink the Tx and Rx fleets dynamically. All
heavy computations (`trace_paths`, `compute_coverage`, `extract_scene_geometry`,
`trace_trajectory`) are wrapped in ``@st.cache_data`` so adjusting one
endpoint only recomputes when its inputs change.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.rt.click import update_for_click
from src.rt.coverage import compute_coverage
from src.rt.geometry import extract_scene_geometry, movable_objects
from src.rt.scenes import AVAILABLE_SCENES, list_scene_objects, trace_paths
from src.rt.traffic import CarSpec, traffic_pattern
from src.rt.trajectory import MovingObject, trace_trajectory


# Tab-stable colour palettes
_TX_COLORS = ["#ff8800", "#ffd000", "#ff5566", "#cc66ff", "#33aa33"]
_RX_COLORS = ["#00aaff", "#33ccaa", "#5577dd", "#ee77aa", "#999999"]
_BOUNCE_PALETTE = ["#ff6b6b", "#0072B2", "#009E73", "#D55E00", "#CC79A7"]


def _tx_color(i: int) -> str:
    return _TX_COLORS[i % len(_TX_COLORS)]


def _rx_color(j: int) -> str:
    return _RX_COLORS[j % len(_RX_COLORS)]


st.set_page_config(page_title="Ray Tracing | Sionna Lecture", page_icon="🏙️", layout="wide")

st.title("🏙️ Sionna RT")
st.caption("세션 4 — Mitsuba scene · path tracing · coverage map · CIR 추출 · Animation")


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
        bucket.append({"name": m.name, "v": m.vertices, "f": m.faces})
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


with st.sidebar:
    st.subheader("Scene")
    scene_name = st.selectbox(
        "Bundled scene",
        list(AVAILABLE_SCENES),
        format_func=lambda n: AVAILABLE_SCENES[n],
        index=0, key="rt_scene",
    )
    freq_ghz = st.slider("Frequency (GHz)", 1.0, 60.0, 3.5, 0.5, key="rt_freq")

    st.subheader(f"Transmitters ({st.session_state['rt_num_tx']})")
    btx_add, btx_rm = st.columns(2)
    if btx_add.button("➕ Add Tx", use_container_width=True, key="rt_tx_add"):
        st.session_state["rt_num_tx"] += 1
        st.rerun()
    if btx_rm.button("➖ Remove last", use_container_width=True, key="rt_tx_rm",
                     disabled=st.session_state["rt_num_tx"] <= 1):
        st.session_state["rt_num_tx"] -= 1
        st.rerun()
    tx_positions = [_render_endpoint_block("tx", i, "Tx") for i in range(st.session_state["rt_num_tx"])]

    st.subheader(f"Receivers ({st.session_state['rt_num_rx']})")
    brx_add, brx_rm = st.columns(2)
    if brx_add.button("➕ Add Rx", use_container_width=True, key="rt_rx_add"):
        st.session_state["rt_num_rx"] += 1
        st.rerun()
    if brx_rm.button("➖ Remove last", use_container_width=True, key="rt_rx_rm",
                     disabled=st.session_state["rt_num_rx"] <= 1):
        st.session_state["rt_num_rx"] -= 1
        st.rerun()
    rx_positions = [_render_endpoint_block("rx", j, "Rx") for j in range(st.session_state["rt_num_rx"])]

    st.subheader("Click target")
    click_options = (
        [f"Tx {i}" for i in range(st.session_state["rt_num_tx"])]
        + [f"Rx {j}" for j in range(st.session_state["rt_num_rx"])]
    )
    if st.session_state.get("rt_click_target") not in click_options:
        st.session_state["rt_click_target"] = click_options[0]
    st.selectbox(
        "Coverage 맵 클릭 → 옮길 대상",
        options=click_options, key="rt_click_target",
        help="Coverage Map 탭에서 셀을 클릭하면 (X, Y) 가 여기 선택된 단말로 들어갑니다.",
    )

    st.subheader("Solver")
    max_depth = st.slider("Max bounces", 1, 5, 3, 1, key="rt_depth")
    cell_size = st.select_slider(
        "Coverage cell size (m)",
        options=[0.5, 1.0, 2.0, 5.0], value=1.0,
        key="rt_cell",
    )
    show_floor_rss = st.checkbox(
        "3D 바닥에 coverage 표시", value=True, key="rt_floor_rss",
        help="3D Paths 탭에서 바닥 평면을 best-server RSS 히트맵으로 칠합니다.",
    )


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
            color="#9aa6b8", opacity=0.30, flatshading=True,
            name=m["name"], showlegend=False, hoverinfo="skip",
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


# =============================================================== Coverage

with tab_cov:
    cov = _coverage(scene_name, tx_positions_t, max_depth, freq_hz, (cell_size, cell_size))

    view_options = ["Best server (max)"] + [f"Tx {i} only" for i in range(cov.num_tx)]
    if cov.num_tx > 1:
        view_options.append("Best-server index")
    cov_view = st.radio(
        "View", options=view_options, horizontal=True, key="rt_cov_view",
    )

    if cov_view == "Best server (max)":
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


def _build_animation_figure(traj, moving_tx_index, scene_name):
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
            color="#9aa6b8", opacity=0.30, flatshading=True,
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

    fig.update_layout(
        height=560, margin=dict(l=0, r=0, t=10, b=80),
        # Layout-level uirevision is the supported way to keep ANY UI state
        # across data updates. Use ONE constant string for this whole figure.
        uirevision="rt_anim_constant",
        scene=dict(
            xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)",
            aspectmode="manual",
            aspectratio=dict(x=ratio[0], y=ratio[1], z=ratio[2]),
            # Explicit camera: gives uirevision something concrete to latch
            # onto. Without this, plotly auto-fits per frame and the
            # 'preserve UI state' contract has nothing to preserve.
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.0),
                center=dict(x=0, y=0, z=0),
                up=dict(x=0, y=0, z=1),
            ),
            uirevision="rt_anim_constant",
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

    moving_idx = st.selectbox(
        "Moving Tx", range(st.session_state["rt_num_tx"]),
        format_func=lambda i: f"Tx {i}", key="rt_anim_moving",
    )
    start = tx_positions[moving_idx]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        end_x = st.number_input(
            "End X", value=float(start[0] + 30.0), step=1.0, key="rt_anim_end_x",
        )
    with c2:
        end_y = st.number_input(
            "End Y", value=float(start[1]), step=1.0, key="rt_anim_end_y",
        )
    with c3:
        end_z = st.number_input(
            "End Z", value=float(start[2]), step=0.5, key="rt_anim_end_z",
        )
    with c4:
        n_frames = st.select_slider(
            "Frames", options=[5, 10, 20, 30, 60, 120, 240], value=30,
            key="rt_anim_frames",
            help="60 fps 재생이라 60 프레임 = 1 초. 더 많은 프레임은 path tracing 시간이 길어집니다.",
        )
    with st.expander("Traffic demo · 개별 차량 시뮬레이션 (선택)", expanded=False):
        st.caption(
            "scene 의 기본 차량 mesh 와 별개로, low_poly_car 인스턴스를 N대 spawn 해서 "
            "개별 속도로 같은 frame 동안 이동시킵니다. 양방향 두 차선 또는 단일 차선 패턴."
        )
        traffic_on = st.toggle(
            "차량 트래픽 생성", value=False, key="rt_traffic_on",
            help="켜면 spawn 된 차량들이 사이드바 시점·max-depth 와 함께 path tracing 에 들어갑니다.",
        )
        if traffic_on:
            tcols = st.columns([1, 1, 1.2])
            with tcols[0]:
                traffic_n = st.slider(
                    "차량 수", 2, 8, 4, 1, key="rt_traffic_n",
                )
            with tcols[1]:
                traffic_pat = st.radio(
                    "패턴", options=["two-way", "one-way"], horizontal=True,
                    key="rt_traffic_pattern",
                )
            with tcols[2]:
                traffic_span = st.select_slider(
                    "거리 (m)", options=[40, 60, 80, 100, 120, 160], value=100,
                    key="rt_traffic_span",
                )
            traffic_specs = traffic_pattern(
                num_cars=int(traffic_n),
                pattern=str(traffic_pat),
                street_x_range=(-int(traffic_span) / 2, int(traffic_span) / 2),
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
        with st.spinner(f"Tracing {int(n_frames)} keyframes…"):
            traj = trace_trajectory(
                scene_name,
                tx_start=tuple(start),
                tx_end=(float(end_x), float(end_y), float(end_z)),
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
        st.plotly_chart(
            _build_animation_figure(saved, st.session_state.get("rt_anim_moving_idx", 0), scene_name),
            width="stretch", key="rt_anim_chart",
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("Frames", saved.num_frames)
        c2.metric("Path range",
                  f"{min(f.num_paths for f in saved.frames)} → {max(f.num_paths for f in saved.frames)}")
        c3.metric("Tx travel",
                  f"{np.linalg.norm(saved.tx_path[-1] - saved.tx_path[0]):.1f} m")
