"""Session-2 demo: Mapper -> AWGN -> Demapper, end-to-end.

The slider on the left drives a single ``simulate_awgn`` run; the right column
runs a full BER vs Eb/N0 sweep on demand. Everything cached so the typical
slider tweak is sub-second after the first hit.
"""

from __future__ import annotations

import inspect

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.phy import chains
from src.phy.ber import ber_vs_ebno
from src.phy.channels import AVAILABLE_CHANNELS
from src.phy.chains import SUPPORTED_MODULATIONS, simulate_link

st.set_page_config(
    page_title="Link-Level | Sionna Lecture", page_icon="📡", layout="wide"
)

st.title("📡 Link-Level 시뮬레이션")
st.caption("세션 2 — Mapper → AWGN → Demapper, 한 chain 으로 BER 까지")


# --- cached runners ---------------------------------------------------------


@st.cache_data(show_spinner=False)
def _run_point(modulation: str, ebno_db: float, num_bits: int, channel: str):
    """Cache wrapper — keys on (modulation, ebno_db, num_bits, channel)."""
    res = simulate_link(
        modulation,
        ebno_db=ebno_db,
        num_bits=num_bits,
        channel=channel,
        seed=0,
    )
    return {
        "ber": res.ber,
        "rx": res.rx_symbols,
        "tx": res.tx_symbols,
        "num_bits": res.num_bits,
    }


@st.cache_data(show_spinner=False)
def _run_sweep(
    modulation: str,
    channel: str,
    ebno_min: float,
    ebno_max: float,
    num_points: int,
    bits_per_point: int,
):
    res = ber_vs_ebno(
        modulation,
        ebno_db_min=ebno_min,
        ebno_db_max=ebno_max,
        num_points=num_points,
        bits_per_point=bits_per_point,
        channel=channel,
        seed=0,
    )
    return res.ebno_db.copy(), res.ber.copy()


# --- sidebar: parameters ----------------------------------------------------

mod_choices = [m for m in SUPPORTED_MODULATIONS if m != "256QAM"]
_CHANNEL_LABEL = {"awgn": "AWGN", "rayleigh-flat": "Rayleigh (flat)"}

with st.sidebar:
    st.subheader("파라미터")
    modulation = st.selectbox("Modulation", mod_choices, index=0, key="modulation")
    channel = st.radio(
        "Channel",
        options=list(AVAILABLE_CHANNELS),
        format_func=_CHANNEL_LABEL.get,
        index=0,
        key="channel",
        help="AWGN = 텍스트북 baseline. Rayleigh-flat = SISO block fading + ZF 등화.",
    )
    ebno_db = st.slider(
        "Eb/N0 (dB)",
        min_value=-2.0,
        max_value=20.0,
        value=8.0,
        step=0.5,
        key="ebno_db",
    )
    num_bits = st.select_slider(
        "Bits per simulation",
        options=[1_000, 10_000, 100_000, 500_000],
        value=100_000,
        key="num_bits",
    )
    st.divider()
    sweep_button = st.button(
        "BER vs Eb/N0 sweep",
        type="primary",
        width="stretch",
        key="run_sweep",
    )


# --- left column: constellation + metric ------------------------------------

col_left, col_right = st.columns(2)

with col_left:
    st.subheader(f"Constellation @ {ebno_db:g} dB · {_CHANNEL_LABEL[channel]}")
    if channel == "rayleigh-flat":
        st.caption(
            "산란된 점들은 등화 *전* 의 fading 효과 — |h| 변화에 따라 진폭이 흔들립니다."
        )
    point = _run_point(modulation, ebno_db, num_bits, channel)

    rx = point["rx"]
    tx_unique = np.unique(point["tx"])  # ideal constellation points

    fig = go.Figure()
    fig.add_scatter(
        x=rx.real,
        y=rx.imag,
        mode="markers",
        marker=dict(size=4, opacity=0.35, color="#5da9ff"),
        name="rx",
        hoverinfo="skip",
    )
    fig.add_scatter(
        x=tx_unique.real,
        y=tx_unique.imag,
        mode="markers",
        marker=dict(size=10, color="#ff6b6b", symbol="x", line=dict(width=2)),
        name="ideal",
    )
    fig.update_layout(
        height=420,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(title="In-phase (I)", scaleanchor="y", zeroline=True),
        yaxis=dict(title="Quadrature (Q)", zeroline=True),
        legend=dict(yanchor="top", y=0.98, xanchor="left", x=0.02),
    )
    st.plotly_chart(fig, width="stretch")

    m1, m2, m3 = st.columns(3)
    m1.metric("BER", f"{point['ber']:.2e}")
    m2.metric("Bits", f"{point['num_bits']:,}")
    m3.metric("Modulation", modulation)


# --- right column: BER curve ------------------------------------------------

with col_right:
    st.subheader("BER vs Eb/N0")
    if sweep_button:
        with st.spinner("Sweeping (3 modulations × 2 channels × 10 points)…"):
            mod_palette = {"QPSK": "#0072B2", "16QAM": "#D55E00", "64QAM": "#009E73"}
            channel_dash = {"awgn": "solid", "rayleigh-flat": "dot"}

            sweep_fig = go.Figure()
            for m in mod_choices:
                for ch in AVAILABLE_CHANNELS:
                    ebno_arr, ber_arr = _run_sweep(m, ch, -2.0, 16.0, 10, 200_000)
                    ber_floor = np.maximum(ber_arr, 1e-6)
                    is_active = (m == modulation) and (ch == channel)
                    sweep_fig.add_scatter(
                        x=ebno_arr,
                        y=ber_floor,
                        mode="lines+markers",
                        name=f"{m} · {_CHANNEL_LABEL[ch]}",
                        line=dict(
                            color=mod_palette[m],
                            dash=channel_dash[ch],
                            width=3 if is_active else 1.5,
                        ),
                        marker=dict(size=7 if is_active else 5),
                    )
            sweep_fig.update_layout(
                height=440,
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis=dict(title="Eb/N0 (dB)"),
                yaxis=dict(title="BER", type="log"),
                legend=dict(
                    yanchor="top", y=0.98, xanchor="right", x=0.98, font=dict(size=10)
                ),
            )
            sweep_fig.add_vline(x=ebno_db, line=dict(color="gray", dash="dash"))
            st.plotly_chart(sweep_fig, width="stretch")
            st.caption(
                "굵은 선 = 현재 사이드바 선택 · 실선 = AWGN, 점선 = Rayleigh · "
                "수직 점선 = 현재 Eb/N0"
            )
    else:
        st.info(
            "좌측 사이드바의 **BER vs Eb/N0 sweep** 버튼을 누르면 "
            "3 modulations × 2 channels (총 6개 곡선) 을 한 번에 그립니다."
        )


# --- code expander ----------------------------------------------------------

with st.expander("코드 보기 — 이 chain 을 만드는 함수", expanded=False):
    st.markdown("`src/phy/chains.py::simulate_link` 의 본체:")
    st.code(inspect.getsource(simulate_link), language="python")
    st.caption("Mapper → channel → (등화) → Demapper, BER 계산까지 ~40 줄.")
