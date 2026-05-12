"""Session-2 demo: Mapper → channel → Demapper, with optional 5G LDPC.

The slider on the left drives a single ``simulate_link`` run; the BER vs Eb/N0
sweep on demand fans out across (modulation, channel, coding). Everything is
cached so the typical slider tweak is sub-second after the first hit.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

# `app/` is on sys.path because streamlit runs the multi-page app from there.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _ui import PALETTE, apply_style, hero, pill  # noqa: E402

from src.phy.ber import ber_vs_ebno  # noqa: E402
from src.phy.chains import (  # noqa: E402
    AVAILABLE_CODING,
    SUPPORTED_MODULATIONS,
    _run_uncoded,
    simulate_link,
)
from src.phy.channels import AVAILABLE_CHANNELS  # noqa: E402

st.set_page_config(
    page_title="Link-Level | Sionna Lecture", page_icon="📡", layout="wide"
)
apply_style()

hero(
    crumb="세션 2 · DAY 1",
    title="📡 Link-Level 시뮬레이션",
    subtitle="Mapper → 채널 → Demapper, 그리고 LDPC 한 줄 추가의 위력",
)


# --- cached runners ---------------------------------------------------------


@st.cache_data(show_spinner=False)
def _run_point(
    modulation: str, ebno_db: float, num_bits: int, channel: str, coding: str
):
    """Cache wrapper — keys on every input that changes the run."""
    res = simulate_link(
        modulation,
        ebno_db=ebno_db,
        num_bits=num_bits,
        channel=channel,
        coding=coding,
        seed=0,
    )
    return {
        "ber": res.ber,
        "rx": res.rx_symbols,
        "tx": res.tx_symbols,
        "num_bits": res.num_bits,
        "coderate": res.coderate,
    }


@st.cache_data(show_spinner=False)
def _run_sweep(
    modulation: str,
    channel: str,
    coding: str,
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
        coding=coding,
        seed=0,
    )
    return res.ebno_db.copy(), res.ber.copy()


# --- in-page control card ---------------------------------------------------

MOD_CHOICES = [m for m in SUPPORTED_MODULATIONS if m != "256QAM"]
_CHANNEL_LABEL = {"awgn": "AWGN", "rayleigh-flat": "Rayleigh (flat)"}
_CODING_LABEL = {"none": "Uncoded", "ldpc": "LDPC R=1/2"}

with st.container(border=True):
    st.markdown("**🎛️ 컨트롤**")
    row1 = st.columns([1.0, 1.4, 1.0, 2.0])
    with row1[0]:
        modulation = st.selectbox(
            "Modulation",
            MOD_CHOICES,
            index=0,
            key="modulation",
            help="QPSK / 16QAM / 64QAM. 차수가 높을수록 비트 효율↑ · 잡음 견딤↓",
        )
    with row1[1]:
        coding = st.radio(
            "Coding",
            options=list(AVAILABLE_CODING),
            format_func=_CODING_LABEL.get,
            index=0,
            key="coding",
            help="LDPC R=1/2 = 정보 비트 1024개 → 부호어 2048개. 5G NR 채택 코드.",
            horizontal=True,
        )
    with row1[2]:
        channel = st.radio(
            "Channel",
            options=list(AVAILABLE_CHANNELS),
            format_func=_CHANNEL_LABEL.get,
            index=0,
            key="channel",
            help="AWGN = 텍스트북 baseline. Rayleigh-flat = SISO block fading + ZF 등화.",
        )
    with row1[3]:
        ebno_db = st.slider(
            "Eb/N0 (dB)",
            min_value=-2.0,
            max_value=20.0,
            value=8.0,
            step=0.5,
            key="ebno_db",
            help="Eb = 정보 비트 에너지 — coded/uncoded 를 같은 축에서 비교할 수 있도록.",
        )

    row2 = st.columns([2.0, 1.0])
    with row2[0]:
        num_bits = st.select_slider(
            "Bits per run",
            options=[1_000, 10_000, 100_000, 500_000],
            value=100_000,
            key="num_bits",
        )
    with row2[1]:
        st.write("")  # vertical-align with the slider
        sweep_button = st.button(
            "📉 BER vs Eb/N0 sweep",
            type="primary",
            width="stretch",
            key="run_sweep",
            help="3 modulations × 2 channels × 2 codings = 12 곡선 비교",
        )


# --- top header: context pills ----------------------------------------------

st.markdown(
    f"{pill(modulation, 'info')} "
    f"{pill(_CHANNEL_LABEL[channel], 'accent')} "
    f"{pill(_CODING_LABEL[coding], 'good' if coding=='ldpc' else 'warn')} "
    f"{pill(f'Eb/N0 = {ebno_db:g} dB', 'info')}",
    unsafe_allow_html=True,
)
st.write("")


# --- top metric strip -------------------------------------------------------

point = _run_point(modulation, ebno_db, num_bits, channel, coding)
# 0 errors → reframe as "below the sampling floor 1/N" rather than literal 0.
if point["ber"] == 0.0 and point["num_bits"] > 0:
    ber_display = f"< {1.0 / point['num_bits']:.1e}"
    ber_help = (
        f"이번 실행에서 {point['num_bits']:,} 정보비트 중 에러 0개. "
        "이 샘플 수의 BER 추정 하한 (≈ 1/N) 을 표시합니다. "
        "더 낮은 Eb/N0 로 가거나 'Bits per run' 을 키우면 실제 BER 값이 잡힙니다."
    )
else:
    ber_display = f"{point['ber']:.2e}"
    ber_help = None

m_ber, m_bits, m_mod, m_rate = st.columns(4)
m_ber.metric("BER (info)", ber_display, help=ber_help)
m_bits.metric("Info bits", f"{point['num_bits']:,}")
m_mod.metric("Modulation", modulation)
m_rate.metric(
    "Code rate",
    f"R = {point['coderate']:.3f}" if coding == "ldpc" else "—",
    help="LDPC R=k/n. uncoded 일 때는 정보 비트 ≡ 부호어 비트.",
)


# --- tabs -------------------------------------------------------------------

tab_const, tab_sweep, tab_code = st.tabs(
    [
        "✦ Constellation",
        "📉 BER vs Eb/N0",
        "🧬 Code",
    ]
)


# ============================================================== Constellation
with tab_const:
    col_plot, col_notes = st.columns([2.1, 1])

    with col_plot:
        rx = point["rx"]
        tx_unique = np.unique(point["tx"])  # ideal constellation points

        fig = go.Figure()
        fig.add_scatter(
            x=rx.real,
            y=rx.imag,
            mode="markers",
            marker=dict(size=4, opacity=0.35, color=PALETTE["primary"]),
            name="rx",
            hoverinfo="skip",
        )
        fig.add_scatter(
            x=tx_unique.real,
            y=tx_unique.imag,
            mode="markers",
            marker=dict(
                size=11,
                color=PALETTE["accent"],
                symbol="x",
                line=dict(width=2.5, color=PALETTE["accent"]),
            ),
            name="ideal",
        )
        # axes + zero-crosshair
        lim = float(max(np.abs(rx.real).max(), np.abs(rx.imag).max())) * 1.15
        fig.update_layout(
            height=460,
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(
                title="In-phase (I)",
                scaleanchor="y",
                zeroline=True,
                zerolinecolor="rgba(255,255,255,0.15)",
                range=[-lim, lim],
                gridcolor="rgba(255,255,255,0.06)",
            ),
            yaxis=dict(
                title="Quadrature (Q)",
                zeroline=True,
                zerolinecolor="rgba(255,255,255,0.15)",
                range=[-lim, lim],
                gridcolor="rgba(255,255,255,0.06)",
            ),
            legend=dict(
                yanchor="top",
                y=0.98,
                xanchor="left",
                x=0.02,
                bgcolor="rgba(0,0,0,0.25)",
                bordercolor=PALETTE["border"],
                borderwidth=1,
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, width="stretch")

    with col_notes:
        st.markdown(f"#### Snapshot @ {ebno_db:g} dB")
        if channel == "rayleigh-flat":
            st.markdown(
                "산란된 점들은 **등화 *전*** 의 fading 효과 — "
                "`|h|` 변화에 따라 진폭이 흔들립니다."
            )
        else:
            st.markdown(
                "AWGN — 이상점 주변에 동심원 모양으로 잡음이 퍼집니다. "
                "SNR이 떨어지면 그 원이 옆 점까지 침범."
            )
        st.divider()
        if coding == "ldpc":
            st.markdown(
                f"**Coding gain 활성화.** 같은 Eb/N0에서 BER이 "
                f"`{point['ber']:.2e}` — LDPC R=1/2 의 cliff 안쪽."
            )
        else:
            st.markdown(
                "현재 **uncoded**. 사이드바에서 *LDPC R=1/2* 를 켜면 "
                "낮은 Eb/N0에서 BER이 급격히 떨어집니다."
            )


# ================================================================= BER Sweep
with tab_sweep:
    if sweep_button:
        with st.spinner("Sweeping (3 mod × 2 ch × 2 coding = 12 curves)…"):
            mod_palette = {
                "QPSK": PALETTE["primary"],
                "16QAM": PALETTE["accent"],
                "64QAM": PALETTE["good"],
            }
            channel_dash = {"awgn": "solid", "rayleigh-flat": "dot"}
            coding_width = {"none": 1.5, "ldpc": 3.0}

            sweep_fig = go.Figure()
            for m in MOD_CHOICES:
                for ch in AVAILABLE_CHANNELS:
                    for co in AVAILABLE_CODING:
                        ebno_arr, ber_arr = _run_sweep(
                            m,
                            ch,
                            co,
                            -2.0,
                            16.0,
                            10,
                            100_000,
                        )
                        ber_floor = np.maximum(ber_arr, 1e-6)
                        is_active = (
                            (m == modulation) and (ch == channel) and (co == coding)
                        )
                        sweep_fig.add_scatter(
                            x=ebno_arr,
                            y=ber_floor,
                            mode="lines+markers",
                            name=f"{m} · {_CHANNEL_LABEL[ch]} · {_CODING_LABEL[co]}",
                            line=dict(
                                color=mod_palette[m],
                                dash=channel_dash[ch],
                                width=4 if is_active else coding_width[co],
                            ),
                            marker=dict(size=8 if is_active else 5),
                            opacity=1.0 if is_active else 0.6,
                        )
            sweep_fig.update_layout(
                height=540,
                margin=dict(l=10, r=10, t=20, b=10),
                xaxis=dict(
                    title="Eb/N0 (dB)",
                    gridcolor="rgba(255,255,255,0.06)",
                ),
                yaxis=dict(
                    title="BER",
                    type="log",
                    gridcolor="rgba(255,255,255,0.06)",
                ),
                legend=dict(
                    yanchor="top",
                    y=0.98,
                    xanchor="right",
                    x=0.98,
                    font=dict(size=10),
                    bgcolor="rgba(0,0,0,0.35)",
                    bordercolor=PALETTE["border"],
                    borderwidth=1,
                ),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            sweep_fig.add_vline(
                x=ebno_db,
                line=dict(color="rgba(255,255,255,0.45)", dash="dash"),
            )
            st.plotly_chart(sweep_fig, width="stretch")
            st.caption(
                "**선 굵기**: 굵음 = 현재 사이드바 선택 / 보통 = LDPC / 얇음 = uncoded · "
                "**선 모양**: 실선 = AWGN, 점선 = Rayleigh · "
                "**수직 점선** = 현재 Eb/N0"
            )
    else:
        st.info(
            "사이드바의 **📉 BER vs Eb/N0 sweep** 버튼을 누르면 "
            "3 변조 × 2 채널 × 2 코딩 = 12개의 곡선이 한 화면에 모입니다. "
            "LDPC의 **cliff**가 어디서 떨어지는지 직접 보세요."
        )


# ===================================================================== Code
with tab_code:
    st.markdown(
        "`simulate_link` 가 분기 + 검증을 담당하는 dispatcher 이고, "
        "본체 18줄짜리 통신 chain 은 `_run_uncoded` 안에 있습니다."
    )
    code_tab_uncoded, code_tab_dispatch = st.tabs(
        ["📡 _run_uncoded (chain 본체)", "🔀 simulate_link (dispatcher)"]
    )
    with code_tab_uncoded:
        st.code(inspect.getsource(_run_uncoded), language="python")
        st.caption(
            "Mapper → channel → Demapper → BER. 본체 약 18줄이 통신 chain 한 사이클의 전부."
        )
    with code_tab_dispatch:
        st.code(inspect.getsource(simulate_link), language="python")
        st.caption(
            "`coding` 인자로 `_run_uncoded` 또는 `_run_ldpc` 로 분기. "
            "LDPC 경로는 같은 chain 에 encoder / decoder 두 줄만 추가됩니다."
        )
