"""Session-2 finale: a single 5G NR PUSCH slot, end-to-end.

PUSCHTransmitter / PUSCHReceiver hide all of CRC, LDPC, QAM mapping, OFDM RG
mapping, DMRS pilots and MIMO precoding behind two function calls. Swap AWGN
for CDL-A / CDL-C to see the same chain on a 3GPP-standard fading channel.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _ui import PALETTE, apply_style, hero, pill  # noqa: E402

from src.phy.pusch import (  # noqa: E402
    MCS_PRESETS,
    PUSCH_CHANNELS,
    pusch_ber_sweep,
    simulate_pusch,
)

st.set_page_config(
    page_title="5G NR PUSCH | Sionna Lecture", page_icon="🔬", layout="wide"
)
apply_style()

hero(
    crumb="세션 2 · DAY 1 · Part E",
    title="🔬 5G NR PUSCH 한 사이클",
    subtitle="PUSCHTransmitter / PUSCHReceiver 안에는 CRC · LDPC · QAM · OFDM · DMRS 가 다 들어있습니다",
)


# --- cached runners ---------------------------------------------------------

@st.cache_data(show_spinner=False)
def _run_point(ebno_db: float, channel: str, mcs_index: int, batch_size: int):
    r = simulate_pusch(
        ebno_db=ebno_db, channel=channel, mcs_index=mcs_index,
        batch_size=batch_size, seed=0,
    )
    return {
        "ber": r.ber,
        "num_bits_per_symbol": r.num_bits_per_symbol,
        "coderate": r.coderate,
        "num_info_bits": r.num_info_bits,
        "pilot_mask": r.pilot_mask,
        "rx_grid_abs": r.rx_grid_abs,
        "channel_freq_abs": r.channel_freq_abs,
    }


@st.cache_data(show_spinner=False)
def _run_sweep(channel: str, mcs_index: int, ebno_min: float, ebno_max: float,
               num_points: int, batch_size: int):
    xs, bers = pusch_ber_sweep(
        channel, mcs_index, ebno_min, ebno_max, num_points,
        batch_size=batch_size, seed=0,
    )
    return xs.copy(), bers.copy()


# --- sidebar ----------------------------------------------------------------

_CHANNEL_LABEL = {"awgn": "AWGN", "cdl-a": "CDL-A (LOS)", "cdl-c": "CDL-C (NLOS, urban)"}
_PILL_KIND = {"awgn": "good", "cdl-a": "info", "cdl-c": "accent"}

with st.container(border=True):
    st.markdown("**🎛️ 컨트롤**")
    row1 = st.columns([2.0, 1.4, 1.6])
    with row1[0]:
        mcs_label = st.selectbox(
            "MCS preset",
            options=list(MCS_PRESETS),
            index=3,
            key="pusch_mcs",
            help="3GPP TS 38.214 Table 5.1.3.1-1. 변조차수와 코드 레이트가 같이 묶여 있습니다.",
        )
        mcs_index = MCS_PRESETS[mcs_label]
    with row1[1]:
        channel = st.radio(
            "Channel",
            options=list(PUSCH_CHANNELS),
            format_func=_CHANNEL_LABEL.get,
            index=0,
            key="pusch_channel",
            help="AWGN → CDL-A (LOS, easy) → CDL-C (urban NLOS, harder).",
            horizontal=True,
        )
    with row1[2]:
        ebno_db = st.slider(
            "Eb/N0 (dB)", min_value=-2.0, max_value=20.0, value=10.0, step=0.5,
            key="pusch_ebno",
        )

    row2 = st.columns([2.0, 1.0])
    with row2[0]:
        batch_size = st.select_slider(
            "Slots per call",
            options=[1, 2, 4, 8, 16],
            value=4,
            key="pusch_batch",
            help="한 호출에서 평가하는 PUSCH 슬롯 수. BER 추정 변동성 ↓ · 시간 ↑",
        )
    with row2[1]:
        st.write("")  # vertical-align with the slider
        sweep_button = st.button(
            "📉 BER vs Eb/N0 sweep",
            type="primary",
            width="stretch",
            key="pusch_sweep",
            help="3 채널 × 현재 MCS — 페이딩이 BER을 어떻게 바꾸는지",
        )


# --- top pills + metrics ----------------------------------------------------

point = _run_point(ebno_db, channel, mcs_index, batch_size)
_mod_name = {2: "QPSK", 4: "16QAM", 6: "64QAM"}.get(point["num_bits_per_symbol"], "?")

st.markdown(
    f"{pill(f'MCS {mcs_index}', 'info')} "
    f"{pill(_mod_name, 'info')} "
    f"{pill(_CHANNEL_LABEL[channel], _PILL_KIND[channel])} "
    f"{pill(f'Eb/N0 = {ebno_db:g} dB', 'info')}",
    unsafe_allow_html=True,
)
st.write("")

if point["ber"] == 0.0 and point["num_info_bits"] > 0:
    ber_display = f"< {1.0 / point['num_info_bits']:.1e}"
    ber_help = (
        f"이번 batch 에서 {point['num_info_bits']:,} 정보비트 중 에러 0개. "
        "샘플 수 N 의 BER 추정 하한 (≈ 1/N) 을 표시합니다. "
        "Slots per call 을 늘리거나 Eb/N0 를 낮춰서 실제 BER 을 잡아보세요."
    )
else:
    ber_display = f"{point['ber']:.2e}"
    ber_help = None

m_ber, m_rate, m_mod, m_bits = st.columns(4)
m_ber.metric("BER (info)", ber_display, help=ber_help)
m_rate.metric("Code rate", f"R ≈ {point['coderate']:.3f}")
m_mod.metric("Modulation", _mod_name)
m_bits.metric("Info bits / batch", f"{point['num_info_bits']:,}")


# --- tabs -------------------------------------------------------------------

tab_grid, tab_sweep, tab_code = st.tabs([
    "🧱 Resource Grid",
    "📉 BER vs Eb/N0",
    "🧬 Code",
])


# =============================================================== Resource Grid
with tab_grid:
    st.caption(
        "한 슬롯 = **14 OFDM 심볼 × 48 subcarrier**. DMRS 파일럿이 미리 정해진 패턴으로 박혀 있어요."
    )

    pilot_mask = point["pilot_mask"]
    rx_abs = point["rx_grid_abs"]
    h_abs = point["channel_freq_abs"]

    # always render 2 panels (pilot pattern + rx |y|), and a 3rd for |H| when CDL.
    has_h = h_abs is not None
    n_cols = 3 if has_h else 2

    titles = ["DMRS pilot 위치", "수신 신호 |y|"]
    if has_h:
        titles.append("채널 주파수 응답 |H|")

    fig = make_subplots(
        rows=1, cols=n_cols,
        column_widths=[0.34, 0.33, 0.33] if has_h else [0.5, 0.5],
        horizontal_spacing=0.07,
        subplot_titles=titles,
    )

    # panel 1 — pilot mask (binary)
    fig.add_trace(
        go.Heatmap(
            z=pilot_mask.astype(float),
            colorscale=[[0, "rgba(255,255,255,0.04)"], [1, PALETTE["accent"]]],
            showscale=False,
            hovertemplate="symbol %{x}, sc %{y}<br>pilot: %{z:.0f}<extra></extra>",
        ),
        row=1, col=1,
    )
    # panel 2 — |y|
    fig.add_trace(
        go.Heatmap(
            z=rx_abs,
            colorscale="Viridis",
            colorbar=dict(
                title="|y|", x=(1 / n_cols) * 2 - 0.02,
                len=0.85, thickness=10,
            ),
            hovertemplate="symbol %{x}, sc %{y}<br>|y|=%{z:.3f}<extra></extra>",
        ),
        row=1, col=2,
    )
    if has_h:
        fig.add_trace(
            go.Heatmap(
                z=h_abs,
                colorscale="Cividis",
                colorbar=dict(title="|H|", x=1.0, len=0.85, thickness=10),
                hovertemplate="symbol %{x}, sc %{y}<br>|H|=%{z:.3f}<extra></extra>",
            ),
            row=1, col=3,
        )

    for c in range(1, n_cols + 1):
        fig.update_xaxes(title_text="OFDM symbol", row=1, col=c)
        fig.update_yaxes(title_text="subcarrier", row=1, col=c, autorange="reversed")

    fig.update_layout(
        height=420,
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, width="stretch")

    cap_lines = [
        "**Pilot 위치** — 주황 칸이 채널 추정용 DMRS. 데이터/파일럿 비율이 표준에 박혀 있습니다.",
        "**수신 신호 |y|** — 한 슬롯 / batch 평균의 진폭 분포.",
    ]
    if has_h:
        cap_lines.append(
            "**|H|** — CDL 의 주파수 선택성. 톤마다 페이딩 깊이가 다른 게 보이죠."
        )
    else:
        cap_lines.append(
            "AWGN 채널엔 frequency-selective fading 이 없습니다. CDL-A / CDL-C 로 바꿔보세요."
        )
    st.markdown("  \n".join(cap_lines))


# ===================================================================== Sweep
with tab_sweep:
    if sweep_button:
        with st.spinner(f"Sweeping 3 channels × MCS {mcs_index} …"):
            sweep_fig = go.Figure()
            ch_color = {
                "awgn": PALETTE["good"],
                "cdl-a": PALETTE["primary"],
                "cdl-c": PALETTE["accent"],
            }
            for ch in PUSCH_CHANNELS:
                xs, bers = _run_sweep(ch, mcs_index, -2.0, 18.0, 9, batch_size)
                bers_floor = np.maximum(bers, 1e-6)
                is_active = ch == channel
                sweep_fig.add_scatter(
                    x=xs, y=bers_floor,
                    mode="lines+markers",
                    name=_CHANNEL_LABEL[ch],
                    line=dict(
                        color=ch_color[ch],
                        width=4 if is_active else 2,
                    ),
                    marker=dict(size=8 if is_active else 5),
                    opacity=1.0 if is_active else 0.65,
                )
            sweep_fig.update_layout(
                height=520,
                margin=dict(l=10, r=10, t=20, b=10),
                xaxis=dict(title="Eb/N0 (dB)", gridcolor="rgba(255,255,255,0.06)"),
                yaxis=dict(title="BER", type="log", gridcolor="rgba(255,255,255,0.06)"),
                legend=dict(
                    yanchor="top", y=0.98, xanchor="right", x=0.98,
                    bgcolor="rgba(0,0,0,0.35)",
                    bordercolor=PALETTE["border"], borderwidth=1,
                ),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            sweep_fig.add_vline(
                x=ebno_db, line=dict(color="rgba(255,255,255,0.45)", dash="dash")
            )
            st.plotly_chart(sweep_fig, width="stretch")
            st.caption(
                f"굵은 선 = 현재 채널 ({_CHANNEL_LABEL[channel]}) · "
                f"수직 점선 = 현재 Eb/N0 · 현재 MCS {mcs_index} ({_mod_name})"
            )
    else:
        st.info(
            "**📉 sweep** 버튼을 누르면 — 같은 MCS·같은 슬롯 수에서 "
            "AWGN / CDL-A / CDL-C 세 채널을 한 번에 비교합니다. "
            "AWGN 의 가파른 폭포 vs CDL 의 완만한 경사가 확연히 보입니다."
        )


# ===================================================================== Code
with tab_code:
    st.markdown(
        "`src/phy/pusch.py::simulate_pusch` — `PUSCHTransmitter / PUSCHReceiver` "
        "두 객체가 모든 표준 처리를 감춰줍니다."
    )
    st.code(
        """\
from sionna.phy.nr import PUSCHConfig, PUSCHTransmitter, PUSCHReceiver
from sionna.phy.channel import AWGN, OFDMChannel
from sionna.phy.channel.tr38901 import CDL, AntennaArray
from sionna.phy.utils import ebnodb2no, compute_ber

cfg = PUSCHConfig()
cfg.tb.mcs_index = 14
tx = PUSCHTransmitter(cfg)
rx = PUSCHReceiver(tx)

# CDL-C — 도시 NLOS. AWGN()으로 바꾸기만 하면 텍스트북 채널.
cdl = CDL("C", delay_spread=100e-9, carrier_frequency=3.5e9,
          ut_array=ut_array, bs_array=bs_array, direction="uplink")
channel = OFDMChannel(cdl, tx.resource_grid, return_channel=True)

x, b = tx(batch_size)                       # 송신 신호 + 정보 비트
no    = ebnodb2no(ebno_db, m, coderate, tx.resource_grid)
y, h  = channel(x, no)                      # OFDM 채널 통과
b_hat = rx(y, no)                           # 수신 (채널 추정 + LDPC 디코딩)
ber   = compute_ber(b, b_hat)
""",
        language="python",
    )
    st.caption(
        "본체 ~12줄. CRC · LDPC · QAM mapping · OFDM RG · DMRS · channel estimation · "
        "MIMO precoding 이 다 안쪽에 들어있어요."
    )
