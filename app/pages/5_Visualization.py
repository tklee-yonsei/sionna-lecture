"""Session-3 demo: figures every comms researcher draws — eye diagram,
channel frequency response, and 'default vs publication-grade' matplotlib.

Pure CPU page (no Sionna call) so it stays snappy regardless of GPU load.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import scipy.special as sp
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _ui import apply_style, hero  # noqa: E402

from src.viz.channel_response import EXAMPLE_CIRS, frequency_response  # noqa: E402
from src.viz.eye_diagram import generate_eye_diagram  # noqa: E402
from src.viz.style import PUBLICATION_RC, publication_style  # noqa: E402


st.set_page_config(page_title="Visualization | Sionna Lecture", page_icon="📊", layout="wide")
apply_style()

hero(
    crumb="세션 3 · DAY 1",
    title="📊 결과 시각화",
    subtitle="통신 연구에서 자주 쓰는 그림들 — eye diagram, CIR, 그리고 publication-grade matplotlib",
)


# --- cached compute --------------------------------------------------------

@st.cache_data(show_spinner=False)
def _eye(ebno_db: float, alpha: float, sps: int, num_symbols: int):
    return generate_eye_diagram(
        ebno_db=ebno_db, alpha=alpha, sps=sps, num_symbols=num_symbols, seed=0,
    )


@st.cache_data(show_spinner=False)
def _chf(name: str, num_freq: int):
    taps, delays = EXAMPLE_CIRS[name]
    return frequency_response(taps, delays, num_freq=num_freq)


# --- tabs ------------------------------------------------------------------

tab_eye, tab_chf, tab_style = st.tabs([
    "📈 Eye Diagram",
    "🌀 Channel Frequency Response",
    "📑 Publication Style",
])


# ============================================================== Eye Diagram

with tab_eye:
    st.subheader("Raised-cosine BPSK 의 눈")
    st.caption("SNR 가 떨어지면 '눈' 이 닫힙니다 — 슬라이더로 직접 확인.")

    col_ctrl, col_plot = st.columns([1, 3])
    with col_ctrl:
        ebno = st.slider("Eb/N0 (dB)", -5.0, 25.0, 10.0, 0.5, key="eye_ebno")
        alpha = st.slider("Roll-off α", 0.0, 1.0, 0.35, 0.05, key="eye_alpha")
        sps = st.select_slider(
            "Samples/symbol",
            options=[8, 16, 32], value=16, key="eye_sps",
        )
        n_sym = st.select_slider(
            "Symbols",
            options=[100, 200, 400, 800], value=400, key="eye_nsym",
        )

    data = _eye(ebno, alpha, int(sps), int(n_sym))
    # Render every trace as one big SVG path using NaN separators — much
    # faster in plotly than N independent scatter objects.
    sep = np.array([np.nan])
    xs = np.concatenate([np.concatenate([data.time_axis, sep]) for _ in range(data.traces.shape[0])])
    ys = np.concatenate([np.concatenate([row, sep]) for row in data.traces])

    fig = go.Figure()
    fig.add_scatter(
        x=xs, y=ys,
        mode="lines",
        line=dict(width=0.7, color="#5da9ff"),
        opacity=0.35,
        hoverinfo="skip",
        name="traces",
    )
    fig.add_hline(y=1.0, line=dict(color="#ff6b6b", dash="dash"))
    fig.add_hline(y=-1.0, line=dict(color="#ff6b6b", dash="dash"))
    fig.add_vline(x=0.0, line=dict(color="#888", dash="dot"))
    fig.update_layout(
        height=440,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis=dict(title="time / symbol period", range=[-1.0, 1.0]),
        yaxis=dict(title="amplitude", range=[-2.5, 2.5]),
        showlegend=False,
    )
    with col_plot:
        st.plotly_chart(fig, width="stretch")

    # Eye opening metric — mean distance of decision-instant samples from ±1
    centre = data.traces.shape[1] // 2
    deviation = float(np.abs(np.abs(data.traces[:, centre]) - 1.0).mean())
    m1, m2, m3 = st.columns(3)
    m1.metric("Eye 기준선에서의 평균 편차", f"{deviation:.3f}", help="작을수록 눈이 더 활짝 열린 상태")
    m2.metric("Traces", f"{data.traces.shape[0]:,}")
    m3.metric("Sps × α", f"{int(sps)} × {alpha:.2f}")


# ====================================================== Channel Frequency

with tab_chf:
    st.subheader("CIR 와 주파수 응답")
    st.caption("같은 임펄스 응답이 시간/주파수 두 도메인에서 어떻게 보이는지 — 5G NR 자원 할당 직관의 출발점.")

    name = st.selectbox("CIR preset", list(EXAMPLE_CIRS), key="chf_preset")
    res = _chf(name, num_freq=512)

    fig = make_subplots(
        rows=1, cols=3,
        column_widths=[0.25, 0.4, 0.35],
        subplot_titles=("|h_l| (impulse)", "|H(f)|", "∠H(f) [rad]"),
        horizontal_spacing=0.08,
    )
    # CIR stem
    for tau, h in zip(res.cir_delays_samples, res.cir_taps):
        fig.add_trace(
            go.Scatter(
                x=[tau, tau], y=[0.0, abs(h)],
                mode="lines+markers",
                line=dict(color="#0072B2", width=3),
                marker=dict(color="#0072B2", size=8),
                showlegend=False, hoverinfo="skip",
            ),
            row=1, col=1,
        )
    fig.update_xaxes(title_text="delay (samples)", row=1, col=1)
    fig.update_yaxes(title_text="|h|", row=1, col=1)

    # |H(f)|
    fig.add_trace(
        go.Scatter(
            x=res.freqs_normalized, y=np.abs(res.H),
            mode="lines",
            line=dict(color="#D55E00", width=2),
            showlegend=False,
        ),
        row=1, col=2,
    )
    fig.update_xaxes(title_text="normalized frequency", row=1, col=2)
    fig.update_yaxes(title_text="|H|", row=1, col=2)

    # ∠H(f)
    fig.add_trace(
        go.Scatter(
            x=res.freqs_normalized, y=np.angle(res.H),
            mode="lines",
            line=dict(color="#009E73", width=2),
            showlegend=False,
        ),
        row=1, col=3,
    )
    fig.update_xaxes(title_text="normalized frequency", row=1, col=3)
    fig.update_yaxes(title_text="∠H (rad)", row=1, col=3)

    fig.update_layout(height=380, margin=dict(l=20, r=20, t=40, b=10))
    st.plotly_chart(fig, width="stretch")

    with st.expander("CIR 정의 보기"):
        taps, delays = EXAMPLE_CIRS[name]
        rows = [f"τ={d:>3} samples,  h = {complex(t):.2f}" for t, d in zip(taps, delays)]
        st.code("\n".join(rows), language="text")


# ====================================================== Publication Style

with tab_style:
    st.subheader("같은 데이터, 다른 그림")
    st.caption("matplotlib rcParams 만 바꿨을 때 발표/논문 그림 퀄리티의 차이.")

    ebno_db = np.linspace(0, 14, 8)
    ber_qpsk = 0.5 * sp.erfc(np.sqrt(10.0 ** (ebno_db / 10.0)))
    ber_16 = (3.0 / 8.0) * sp.erfc(np.sqrt((4.0 / 10.0) * 10.0 ** (ebno_db / 10.0)))
    ber_64 = (7.0 / 24.0) * sp.erfc(np.sqrt((6.0 / 42.0) * 10.0 ** (ebno_db / 10.0)))

    def _render_ber_plot(styled: bool):
        fig, ax = plt.subplots(figsize=(5.4, 3.5))
        ax.semilogy(ebno_db, ber_qpsk, "o-", label="QPSK")
        ax.semilogy(ebno_db, ber_16, "s-", label="16QAM")
        ax.semilogy(ebno_db, ber_64, "^-", label="64QAM")
        ax.set_xlabel("Eb/N0 (dB)")
        ax.set_ylabel("BER")
        ax.set_title("Publication style" if styled else "Default")
        ax.legend()
        ax.grid(True)
        buf = io.BytesIO()
        fig.tight_layout()
        fig.savefig(buf, format="png", dpi=150)
        plt.close(fig)
        return buf

    col_a, col_b = st.columns(2)
    with col_a:
        with plt.rc_context(plt.rcParamsDefault):
            buf = _render_ber_plot(styled=False)
        st.image(buf.getvalue(), caption="`plt.rcParamsDefault`", width="stretch")
    with col_b:
        with publication_style():
            buf = _render_ber_plot(styled=True)
        st.image(buf.getvalue(), caption="`with publication_style():`", width="stretch")

    with st.expander("적용한 rcParams 보기"):
        rendered = "\n".join(f"{k!r}: {v!r}" for k, v in PUBLICATION_RC.items() if k != "axes.prop_cycle")
        st.code(rendered, language="python")
        st.caption("및 Wong colorblind-safe palette (`PALETTE`)")
