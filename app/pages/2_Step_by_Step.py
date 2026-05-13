"""Step-by-step walkthrough of the 4-block link-level chain.

Same blocks as `1_Link_Level.py`, but rendered one stage at a time with
small N so a student can *literally* see each bit become a symbol,
travel through the channel, get demapped into an LLR, and get sliced
back into a bit. Inline code (not wrapped in a helper) so the page
source matches what's on the slide.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _ui import PALETTE, apply_style, hero, pill  # noqa: E402

from sionna.phy.mapping import BinarySource, Demapper, Mapper  # noqa: E402
from sionna.phy.utils import compute_ber, ebnodb2no, hard_decisions  # noqa: E402

from src.phy.channels import apply_channel  # noqa: E402

st.set_page_config(
    page_title="Step by Step | Sionna Lecture", page_icon="🔬", layout="wide"
)
apply_style()

hero(
    crumb="세션 2 · DAY 1 · 보충",
    title="🔬 4-블록을 한 스텝씩",
    subtitle="비트 → 심볼 → 수신 심볼 → LLR → 복원 비트 — 각 단계를 따로 들여다봅니다",
)


# --- control card -----------------------------------------------------------

_MOD_OPTIONS = {"QPSK": 2, "16QAM": 4, "64QAM": 6}
_CHANNEL_LABEL = {"awgn": "AWGN", "rayleigh-flat": "Rayleigh (flat)"}

with st.container(border=True):
    st.markdown("**🎛️ 컨트롤** — 작은 N 으로 모든 비트를 다 보여줍니다")
    c1, c2, c3, c4 = st.columns([1, 1, 1.2, 1.5])
    with c1:
        mod_name = st.selectbox("Modulation", list(_MOD_OPTIONS), index=0, key="sbs_mod")
    with c2:
        channel = st.radio(
            "Channel", options=["awgn", "rayleigh-flat"],
            format_func=_CHANNEL_LABEL.get,
            key="sbs_channel", horizontal=False,
        )
    with c3:
        num_symbols = st.select_slider(
            "심볼 개수", options=[2, 4, 8, 16, 32], value=8, key="sbs_n",
            help="N이 작을수록 각 비트와 심볼을 또렷이 볼 수 있습니다.",
        )
    with c4:
        ebno_db = st.slider(
            "Eb/N0 (dB)", -2.0, 20.0, 8.0, 0.5, key="sbs_ebno",
        )


m = _MOD_OPTIONS[mod_name]
num_bits_total = num_symbols * m

st.markdown(
    f"{pill(mod_name, 'info')} "
    f"{pill(_CHANNEL_LABEL[channel], 'accent')} "
    f"{pill(f'N = {num_symbols} 심볼', 'info')} "
    f"{pill(f'총 {num_bits_total} 비트', 'info')} "
    f"{pill(f'Eb/N0 = {ebno_db:g} dB', 'good')}",
    unsafe_allow_html=True,
)
st.write("")


# --- run the chain ----------------------------------------------------------

@st.cache_data(show_spinner=False)
def _run(mod_name: str, channel: str, num_symbols: int, ebno_db: float):
    """Run the chain and return every intermediate tensor.

    Inlined Mapper → channel → Demapper so the page source matches the
    slide's '본체 18줄' chain.
    """
    m = _MOD_OPTIONS[mod_name]
    torch.manual_seed(0)

    source = BinarySource()
    mapper = Mapper("qam", m)
    demapper = Demapper("app", "qam", m)

    bits = source([1, num_symbols * m])
    x = mapper(bits)

    no = ebnodb2no(torch.tensor(float(ebno_db)), m, coderate=1.0)
    y_plot, y_demap, no_demap = apply_channel(channel, x, no)

    llr = demapper(y_demap, no_demap)
    bits_hat = hard_decisions(llr)
    ber = float(compute_ber(bits, bits_hat))

    # also enumerate the full ideal constellation for plotting
    M = 2 ** m
    all_idx = torch.arange(M)
    bit_patterns = ((all_idx[:, None] >> torch.arange(m - 1, -1, -1)[None, :]) & 1).float()
    ideal = mapper(bit_patterns.reshape(1, -1)).reshape(M)

    return {
        "bits": bits.detach().cpu().numpy().astype(int).flatten(),
        "x": x.detach().cpu().numpy().flatten(),
        "y_plot": y_plot.detach().cpu().numpy().flatten(),
        "y_demap": y_demap.detach().cpu().numpy().flatten(),
        "no": float(no) if no.numel() == 1 else None,
        "llr": llr.detach().cpu().numpy().flatten(),
        "bits_hat": bits_hat.detach().cpu().numpy().astype(int).flatten(),
        "ideal": ideal.detach().cpu().numpy(),
        "bit_patterns": bit_patterns.numpy().astype(int),
        "ber": ber,
    }


run = _run(mod_name, channel, num_symbols, ebno_db)


def _bit_label(bits_row) -> str:
    """e.g. [0,1] -> '01'."""
    return "".join(str(int(b)) for b in bits_row)


# === Step 1: 비트 → 심볼 ====================================================

with st.container(border=True):
    st.subheader("① 비트 → 심볼  (Mapper)")
    st.caption(
        f"{num_bits_total} 개의 비트를 **{m} 비트씩 묶어서** 복소 평면 위의 점 하나로 보냅니다. "
        f"{mod_name} 의 constellation 은 총 {2**m} 점."
    )

    col_bits, col_const = st.columns([1.6, 1.0])

    with col_bits:
        # Bit strip — colored boxes, group separators every m bits
        bits = run["bits"]
        N = len(bits)
        fig = go.Figure()
        colors = [PALETTE["muted"] if b == 0 else PALETTE["primary"] for b in bits]
        fig.add_scatter(
            x=list(range(N)), y=[0] * N,
            mode="markers+text",
            marker=dict(size=30, color=colors, symbol="square",
                         line=dict(color="rgba(0,0,0,0.3)", width=1)),
            text=[str(b) for b in bits],
            textfont=dict(color="white", size=13),
            hoverinfo="skip", showlegend=False,
        )
        # group separators
        for i in range(m, N, m):
            fig.add_vline(
                x=i - 0.5,
                line=dict(color="rgba(128,128,128,0.6)", dash="dash", width=1),
            )
        # group labels above (which symbol each bit-group becomes)
        for g, start in enumerate(range(0, N, m)):
            tag = _bit_label(bits[start:start + m])
            fig.add_annotation(
                x=start + (m - 1) / 2, y=0.55,
                text=f"<b>S{g}</b>:{tag}", showarrow=False,
                font=dict(size=11, color=PALETTE["accent"]),
            )
        fig.update_layout(
            height=130, margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(visible=False, range=[-0.7, N - 0.3]),
            yaxis=dict(visible=False, range=[-0.8, 0.9]),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            f"색이 있는 칸 = 1, 회색 칸 = 0. 점선이 **심볼 경계** — 매 {m} 비트마다 하나의 심볼."
        )

    with col_const:
        # constellation showing all ideal points, with the chosen ones highlighted
        ideal = run["ideal"]
        bit_patterns = run["bit_patterns"]
        x = run["x"]

        fig = go.Figure()
        # all ideal points
        fig.add_scatter(
            x=ideal.real, y=ideal.imag,
            mode="markers+text",
            marker=dict(size=10, color=PALETTE["muted"], symbol="x",
                         line=dict(width=1.5, color=PALETTE["muted"])),
            text=[_bit_label(bp) for bp in bit_patterns],
            textposition="top center",
            textfont=dict(size=9, color=PALETTE["muted"]),
            name="이상점", hoverinfo="text",
        )
        # chosen ones (the actual x's) — same locations as a subset of ideal
        fig.add_scatter(
            x=x.real, y=x.imag,
            mode="markers",
            marker=dict(size=14, color=PALETTE["accent"], symbol="circle",
                         line=dict(width=2, color="white")),
            name="이번에 보낼 점", hoverinfo="skip",
        )
        lim = float(np.max(np.abs(ideal.real))) * 1.4
        fig.update_layout(
            height=300,
            margin=dict(l=10, r=10, t=20, b=10),
            xaxis=dict(title="I", scaleanchor="y", range=[-lim, lim],
                       zeroline=True, zerolinecolor="rgba(128,128,128,0.3)",
                       gridcolor="rgba(128,128,128,0.15)"),
            yaxis=dict(title="Q", range=[-lim, lim],
                       zeroline=True, zerolinecolor="rgba(128,128,128,0.3)",
                       gridcolor="rgba(128,128,128,0.15)"),
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            f"회색 X = {mod_name} 의 {2**m} 이상점. 색 있는 점 = 이번에 보낼 {N//m} 개 (중복 가능)."
        )


# === Step 2: 심볼 → 수신 심볼 ===============================================

with st.container(border=True):
    st.subheader("② 심볼 → 수신 심볼  (Channel)")
    no = run["no"]
    if no is not None:
        st.caption(
            f"채널이 각 심볼에 잡음을 더합니다. AWGN 의 경우 잡음 분산 N₀ ≈ **{no:.3f}**. "
            "Rayleigh-flat 은 매 심볼마다 랜덤한 곱셈도 추가됩니다."
        )
    else:
        st.caption("Rayleigh-flat — 매 심볼마다 채널 h 가 다르므로 노이즈도 심볼별로 다릅니다.")

    x = run["x"]
    y = run["y_plot"]
    ideal = run["ideal"]

    # 2-panel constellation: TX (clean) | RX (received)
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("송신 (Mapper 출력)", "수신 (채널 통과 후)"),
        horizontal_spacing=0.08,
    )
    lim = float(max(np.abs(np.r_[ideal.real, y.real]).max(),
                    np.abs(np.r_[ideal.imag, y.imag]).max())) * 1.15

    # left: TX
    fig.add_trace(go.Scatter(
        x=ideal.real, y=ideal.imag,
        mode="markers",
        marker=dict(size=9, color=PALETTE["muted"], symbol="x"),
        name="이상점", hoverinfo="skip", showlegend=False,
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=x.real, y=x.imag,
        mode="markers+text",
        marker=dict(size=14, color=PALETTE["accent"], symbol="circle",
                     line=dict(width=2, color="white")),
        text=[f"S{i}" for i in range(len(x))],
        textposition="top center", textfont=dict(size=9, color=PALETTE["accent"]),
        name="송신", hoverinfo="skip", showlegend=False,
    ), row=1, col=1)

    # right: RX with arrows from TX to RX
    fig.add_trace(go.Scatter(
        x=ideal.real, y=ideal.imag,
        mode="markers",
        marker=dict(size=9, color=PALETTE["muted"], symbol="x"),
        name="이상점", hoverinfo="skip", showlegend=False,
    ), row=1, col=2)
    # arrows
    for xi, yi in zip(x, y):
        fig.add_trace(go.Scatter(
            x=[xi.real, yi.real], y=[xi.imag, yi.imag],
            mode="lines",
            line=dict(color=PALETTE["accent"], width=1, dash="dot"),
            opacity=0.5, hoverinfo="skip", showlegend=False,
        ), row=1, col=2)
    fig.add_trace(go.Scatter(
        x=y.real, y=y.imag,
        mode="markers+text",
        marker=dict(size=12, color=PALETTE["primary"], symbol="circle",
                     line=dict(width=2, color="white")),
        text=[f"S{i}" for i in range(len(y))],
        textposition="top center", textfont=dict(size=9, color=PALETTE["primary"]),
        name="수신", hoverinfo="skip", showlegend=False,
    ), row=1, col=2)

    for c in (1, 2):
        fig.update_xaxes(
            title_text="I", scaleanchor="y" if c == 1 else None,
            range=[-lim, lim], row=1, col=c,
            zeroline=True, zerolinecolor="rgba(128,128,128,0.3)",
            gridcolor="rgba(128,128,128,0.15)",
        )
        fig.update_yaxes(
            title_text="Q" if c == 1 else None, range=[-lim, lim], row=1, col=c,
            scaleanchor=f"x{c}" if c == 2 else None,
            zeroline=True, zerolinecolor="rgba(128,128,128,0.3)",
            gridcolor="rgba(128,128,128,0.15)",
        )
    fig.update_layout(
        height=400, margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, width="stretch")

    # quick stats
    delta = np.abs(y - x)
    c1, c2, c3 = st.columns(3)
    c1.metric("평균 변위 |y − x|", f"{delta.mean():.3f}")
    c2.metric("최대 변위", f"{delta.max():.3f}")
    c3.metric(
        "이상점에서 가장 먼 수신점",
        f"{float(np.min(np.abs(y[:, None] - ideal[None, :]).min(axis=1).max())):.3f}",
        help="수신점이 가장 가까운 이상점에서 얼마나 벗어났는지의 최댓값. 이 값이 인접 점 간격의 절반을 넘으면 demap 에러 위험.",
    )


# === Step 3: 수신 심볼 → LLR (한 심볼 선택) =================================

with st.container(border=True):
    st.subheader("③ 수신 심볼 → LLR  (Demapper)")
    st.caption(
        "한 심볼에 집중해서 LLR 계산이 어떻게 일어나는지 봅시다. "
        "LLR = 로그 우도비 = 각 비트가 0/1 일 확률의 로그 비율."
    )

    sym_idx = st.slider(
        "들여다 볼 심볼", min_value=0, max_value=num_symbols - 1, value=0, key="sbs_sym",
    )

    y_one = run["y_demap"][sym_idx]
    ideal = run["ideal"]
    bit_patterns = run["bit_patterns"]
    bits_for_sym = run["bits"][sym_idx * m:(sym_idx + 1) * m]
    llr_for_sym = run["llr"][sym_idx * m:(sym_idx + 1) * m]
    bhat_for_sym = run["bits_hat"][sym_idx * m:(sym_idx + 1) * m]

    col_const, col_calc = st.columns([1.0, 1.4])

    with col_const:
        fig = go.Figure()
        fig.add_scatter(
            x=ideal.real, y=ideal.imag,
            mode="markers+text",
            marker=dict(size=10, color=PALETTE["muted"], symbol="x"),
            text=[_bit_label(bp) for bp in bit_patterns],
            textposition="top center", textfont=dict(size=10, color=PALETTE["muted"]),
            name="이상점", hoverinfo="skip", showlegend=False,
        )
        # distance lines from y to each ideal
        for ip in ideal:
            fig.add_scatter(
                x=[y_one.real, ip.real], y=[y_one.imag, ip.imag],
                mode="lines",
                line=dict(color="rgba(128,128,128,0.35)", width=1, dash="dot"),
                hoverinfo="skip", showlegend=False,
            )
        # received point
        fig.add_scatter(
            x=[y_one.real], y=[y_one.imag],
            mode="markers+text",
            marker=dict(size=18, color=PALETTE["primary"], symbol="circle",
                         line=dict(width=2.5, color="white")),
            text=[f"  y(S{sym_idx})"], textposition="middle right",
            textfont=dict(size=12, color=PALETTE["primary"]),
            hoverinfo="skip", showlegend=False,
        )
        lim = float(np.max(np.abs(ideal.real))) * 1.35
        fig.update_layout(
            height=330, margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(title="I", scaleanchor="y", range=[-lim, lim],
                       zeroline=True, zerolinecolor="rgba(128,128,128,0.3)",
                       gridcolor="rgba(128,128,128,0.15)"),
            yaxis=dict(title="Q", range=[-lim, lim],
                       zeroline=True, zerolinecolor="rgba(128,128,128,0.3)",
                       gridcolor="rgba(128,128,128,0.15)"),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "수신점 y 에서 각 이상점까지의 거리를 잰 뒤, "
            "**가까운 점일수록 높은 가중치** 로 우도를 합산합니다."
        )

    with col_calc:
        # Per-bit LLR bars
        bit_indices = list(range(m))
        bar_colors = [
            PALETTE["good"] if (b == bh) else PALETTE["accent"]
            for b, bh in zip(bits_for_sym, bhat_for_sym)
        ]
        fig = go.Figure()
        fig.add_bar(
            x=[f"비트 {i}" for i in bit_indices],
            y=llr_for_sym,
            marker_color=bar_colors,
            text=[f"{v:+.2f}" for v in llr_for_sym],
            textposition="outside",
        )
        fig.add_hline(
            y=0, line=dict(color="rgba(128,128,128,0.6)", dash="dash"),
            annotation_text="LLR = 0 (결정 경계)", annotation_position="top left",
        )
        peak = float(max(abs(llr_for_sym).max(), 1.0)) * 1.4
        fig.update_layout(
            height=320, margin=dict(l=10, r=10, t=10, b=10),
            yaxis=dict(title="LLR", range=[-peak, peak],
                       gridcolor="rgba(128,128,128,0.15)"),
            xaxis=dict(gridcolor="rgba(128,128,128,0.15)"),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, width="stretch")
        st.markdown(
            f"**부호 → 비트 결정** · Sionna 컨벤션: LLR > 0 → 1, LLR < 0 → 0  \n"
            f"송신: `{_bit_label(bits_for_sym)}` · 복원: `{_bit_label(bhat_for_sym)}` · "
            + ("✅ 일치" if list(bits_for_sym) == list(bhat_for_sym) else "❌ 불일치")
        )


# === Step 4: LLR → 비트 (모든 심볼 한 번에) =================================

with st.container(border=True):
    st.subheader("④ LLR → 비트  (Hard decision + BER)")
    st.caption(
        "모든 비트의 LLR 을 부호로 자른 뒤, 원본 비트와 비교해서 BER 산출."
    )

    bits = run["bits"]
    bhat = run["bits_hat"]
    llrs = run["llr"]
    errors = bits != bhat

    # LLR bar chart for all bits
    fig = go.Figure()
    bar_colors = np.where(errors, PALETTE["accent"], PALETTE["good"])
    fig.add_bar(
        x=list(range(len(llrs))),
        y=llrs,
        marker_color=bar_colors.tolist(),
        hovertext=[
            f"비트 {i}<br>송신 {b} → 복원 {bh}<br>LLR {l:+.2f}"
            f"<br>{'❌ 에러' if e else '✓'}"
            for i, (b, bh, l, e) in enumerate(zip(bits, bhat, llrs, errors))
        ],
        hoverinfo="text",
    )
    fig.add_hline(y=0, line=dict(color="rgba(128,128,128,0.7)", dash="dash"))
    # symbol-boundary verticals
    for i in range(m, len(llrs), m):
        fig.add_vline(
            x=i - 0.5,
            line=dict(color="rgba(128,128,128,0.25)", dash="dot", width=1),
        )
    fig.update_layout(
        height=280, margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(title="비트 인덱스", gridcolor="rgba(128,128,128,0.15)"),
        yaxis=dict(title="LLR", gridcolor="rgba(128,128,128,0.15)"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "초록 막대 = 올바르게 복원, 주황 막대 = 에러. "
        "점선 = 심볼 경계, 가로 점선 = LLR=0 결정 임계."
    )

    # bit comparison strip
    cmp_fig = go.Figure()
    # row 0 = original, row 1 = decoded
    for row, (label, seq, base_color) in enumerate([
        ("송신", bits, PALETTE["primary"]),
        ("복원", bhat, PALETTE["good"]),
    ]):
        for i, b in enumerate(seq):
            c = PALETTE["accent"] if errors[i] and label == "복원" else (
                base_color if b else PALETTE["muted"]
            )
            cmp_fig.add_shape(
                type="rect", xref="x", yref="y",
                x0=i - 0.4, x1=i + 0.4, y0=row - 0.4, y1=row + 0.4,
                line=dict(width=0.5, color="rgba(0,0,0,0.4)"),
                fillcolor=c, opacity=0.85,
            )
            cmp_fig.add_annotation(
                x=i, y=row, text=str(int(b)), showarrow=False,
                font=dict(color="white", size=12),
            )
    cmp_fig.add_annotation(x=-1, y=0, text="<b>송신</b>", showarrow=False, xanchor="right")
    cmp_fig.add_annotation(x=-1, y=1, text="<b>복원</b>", showarrow=False, xanchor="right")
    cmp_fig.update_layout(
        height=130, margin=dict(l=80, r=10, t=10, b=10),
        xaxis=dict(visible=False, range=[-2, len(bits) - 0.5]),
        yaxis=dict(visible=False, range=[-0.6, 1.6]),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    st.plotly_chart(cmp_fig, width="stretch")

    n_err = int(errors.sum())
    cA, cB, cC = st.columns(3)
    cA.metric("총 비트", f"{len(bits)}")
    cB.metric("에러 비트", f"{n_err}", help="송신과 복원이 다른 위치의 개수")
    cC.metric(
        "BER (이번 N=작은 샘플)",
        f"{run['ber']:.3f}" if n_err > 0 else "0.000",
        help="이 페이지의 작은 N 으로는 BER 통계가 부정확해요. 실제 곡선은 Link-Level 페이지의 sweep 를 사용.",
    )
