"""Visualize how AWGN and Rayleigh-flat actually distort the signal.

Each channel gets its own tab with: the math, a noise cloud around a
single reference symbol, the underlying distributions, and (for Rayleigh)
the ZF equalization story including deep-fade moments. Sample counts are
big (~5000) so the empirical distributions match the theoretical curves.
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

from scipy import stats as _stats  # noqa: E402

from sionna.phy.channel import AWGN, FlatFadingChannel  # noqa: E402
from sionna.phy.utils import ebnodb2no  # noqa: E402

st.set_page_config(
    page_title="Channel Models | Sionna Lecture", page_icon="🌫️", layout="wide"
)
apply_style()

hero(
    crumb="세션 2 · DAY 1 · 보충",
    title="🌫️ 채널/노이즈 모델 들여다보기",
    subtitle="AWGN 과 Rayleigh-flat 가 신호에 무엇을 <i>정확히</i> 더하고 곱하나",
)


# --- control card -----------------------------------------------------------

with st.container(border=True):
    st.markdown("**🎛️ 컨트롤** — 모든 분포는 표본 수가 클수록 이론값에 수렴")
    c1, c2 = st.columns([1.3, 1.0])
    with c1:
        ebno_db = st.slider(
            "Eb/N0 (dB)", -2.0, 20.0, 8.0, 0.5, key="chm_ebno",
            help="신호 대 잡음 비. AWGN 의 잡음 분산 N₀ 와 Rayleigh 의 등화 후 노이즈 분산을 결정.",
        )
    with c2:
        num_samples = st.select_slider(
            "샘플 수", options=[500, 2000, 5000, 10000], value=5000,
            key="chm_samples",
            help="구름·히스토그램을 그리는 데 쓰는 심볼 수. 클수록 부드럽고 이론값에 근접.",
        )

# Reference point — top-right QPSK corner. Fixed because the physics
# doesn't depend on which point we centre the cloud around.
REF_POINT = complex(1.0, 1.0) / np.sqrt(2)
NUM_BITS_PER_SYMBOL = 2  # QPSK — only used for ebnodb2no, not for the demo math

st.markdown(
    f"{pill(f'Eb/N0 = {ebno_db:g} dB', 'info')} "
    f"{pill(f'{num_samples:,} samples', 'info')} "
    f"{pill(f'reference x = ({REF_POINT.real:.3f}, {REF_POINT.imag:.3f})', 'accent')}",
    unsafe_allow_html=True,
)
st.write("")


# --- shared sample generators ----------------------------------------------

@st.cache_data(show_spinner=False)
def _run_awgn(ebno_db: float, n: int):
    torch.manual_seed(0)
    x_t = torch.full((1, n), REF_POINT, dtype=torch.complex64)
    no_t = ebnodb2no(torch.tensor(float(ebno_db)), NUM_BITS_PER_SYMBOL, coderate=1.0)
    y_t = AWGN()(x_t, no_t)
    # Pull to CPU/numpy before doing arithmetic so we don't trip on
    # cuda↔cpu mixing if Sionna decided to put y on the GPU.
    y = y_t.detach().cpu().numpy().flatten()
    x = x_t.detach().cpu().numpy().flatten()
    return {
        "y": y,
        "noise": y - x,
        "no": float(no_t.detach().cpu()),
    }


@st.cache_data(show_spinner=False)
def _run_rayleigh(ebno_db: float, n: int):
    torch.manual_seed(0)
    x_t = torch.full((n, 1), REF_POINT, dtype=torch.complex64)
    no_t = ebnodb2no(torch.tensor(float(ebno_db)), NUM_BITS_PER_SYMBOL, coderate=1.0)
    ch = FlatFadingChannel(num_tx_ant=1, num_rx_ant=1, return_channel=True)
    y_b, h_t = ch(x_t, no_t)
    y = y_b.detach().cpu().numpy().reshape(-1)
    h = h_t.detach().cpu().numpy().reshape(-1)
    # ZF equalize using the *known* channel (numpy division)
    y_eq = y / h
    return {
        "y": y,
        "y_eq": y_eq,
        "h": h,
        "no": float(no_t.detach().cpu()),
    }


@st.cache_data(show_spinner=False)
def _run_rician(ebno_db: float, n: int, K_db: float):
    """Rician-flat = LOS + scattered Rayleigh, normalized so E[|h|²]=1.

    Sionna doesn't ship a SISO Rician channel directly, so we build one on
    top of FlatFadingChannel: ``h_rician = sqrt(K/(K+1)) + sqrt(1/(K+1)) * h_rayl``.
    """
    K_lin = 10.0 ** (K_db / 10.0)
    torch.manual_seed(0)
    x_t = torch.full((n, 1), REF_POINT, dtype=torch.complex64)
    no_t = ebnodb2no(torch.tensor(float(ebno_db)), NUM_BITS_PER_SYMBOL, coderate=1.0)
    ch = FlatFadingChannel(num_tx_ant=1, num_rx_ant=1, return_channel=True)
    y_rayl_t, h_rayl_t = ch(x_t, no_t)

    # Pull to numpy, recover the noise samples, then re-apply with Rician h.
    y_rayl = y_rayl_t.detach().cpu().numpy().reshape(-1)
    h_rayl = h_rayl_t.detach().cpu().numpy().reshape(-1)
    x_np = x_t.detach().cpu().numpy().reshape(-1)
    n_samples = y_rayl - h_rayl * x_np

    los = np.sqrt(K_lin / (K_lin + 1))   # deterministic LOS component (real)
    scat = np.sqrt(1.0 / (K_lin + 1))     # scattered scaling
    h = los + scat * h_rayl

    y = h * x_np + n_samples
    y_eq = y / h
    return {
        "y": y,
        "y_eq": y_eq,
        "h": h,
        "K_db": K_db,
        "K_lin": K_lin,
        "los_mag": los,
        "no": float(no_t.detach().cpu()),
    }


# --- helper: ideal QPSK constellation for backdrop --------------------------

_IDEAL_QPSK = np.array(
    [complex(1, 1), complex(1, -1), complex(-1, 1), complex(-1, -1)]
) / np.sqrt(2)


def _backdrop_traces(fig, *, row=None, col=None):
    """Add the four ideal QPSK points as faded X markers."""
    args = {} if row is None else {"row": row, "col": col}
    fig.add_trace(go.Scatter(
        x=_IDEAL_QPSK.real, y=_IDEAL_QPSK.imag,
        mode="markers",
        marker=dict(size=11, color=PALETTE["muted"], symbol="x",
                     line=dict(width=1.5, color=PALETTE["muted"])),
        name="이상점", hoverinfo="skip", showlegend=False,
    ), **args)


# --- tabs -------------------------------------------------------------------

tab_awgn, tab_rayl, tab_rici = st.tabs([
    "🌫 AWGN", "🌊 Rayleigh-flat", "🛰 Rician-flat",
])


# ============================================================== AWGN
with tab_awgn:
    # ----- Section ⓪: when does AWGN dominate?
    with st.container(border=True):
        st.subheader("💡 언제 일어나나")
        st.markdown(
            "AWGN 만 있는 채널은 **반사·산란 경로가 거의 없는** 환경의 모델입니다. "
            "수신기 내부의 **열잡음 (thermal noise)** 이 지배적인 SNR 손실 원인."
        )
        st.markdown(
            "- **광케이블·유선** — 광자/전자 잡음 외엔 페이딩 없음\n"
            "- **딥스페이스 통신** — Voyager 처럼 반사체가 전혀 없는 환경\n"
            "- **시야가 깨끗한 위성통신** (강한 LOS, 산란 약함) — 보통 Rician 의 K→∞ 극한으로 더 잘 모델링\n"
            "- 통신 수업의 *교과서 baseline* — BER 폐형식 (Q-함수) 이 나오는 유일한 채널"
        )

    # ----- Section A: math
    with st.container(border=True):
        st.subheader("① 수식 — 단순히 더해지는 가우시안 잡음")
        st.latex(r"y = x + n, \qquad n \sim \mathcal{CN}(0,\ N_0)")
        st.markdown(
            "- **n** 은 평균 0, 분산 N₀ 의 *원형* 복소 가우시안. Re(n), Im(n) 둘 다 평균 0, 분산 N₀/2.\n"
            "- 채널은 신호 x 를 **그대로** 통과시키고 잡음만 더함. 따라서 송수신 constellation 은 *같은 자리*."
        )

    data = _run_awgn(ebno_db, num_samples)
    no = data["no"]
    sigma_per_dim = np.sqrt(no / 2)

    # ----- Section B: noise cloud around reference
    with st.container(border=True):
        st.subheader("② 잡음 구름  (한 점 주위로 N₀ 만큼 퍼짐)")
        st.caption(
            f"같은 송신점 x 를 {num_samples:,} 번 보냈을 때 받은 위치들. "
            f"이론적 표준편차: σ = √(N₀/2) ≈ {sigma_per_dim:.3f}"
        )

        y = data["y"]
        fig = go.Figure()
        _backdrop_traces(fig)
        # noise cloud
        fig.add_scatter(
            x=y.real, y=y.imag, mode="markers",
            marker=dict(size=3, color=PALETTE["primary"], opacity=0.35),
            name="수신점", hoverinfo="skip", showlegend=False,
        )
        # 1σ and 2σ circles around the reference point
        theta = np.linspace(0, 2 * np.pi, 100)
        for k, dash in [(1, "dot"), (2, "dash")]:
            fig.add_scatter(
                x=REF_POINT.real + k * sigma_per_dim * np.cos(theta),
                y=REF_POINT.imag + k * sigma_per_dim * np.sin(theta),
                mode="lines",
                line=dict(color=PALETTE["accent"], width=1.5, dash=dash),
                name=f"{k}σ", hoverinfo="skip",
            )
        # ref point on top
        fig.add_scatter(
            x=[REF_POINT.real], y=[REF_POINT.imag],
            mode="markers",
            marker=dict(size=16, color=PALETTE["accent"], symbol="circle",
                         line=dict(width=2, color="white")),
            name="송신 x", hoverinfo="skip",
        )
        lim = 1.4
        fig.update_layout(
            height=420,
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(title="I", scaleanchor="y", range=[-lim, lim],
                       zeroline=True, zerolinecolor="rgba(128,128,128,0.3)",
                       gridcolor="rgba(128,128,128,0.15)"),
            yaxis=dict(title="Q", range=[-lim, lim],
                       zeroline=True, zerolinecolor="rgba(128,128,128,0.3)",
                       gridcolor="rgba(128,128,128,0.15)"),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(yanchor="top", y=0.98, xanchor="left", x=0.02,
                        bgcolor="rgba(255,255,255,0.6)"),
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "주황 점 = 송신점 x. 점선/대시 원 = 1σ / 2σ 등고선 — 점의 ~68% 가 1σ 안, ~95% 가 2σ 안."
        )

    # ----- Section C: noise histograms
    with st.container(border=True):
        st.subheader("③ 잡음 n 의 분포  (이론 vs 실측)")
        st.caption(
            "잡음 n = y − x 를 실수부 / 허수부로 쪼개면, 둘 다 분산 N₀/2 의 가우시안. "
            "막대 = 실측 히스토그램, 선 = 이론 PDF."
        )

        noise = data["noise"]
        bins = np.linspace(-4 * sigma_per_dim, 4 * sigma_per_dim, 60)

        def _gaussian_pdf(x, sigma):
            return np.exp(-x ** 2 / (2 * sigma ** 2)) / np.sqrt(2 * np.pi) / sigma

        x_curve = np.linspace(bins[0], bins[-1], 200)
        y_curve = _gaussian_pdf(x_curve, sigma_per_dim)

        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=("Re(n) — 실수부 잡음", "Im(n) — 허수부 잡음"),
            horizontal_spacing=0.08,
        )
        for c, arr in [(1, noise.real), (2, noise.imag)]:
            fig.add_trace(go.Histogram(
                x=arr, xbins=dict(start=bins[0], end=bins[-1],
                                   size=(bins[-1] - bins[0]) / len(bins)),
                histnorm="probability density",
                marker_color=PALETTE["primary"], opacity=0.7,
                showlegend=False,
            ), row=1, col=c)
            fig.add_trace(go.Scatter(
                x=x_curve, y=y_curve, mode="lines",
                line=dict(color=PALETTE["accent"], width=2.5),
                name=f"이론 N(0, N₀/2)", showlegend=(c == 1),
            ), row=1, col=c)
            fig.update_xaxes(title_text="noise value", row=1, col=c,
                             gridcolor="rgba(128,128,128,0.15)")
            fig.update_yaxes(title_text="density" if c == 1 else None, row=1, col=c,
                             gridcolor="rgba(128,128,128,0.15)")

        fig.update_layout(
            height=320, margin=dict(l=10, r=10, t=40, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(yanchor="top", y=0.98, xanchor="right", x=0.98,
                        bgcolor="rgba(255,255,255,0.6)"),
        )
        st.plotly_chart(fig, width="stretch")

        m1, m2, m3 = st.columns(3)
        m1.metric("실측 std (Re)", f"{noise.real.std():.4f}")
        m2.metric("실측 std (Im)", f"{noise.imag.std():.4f}")
        m3.metric("이론 √(N₀/2)", f"{sigma_per_dim:.4f}")


# ============================================================== Rayleigh
with tab_rayl:
    data_r = _run_rayleigh(ebno_db, num_samples)
    no = data_r["no"]
    sigma_per_dim = np.sqrt(no / 2)
    h = data_r["h"]
    y = data_r["y"]
    y_eq = data_r["y_eq"]

    # ----- Section ⓪: when does Rayleigh apply?
    with st.container(border=True):
        st.subheader("💡 언제 일어나나 — 다중경로의 통계적 결과")
        st.markdown(
            "Rayleigh-flat 은 **반사체가 많은 NLOS (line-of-sight 없음) 무선 환경**의 표준 모델입니다. "
            "휴대폰 신호가 우리 일상에서 받는 가장 흔한 채널 모양."
        )

        st.markdown("##### 어디서 일어나나")
        st.markdown(
            "- **도시 모바일** — 빌딩 벽·창문·차량 등에서 수십 개 경로가 반사·회절·산란\n"
            "- **실내 무선** — 벽·천장·가구·사람들이 반사체\n"
            "- **터널/지하주차장** — 직접 시선 없이 다중 반사만 존재\n"
            "- 송수신 사이 **직접 경로 (LOS) 가 막혀 있어야** Rayleigh. 살아있으면 Rician 으로."
        )

        st.markdown("##### 무엇이 일어나나")
        st.markdown(
            "송신기로부터 출발한 신호가 건물·산·차량 같은 장애물에 부딪혀 **여러 경로로 갈라져서** "
            "수신기에 도달합니다. 각 경로는 진폭이 다르고 지연도 다르므로 **위상도 다르게** 도착해요. "
            "수신기에서는 이 경로들이 모두 합쳐지면서 — 어떤 순간엔 **보강 간섭** (= 신호 강해짐), "
            "어떤 순간엔 **상쇄 간섭** (= 신호 약해짐) — 이렇게 진폭이 **시간에 따라 빠르게 흔들립니다**. "
            "이 흔들리는 진폭의 *포락선 (envelope)* 을 통계적으로 본 모양이 바로 **Rayleigh 분포**."
        )

        st.markdown("##### 일상의 예")
        st.markdown(
            "- 도심에서 휴대폰 들고 걸을 때 **신호 막대기가 한두 칸씩 왔다갔다** 하는 현상의 주된 원인\n"
            "- 지하철에서 영상이 잠깐씩 끊기는 *deep fade* 순간들\n"
            "- 해양학에서 파도 높이 분포에도 같은 분포 — 같은 'random sum' 메커니즘"
        )

        st.markdown("##### 'flat' 의 의미")
        st.markdown(
            "모든 경로의 **지연 차이가 심볼 주기보다 훨씬 짧음**. 주파수 영역에서는 "
            "채널이 전 대역에 걸쳐 *같은 복소 게인* → 'frequency-flat'. "
            "지연이 크면 multipath (TDL/CDL) 로 가야 하고, OFDM 컨텍스트가 필요."
        )

        st.markdown("##### 공학적 함의")
        st.markdown(
            "Deep fade 순간이 반드시 일어나기 때문에, 같은 평균 SNR 에서도 Rayleigh 의 BER 은 "
            "AWGN 보다 훨씬 나쁩니다. 이를 극복하려고 **다이버시티 (안테나/시간/주파수 여럿 사용)** 와 "
            "**오류 정정 코드 (LDPC/Polar)** 를 씁니다. → 다음 페이지에서 LDPC 의 위력을 직접 볼 수 있어요."
        )

    # ----- Section ⓪.5: Ray Tracing → Rayleigh connection
    with st.container(border=True):
        st.subheader("🛰 Ray Tracing 과 Rayleigh 분포는 어떻게 연결되나")
        st.markdown(
            "직관: **Ray Tracing 은 한 위치의 *결정적* 답을 주고, Rayleigh 는 그 결과들이 모인 *통계적* 분포다.**"
        )
        st.markdown(
            "- Ray tracing → 특정 송수신 위치에서 building 1, 2, … 를 거쳐오는 각 경로의 "
            "진폭 $a_i$ 와 지연 $\\tau_i$ 를 *계산*. 한 주파수에서 합치면:"
        )
        st.latex(r"h \;=\; \sum_{i=1}^{N} a_i \cdot e^{j 2\pi f \tau_i}")
        st.markdown(
            "- 수신점을 **수 cm 옮기기만 해도** $\\tau_i$ 가 변해서 위상이 빙글 돌고 → $h$ 값이 크게 바뀜.\n"
            "- 그래서 *위치를 격자로 sweep* 하거나 *시간이 흐름에 따라* $h$ 를 모아 보면 — "
            "수많은 독립적 (또는 약하게 의존적) 복소 합이 나옴.\n"
            "- 중심극한정리 → $h$ 가 **복소 가우시안** 으로 수렴 → $|h|$ 가 **Rayleigh 분포**."
        )
        st.markdown(
            "**즉:**\n"
            "- 우리가 [Ray Tracing 페이지](/Ray_Tracing) 에서 보는 한 장면의 결과 = $h$ 의 *한 realization*\n"
            "- 이 페이지의 Rayleigh 분포 = 그 realization 들이 **수신 위치 / 시간을 가로질러** 따르는 통계"
        )
        st.markdown(
            "아래 시각화는 그 메커니즘을 *축소판* 으로 보여줍니다 — N 개의 임의 위상 경로를 합산하면 "
            "N 이 클수록 |합| 의 분포가 Rayleigh 에 수렴."
        )

        N_paths = st.slider(
            "경로 수 N", min_value=1, max_value=50, value=12, step=1,
            key="rayl_npaths",
            help="N=1 일 때는 단일 경로 (결정적), N≥10 정도면 |h| 가 Rayleigh 에 수렴.",
        )

        # ----- one example realization: vector chain
        rng = np.random.default_rng(1)
        phases_one = rng.uniform(-np.pi, np.pi, size=N_paths)
        paths_one = np.exp(1j * phases_one) / np.sqrt(N_paths)
        cumsum = np.concatenate([[0 + 0j], np.cumsum(paths_one)])

        col_chain, col_hist = st.columns([1.0, 1.2])

        with col_chain:
            fig = go.Figure()
            # head-to-tail vector chain
            fig.add_scatter(
                x=cumsum.real, y=cumsum.imag,
                mode="lines+markers",
                line=dict(color=PALETTE["primary"], width=1.5),
                marker=dict(size=4, color=PALETTE["primary"], opacity=0.6),
                name="경로 합산", hoverinfo="skip", showlegend=False,
            )
            # endpoint = h
            fig.add_scatter(
                x=[cumsum[-1].real], y=[cumsum[-1].imag],
                mode="markers",
                marker=dict(size=14, color=PALETTE["accent"], symbol="star",
                             line=dict(width=2, color="white")),
                name="최종 h", hoverinfo="skip",
            )
            # origin
            fig.add_scatter(
                x=[0], y=[0], mode="markers",
                marker=dict(size=8, color=PALETTE["muted"], symbol="circle-open",
                             line=dict(width=2)),
                name="시작점", hoverinfo="skip",
            )
            # unit circle for reference
            theta = np.linspace(0, 2 * np.pi, 100)
            fig.add_scatter(
                x=np.cos(theta), y=np.sin(theta),
                mode="lines",
                line=dict(color="rgba(128,128,128,0.4)", width=1, dash="dot"),
                hoverinfo="skip", showlegend=False,
            )
            lim = 1.5
            fig.update_layout(
                height=320, margin=dict(l=10, r=10, t=10, b=10),
                xaxis=dict(title="Re", scaleanchor="y", range=[-lim, lim],
                           zeroline=True, zerolinecolor="rgba(128,128,128,0.3)",
                           gridcolor="rgba(128,128,128,0.15)"),
                yaxis=dict(title="Im", range=[-lim, lim],
                           zeroline=True, zerolinecolor="rgba(128,128,128,0.3)",
                           gridcolor="rgba(128,128,128,0.15)"),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(yanchor="top", y=0.98, xanchor="left", x=0.02,
                            bgcolor="rgba(255,255,255,0.6)"),
            )
            st.plotly_chart(fig, width="stretch")
            st.caption(
                f"한 realization: {N_paths} 개 경로를 head-to-tail 로 더해서 별 표시가 그 합 h. "
                "수신점이 살짝 움직이면 각 화살표 방향이 변해서 별이 다른 위치로 떨어집니다."
            )

        with col_hist:
            # many realizations → |h| histogram, compare to Rayleigh
            phases_many = rng.uniform(-np.pi, np.pi, size=(5000, N_paths))
            h_many = np.sum(np.exp(1j * phases_many), axis=1) / np.sqrt(N_paths)
            h_mag = np.abs(h_many)

            r_curve = np.linspace(0, max(h_mag.max(), 3.0) * 1.05, 300)
            rayl_curve = r_curve / (0.5) * np.exp(-r_curve ** 2 / 1.0) * 0.5
            # using sigma=1/sqrt(2) → PDF = (r/σ²) exp(-r²/(2σ²)) = 2r exp(-r²)
            rayl_curve = 2 * r_curve * np.exp(-r_curve ** 2)

            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=h_mag, nbinsx=60, histnorm="probability density",
                marker_color=PALETTE["primary"], opacity=0.7,
                name=f"실측 (N = {N_paths})",
            ))
            fig.add_trace(go.Scatter(
                x=r_curve, y=rayl_curve, mode="lines",
                line=dict(color=PALETTE["accent"], width=2.5),
                name="이론 Rayleigh",
            ))
            fig.update_layout(
                height=320, margin=dict(l=10, r=10, t=10, b=10),
                xaxis=dict(title="|h|", gridcolor="rgba(128,128,128,0.15)"),
                yaxis=dict(title="density", gridcolor="rgba(128,128,128,0.15)"),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(yanchor="top", y=0.98, xanchor="right", x=0.98,
                            bgcolor="rgba(255,255,255,0.6)"),
            )
            st.plotly_chart(fig, width="stretch")
            st.caption(
                "5000 개의 N-경로 합산에 대한 |h| 분포. "
                "**N = 1** 에서는 |h| ≡ 1 (점 분포), **N = 2~3** 까지는 들쭉날쭉, "
                "**N ≥ 10** 부터 이론 Rayleigh PDF (주황선) 와 거의 일치합니다."
            )

    # ----- Section A: math
    with st.container(border=True):
        st.subheader("① 수식 — 곱셈 (페이딩) + 더하기 (잡음)")
        st.latex(r"y = h \cdot x + n, \qquad h \sim \mathcal{CN}(0,\ 1),\ \ n \sim \mathcal{CN}(0,\ N_0)")
        st.markdown(
            "- **h** 도 원형 복소 가우시안. |h| 는 Rayleigh 분포, ∠h 는 [−π, π] 균등분포.\n"
            "- 채널이 매 심볼마다 **다른 h** 로 곱하고 나서 잡음을 더함.\n"
            "- 등화 (ZF) — h 를 알 때 `y/h` 로 x 를 복원. 단 |h| 가 작으면 잡음도 같이 증폭됨."
        )

    # ----- Section B: pre-equalization cloud
    with st.container(border=True):
        st.subheader("② 등화 *전* 의 수신점  (구름이 원호로 번져요)")
        st.caption(
            f"같은 x 를 {num_samples:,} 번 보낸 결과. "
            "매 심볼마다 h 가 다른 진폭·위상으로 곱해지니까 원점 주위로 둥근 영역에 흩어집니다."
        )

        fig = go.Figure()
        _backdrop_traces(fig)
        fig.add_scatter(
            x=y.real, y=y.imag, mode="markers",
            marker=dict(size=2.5, color=PALETTE["primary"], opacity=0.35),
            name="수신점 (등화 전)", hoverinfo="skip", showlegend=False,
        )
        fig.add_scatter(
            x=[REF_POINT.real], y=[REF_POINT.imag],
            mode="markers",
            marker=dict(size=16, color=PALETTE["accent"], symbol="circle",
                         line=dict(width=2, color="white")),
            name="송신 x", hoverinfo="skip",
        )
        # avg signal power circle = |x|=1
        theta = np.linspace(0, 2 * np.pi, 100)
        fig.add_scatter(
            x=np.cos(theta), y=np.sin(theta),
            mode="lines", line=dict(color=PALETTE["warn"], dash="dot", width=1.5),
            name="E[|hx|] = 1", hoverinfo="skip",
        )
        lim = 3.5
        fig.update_layout(
            height=400,
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(title="I", scaleanchor="y", range=[-lim, lim],
                       zeroline=True, zerolinecolor="rgba(128,128,128,0.3)",
                       gridcolor="rgba(128,128,128,0.15)"),
            yaxis=dict(title="Q", range=[-lim, lim],
                       zeroline=True, zerolinecolor="rgba(128,128,128,0.3)",
                       gridcolor="rgba(128,128,128,0.15)"),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(yanchor="top", y=0.98, xanchor="left", x=0.02,
                        bgcolor="rgba(255,255,255,0.6)"),
        )
        st.plotly_chart(fig, width="stretch")

    # ----- Section C: h distributions
    with st.container(border=True):
        st.subheader("③ 채널 h 자체의 분포  (|h| 는 Rayleigh, ∠h 는 균등)")

        h_mag = np.abs(h)
        h_phase = np.angle(h)

        def _rayleigh_pdf(r, sigma=1 / np.sqrt(2)):
            return r / sigma ** 2 * np.exp(-r ** 2 / (2 * sigma ** 2))

        r_curve = np.linspace(0, max(3.5, h_mag.max() * 1.05), 200)
        rayl_pdf = _rayleigh_pdf(r_curve)
        phi_curve = np.linspace(-np.pi, np.pi, 200)
        uniform_pdf = np.full_like(phi_curve, 1 / (2 * np.pi))

        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=("|h| — Rayleigh PDF", "∠h — uniform PDF"),
            horizontal_spacing=0.08,
        )
        fig.add_trace(go.Histogram(
            x=h_mag, nbinsx=50, histnorm="probability density",
            marker_color=PALETTE["primary"], opacity=0.7, showlegend=False,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=r_curve, y=rayl_pdf, mode="lines",
            line=dict(color=PALETTE["accent"], width=2.5),
            name="이론 Rayleigh(σ=1/√2)", showlegend=True,
        ), row=1, col=1)

        fig.add_trace(go.Histogram(
            x=h_phase, nbinsx=50, histnorm="probability density",
            marker_color=PALETTE["primary"], opacity=0.7, showlegend=False,
        ), row=1, col=2)
        fig.add_trace(go.Scatter(
            x=phi_curve, y=uniform_pdf, mode="lines",
            line=dict(color=PALETTE["accent"], width=2.5),
            name="이론 Uniform(−π, π)", showlegend=True,
        ), row=1, col=2)

        fig.update_xaxes(title_text="|h|", row=1, col=1,
                         gridcolor="rgba(128,128,128,0.15)")
        fig.update_xaxes(title_text="∠h (rad)", row=1, col=2,
                         gridcolor="rgba(128,128,128,0.15)")
        fig.update_yaxes(title_text="density", row=1, col=1,
                         gridcolor="rgba(128,128,128,0.15)")
        fig.update_layout(
            height=320, margin=dict(l=10, r=10, t=40, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(yanchor="top", y=0.98, xanchor="right", x=0.98,
                        bgcolor="rgba(255,255,255,0.6)"),
        )
        st.plotly_chart(fig, width="stretch")

        m1, m2, m3 = st.columns(3)
        m1.metric("실측 E[|h|]", f"{h_mag.mean():.4f}")
        m2.metric("이론 √(π/4)", f"{np.sqrt(np.pi / 4):.4f}")
        m3.metric("최소 |h| (deep fade)", f"{h_mag.min():.4f}",
                  help="이 순간 등화 후 잡음 분산이 1/|h|² 배 증폭")

    # ----- Section D: equalization
    with st.container(border=True):
        st.subheader("④ ZF 등화 — y / h 로 x 를 복원, 단 |h| 가 작으면 잡음이 폭발")
        st.caption(
            "수신 측이 h 를 알면 (DMRS 파일럿 등으로 추정) `y/h = x + n/h` 가 됩니다. "
            "x 는 돌아오지만 잡음 분산은 N₀/|h|² 로 변동."
        )

        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=("등화 *전* y", "등화 *후* y/h"),
            horizontal_spacing=0.08,
        )

        for c, arr in [(1, y), (2, y_eq)]:
            _backdrop_traces(fig, row=1, col=c)
            fig.add_trace(go.Scatter(
                x=arr.real, y=arr.imag, mode="markers",
                marker=dict(size=2.5,
                             color=PALETTE["primary"] if c == 1 else PALETTE["good"],
                             opacity=0.35),
                hoverinfo="skip", showlegend=False,
            ), row=1, col=c)
            fig.add_trace(go.Scatter(
                x=[REF_POINT.real], y=[REF_POINT.imag],
                mode="markers",
                marker=dict(size=14, color=PALETTE["accent"], symbol="circle",
                             line=dict(width=2, color="white")),
                hoverinfo="skip", showlegend=False,
            ), row=1, col=c)

        lim_pre = 3.5
        lim_post = 4.0  # post-eq can be very spread due to deep fades
        for c, lim in [(1, lim_pre), (2, lim_post)]:
            fig.update_xaxes(
                title_text="I", scaleanchor=f"y{c if c > 1 else ''}",
                range=[-lim, lim], row=1, col=c,
                zeroline=True, zerolinecolor="rgba(128,128,128,0.3)",
                gridcolor="rgba(128,128,128,0.15)",
            )
            fig.update_yaxes(
                title_text="Q" if c == 1 else None, range=[-lim, lim], row=1, col=c,
                zeroline=True, zerolinecolor="rgba(128,128,128,0.3)",
                gridcolor="rgba(128,128,128,0.15)",
            )
        fig.update_layout(
            height=380, margin=dict(l=10, r=10, t=40, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "왼쪽 — 등화 전 (원호 모양 번짐). "
            "오른쪽 — 등화 후 (송신점 주위로 모임, 단 멀리 튄 점들은 |h|가 작았던 순간)."
        )

    # ----- Section E: deep-fade timeline
    with st.container(border=True):
        st.subheader("⑤ Deep fade — |h| 가 작아지는 순간들")
        st.caption(
            "심볼 순서대로 |h| 를 막대로 표시. 임계 (예: 0.3) 아래로 떨어진 위치가 'deep fade'. "
            "이 순간의 수신 심볼은 등화로도 살리기 어렵습니다."
        )

        DEEP_FADE_THRESH = 0.3
        h_mag = np.abs(h)
        deep = h_mag < DEEP_FADE_THRESH

        # use first 200 for readability
        view = min(200, len(h_mag))
        x_idx = np.arange(view)
        fig = go.Figure()
        fig.add_bar(
            x=x_idx, y=h_mag[:view],
            marker_color=np.where(deep[:view], PALETTE["accent"], PALETTE["primary"]).tolist(),
            hoverinfo="x+y",
        )
        fig.add_hline(
            y=DEEP_FADE_THRESH, line=dict(color="rgba(213,94,0,0.75)", dash="dash"),
            annotation_text=f"deep-fade 임계 = {DEEP_FADE_THRESH}",
            annotation_position="top right",
        )
        fig.update_layout(
            height=260, margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(title=f"심볼 인덱스 (처음 {view} 개)",
                       gridcolor="rgba(128,128,128,0.15)"),
            yaxis=dict(title="|h|", gridcolor="rgba(128,128,128,0.15)"),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
        )
        st.plotly_chart(fig, width="stretch")

        n_deep = int(deep.sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("Deep-fade 비율",
                  f"{n_deep / len(h_mag) * 100:.1f}%",
                  help=f"전체 {len(h_mag):,} 심볼 중 |h| < {DEEP_FADE_THRESH} 인 비율")
        m2.metric("이론 P(|h| < 0.3)",
                  f"{1 - np.exp(-DEEP_FADE_THRESH ** 2):.4f}",
                  help="Rayleigh 의 누적확률: P(|h| < r) = 1 − exp(−r²)")
        m3.metric("등화 후 잡음 증폭 (최악)",
                  f"× {1 / h_mag.min():.1f}",
                  help="가장 깊은 fade 에서 σ_eq = σ / |h_min|")


# ============================================================== Rician-flat
with tab_rici:
    # ----- Section ⓪: when does Rician apply?
    with st.container(border=True):
        st.subheader("💡 언제 일어나나")
        st.markdown(
            "Rician-flat 은 **강한 LOS 경로 + 약한 산란 경로들**의 환경을 모델링합니다. "
            "Rayleigh 와 AWGN 사이를 잇는 가장 자연스러운 다리예요."
        )
        st.markdown(
            "- **위성통신** — 강한 직선 시선 + 대기/지표면 산란\n"
            "- **마이크로파 백홀** — 빌딩 옥상의 안테나 페어가 서로 보임 + 약간의 반사\n"
            "- **저층 실내 셀** — Tx/Rx 가 서로 보이는 같은 방 + 가구 반사\n"
            "- **드론/항공기 통신** — 공중에서 LOS 가 거의 확실"
        )
        st.markdown(
            "**K-factor (dB)** = LOS 전력 / 산란 전력. 두 극한:"
        )
        st.latex(r"K \to -\infty \;\Rightarrow\; \text{순수 Rayleigh}, \qquad K \to +\infty \;\Rightarrow\; \text{순수 AWGN}")

    # ----- K-factor slider (only on this tab)
    K_db = st.slider(
        "K-factor (dB)", min_value=-10.0, max_value=20.0, value=6.0, step=1.0,
        key="rici_k",
        help="LOS / 산란 전력비. 0 dB = 둘이 같음, +10 dB = LOS가 산란보다 10배 셈.",
    )

    data_ri = _run_rician(ebno_db, num_samples, K_db)
    h = data_ri["h"]
    y = data_ri["y"]
    y_eq = data_ri["y_eq"]
    K_lin = data_ri["K_lin"]
    los_mag = data_ri["los_mag"]

    # ----- Section A: math
    with st.container(border=True):
        st.subheader("① 수식 — Rayleigh 위에 LOS 한 줄 더하기")
        st.latex(
            r"h \;=\; \underbrace{\sqrt{\tfrac{K}{K+1}}}_{\text{LOS}} "
            r"+ \underbrace{\sqrt{\tfrac{1}{K+1}} \cdot h_{\text{rayl}}}_{\text{산란}},"
            r"\qquad h_{\text{rayl}} \sim \mathcal{CN}(0,\ 1)"
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("현재 K (dB)", f"{K_db:+g}")
        c2.metric("K (선형)", f"{K_lin:.3g}")
        c3.metric(
            "LOS 진폭",
            f"{los_mag:.3f}",
            help="|h_LOS| = √(K/(K+1)) — 결정적 (랜덤 없음)",
        )
        st.caption(
            "K 가 커질수록 h 의 평균이 LOS 점 근처로 모이고, "
            "구름이 작은 가우시안으로 줄어듭니다."
        )

    # ----- Section B: pre-equalization cloud
    with st.container(border=True):
        st.subheader("② 등화 *전* 의 수신점 — K 가 클수록 한 점에 모임")
        st.caption(
            "Rayleigh 와 같은 배율로 그렸습니다. K = −∞ 이면 원호로 번지고 (Rayleigh), "
            "K → ∞ 면 송신점 근처로 좁아짐 (AWGN)."
        )
        fig = go.Figure()
        _backdrop_traces(fig)
        fig.add_scatter(
            x=y.real, y=y.imag, mode="markers",
            marker=dict(size=2.5, color=PALETTE["primary"], opacity=0.35),
            hoverinfo="skip", showlegend=False,
        )
        fig.add_scatter(
            x=[REF_POINT.real], y=[REF_POINT.imag],
            mode="markers",
            marker=dict(size=16, color=PALETTE["accent"], symbol="circle",
                         line=dict(width=2, color="white")),
            name="송신 x", hoverinfo="skip",
        )
        # LOS-only landing point: h_LOS * x = los_mag * x
        los_y = los_mag * REF_POINT
        fig.add_scatter(
            x=[los_y.real], y=[los_y.imag],
            mode="markers",
            marker=dict(size=14, color=PALETTE["warn"], symbol="diamond",
                         line=dict(width=2, color="white")),
            name="LOS 만일 때 y", hoverinfo="skip",
        )
        lim = 3.5
        fig.update_layout(
            height=400,
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(title="I", scaleanchor="y", range=[-lim, lim],
                       zeroline=True, zerolinecolor="rgba(128,128,128,0.3)",
                       gridcolor="rgba(128,128,128,0.15)"),
            yaxis=dict(title="Q", range=[-lim, lim],
                       zeroline=True, zerolinecolor="rgba(128,128,128,0.3)",
                       gridcolor="rgba(128,128,128,0.15)"),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(yanchor="top", y=0.98, xanchor="left", x=0.02,
                        bgcolor="rgba(255,255,255,0.6)"),
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "주황 동그라미 = 송신점. 노랑 다이아몬드 = LOS 만 있을 때 y 가 떨어지는 곳 "
            "(K → ∞ 극한). 구름이 노랑 점을 중심으로 모이는 게 보임."
        )

    # ----- Section C: |h| distribution with Rician PDF overlay
    with st.container(border=True):
        st.subheader("③ |h| 의 Rician 분포")
        h_mag = np.abs(h)

        # Rician parameters: ν = LOS magnitude, σ = scatter scale (per dim)
        nu = los_mag
        sigma = np.sqrt(1.0 / (2 * (K_lin + 1)))
        r_max = float(max(h_mag.max(), nu + 4 * sigma)) * 1.05
        r_curve = np.linspace(0, r_max, 300)
        # scipy.stats.rice: pdf(r, b, scale=σ) with b = ν/σ
        if sigma > 0:
            rici_pdf = _stats.rice.pdf(r_curve, nu / sigma, scale=sigma)
        else:
            rici_pdf = np.zeros_like(r_curve)

        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=h_mag, nbinsx=60, histnorm="probability density",
            marker_color=PALETTE["primary"], opacity=0.7, showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=r_curve, y=rici_pdf, mode="lines",
            line=dict(color=PALETTE["accent"], width=2.5),
            name=f"이론 Rician (K = {K_db:+g} dB)",
        ))
        # also overlay the LOS magnitude as a vertical marker
        fig.add_vline(
            x=nu, line=dict(color=PALETTE["warn"], dash="dash"),
            annotation_text=f"LOS |ν| = {nu:.3f}", annotation_position="top right",
        )
        fig.update_layout(
            height=320, margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(title="|h|", gridcolor="rgba(128,128,128,0.15)"),
            yaxis=dict(title="density", gridcolor="rgba(128,128,128,0.15)"),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(yanchor="top", y=0.98, xanchor="right", x=0.98,
                        bgcolor="rgba(255,255,255,0.6)"),
        )
        st.plotly_chart(fig, width="stretch")

        m1, m2, m3 = st.columns(3)
        m1.metric("실측 E[|h|]", f"{h_mag.mean():.4f}")
        m2.metric("실측 E[|h|²]", f"{(h_mag**2).mean():.4f}",
                  help="정규화 덕분에 K 값과 무관하게 1 에 수렴해야 함")
        m3.metric("최소 |h| (deep fade)", f"{h_mag.min():.4f}",
                  help="K 가 클수록 deep fade 가 드물어집니다")

    # ----- Section D: equalization (Rician)
    with st.container(border=True):
        st.subheader("④ ZF 등화 — K 가 클수록 노이즈 증폭이 작음")
        st.caption(
            "Rayleigh 와 같은 구조이지만, |h| 의 평균이 LOS 만큼 떨어져 있어서 "
            "잡음 증폭 1/|h|² 이 평균적으로 더 작습니다."
        )
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=("등화 *전* y", "등화 *후* y/h"),
            horizontal_spacing=0.08,
        )
        for c, arr in [(1, y), (2, y_eq)]:
            _backdrop_traces(fig, row=1, col=c)
            fig.add_trace(go.Scatter(
                x=arr.real, y=arr.imag, mode="markers",
                marker=dict(size=2.5,
                             color=PALETTE["primary"] if c == 1 else PALETTE["good"],
                             opacity=0.35),
                hoverinfo="skip", showlegend=False,
            ), row=1, col=c)
            fig.add_trace(go.Scatter(
                x=[REF_POINT.real], y=[REF_POINT.imag],
                mode="markers",
                marker=dict(size=14, color=PALETTE["accent"], symbol="circle",
                             line=dict(width=2, color="white")),
                hoverinfo="skip", showlegend=False,
            ), row=1, col=c)

        for c, lim in [(1, 3.5), (2, 3.5)]:
            fig.update_xaxes(
                title_text="I", scaleanchor=f"y{c if c > 1 else ''}",
                range=[-lim, lim], row=1, col=c,
                zeroline=True, zerolinecolor="rgba(128,128,128,0.3)",
                gridcolor="rgba(128,128,128,0.15)",
            )
            fig.update_yaxes(
                title_text="Q" if c == 1 else None, range=[-lim, lim], row=1, col=c,
                zeroline=True, zerolinecolor="rgba(128,128,128,0.3)",
                gridcolor="rgba(128,128,128,0.15)",
            )
        fig.update_layout(
            height=380, margin=dict(l=10, r=10, t=40, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            f"K = {K_db:+g} dB 에서 등화 후 구름이 송신점 주위로 모이는 정도를 보세요. "
            "K 를 −10 dB 로 내리면 Rayleigh 와 비슷해지고, +20 dB 로 올리면 AWGN 처럼 좁아짐."
        )


# ===================================================== 기타 Sionna 채널 목록
st.write("")
with st.expander("📚 Sionna 가 더 제공하는 채널/노이즈 모델", expanded=False):
    st.markdown(
        "이 페이지는 **flat 1-탭** 채널 (AWGN · Rayleigh · Rician) 만 다룹니다. "
        "실제 통신 시뮬레이션에 자주 쓰이는 다른 Sionna 채널들:"
    )
    st.markdown(
        "| 카테고리 | 클래스 | 무엇 | 이 강의의 어디서 |\n"
        "|:---|:---|:---|:---|\n"
        "| **Flat (1-탭)** | `AWGN` | 가산 가우시안 잡음만 | 본 페이지 ① |\n"
        "| | `FlatFadingChannel` | Rayleigh + 옵션 공간 상관 (`KroneckerModel`) | 본 페이지 ②, src/phy/channels.py |\n"
        "| | `RayleighBlockFading` | Block 단위로 h 가 고정되는 fading (path-gain 생성기) | (미사용) |\n"
        "| **Multipath (다중 탭)** | `TDL` | 3GPP TS 38.901 Tapped Delay Line — 5개 프로필 (A-E) | (PUSCH 와 결합 가능, 미시연) |\n"
        "| | `CDL` | 3GPP TS 38.901 Clustered Delay Line — 안테나 배열 + 방향성까지 | **PUSCH 페이지** (CDL-A, CDL-C) |\n"
        "| **OFDM/Time 래퍼** | `OFDMChannel` / `ApplyOFDMChannel` | TDL/CDL 결과를 OFDM resource grid 에 입힘 | **PUSCH 페이지** 내부 |\n"
        "| | `TimeChannel` / `ApplyTimeChannel` | 시간 도메인 컨볼루션으로 입힘 | (미사용) |\n"
        "| **시스템 레벨** | `UMa`, `UMi`, `RMa` | 3GPP TR 38.901 — 도시 매크로/마이크로/지방 매크로. 단말 배치/blockage 까지 | (미사용 — 보통 dataset 생성용) |\n"
        "| **이산 채널** | `BinarySymmetricChannel` | BSC — 비트가 p 확률로 뒤집힘 | (미사용 — FEC 이론 데모용) |\n"
        "| | `BinaryErasureChannel` | BEC — 비트가 확률 p 로 '지워짐' | (미사용) |\n"
        "| **광통신** | `EDFA`, `SSFM` | Erbium-doped 광증폭기, Split-Step Fourier (광섬유 비선형) | (미사용 — Sionna optical 영역) |"
    )
    st.markdown(
        "**언제 어떤 걸 쓰나** — flat fading 으로 충분하지 않을 때 (지연 차이가 심볼 주기를 넘는 경우) "
        "OFDM + TDL/CDL 조합으로 가야 합니다. 그래서 PUSCH 페이지에서 우리가 CDL 을 쓴 것."
    )
