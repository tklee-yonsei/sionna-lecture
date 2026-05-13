"""Reframing — 통신 문제를 ML problem setup 으로 다시 표현하기.

Coverage map = 이미지, building footprint = 이미지 → image-to-image translation.
RadioUNet 류 연구의 골격을 짚고, "어떤 통신 문제든 본인 도구로 가져갈 수 있다"
는 메시지를 전합니다. 무거운 compute 없이 컨텐츠 위주의 페이지.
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

st.set_page_config(
    page_title="Reframing | Sionna Lecture", page_icon="🔄", layout="wide"
)
apply_style()

hero(
    crumb="세션 3 · DAY 1 · Part E",
    title="🔄 Reframing — 통신 문제를 ML 문제로",
    subtitle="같은 입력, 같은 출력 — 메커니즘만 다른. Ray tracing 의 결과를 학습 모델이 ms 안에 흉내냅니다",
)

st.markdown(
    f"{pill('Coverage Map → 이미지', 'info')} "
    f"{pill('Building Map → 이미지', 'info')} "
    f"{pill('image-to-image translation', 'accent')} "
    f"{pill('RadioUNet', 'good')}",
    unsafe_allow_html=True,
)
st.write("")


# === ① 잠깐 — Coverage Map 다시 보기 ========================================

with st.container(border=True):
    st.subheader("① 잠깐 — Coverage Map 은 이미지다")
    st.markdown(
        "Ray Tracing 페이지에서 만든 coverage map 을 다시 보면 — 가로축·세로축이 공간 좌표, "
        "각 픽셀 값이 RSS (dB). 본질적으로 **2D 이미지** 입니다."
    )

    # Synthesize a representative coverage map from a few Tx + simple LOS heuristic
    H, W = 80, 120
    extent = (-60, 60, -40, 40)  # x_min, x_max, y_min, y_max
    xs = np.linspace(extent[0], extent[1], W)
    ys = np.linspace(extent[2], extent[3], H)
    X, Y = np.meshgrid(xs, ys)

    # one Tx at (-20, 5)
    tx_xy = np.array([-20.0, 5.0])
    d = np.sqrt((X - tx_xy[0]) ** 2 + (Y - tx_xy[1]) ** 2)
    coverage_clean = -20 * np.log10(np.maximum(d, 0.5))

    # add a couple of "buildings" that block (rectangles)
    buildings = [(-5, 5, -10, 10), (15, 25, -20, -5), (-40, -30, 20, 35)]
    for bx1, bx2, by1, by2 in buildings:
        mask = (X >= bx1) & (X <= bx2) & (Y >= by1) & (Y <= by2)
        # very rough: subtract 15 dB downstream of each rectangle along the +x direction
        # from Tx (simple but illustrative)
        coverage_clean[mask] -= 30

    fig = go.Figure()
    fig.add_trace(go.Heatmap(
        z=coverage_clean, x=xs, y=ys,
        colorscale="Viridis", colorbar=dict(title="RSS (dB)"),
        hovertemplate="x=%{x:.1f}, y=%{y:.1f}<br>RSS=%{z:.1f} dB<extra></extra>",
    ))
    # draw buildings as rectangles
    for bx1, bx2, by1, by2 in buildings:
        fig.add_shape(
            type="rect", x0=bx1, x1=bx2, y0=by1, y1=by2,
            line=dict(color="rgba(255,255,255,0.7)", width=2),
            fillcolor="rgba(255,255,255,0.15)",
        )
    fig.add_scatter(
        x=[tx_xy[0]], y=[tx_xy[1]], mode="markers+text",
        marker=dict(size=14, color=PALETTE["accent"], symbol="diamond",
                     line=dict(width=2, color="white")),
        text=["Tx"], textposition="top right", textfont=dict(color="white", size=12),
        showlegend=False, hoverinfo="skip",
    )
    fig.update_layout(
        height=360, margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(title="x (m)", scaleanchor="y"),
        yaxis=dict(title="y (m)"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        f"위 그림은 도시 시나리오의 한 Tx 의 coverage map. **이미지 shape = ({H}, {W})**. "
        "각 셀의 값이 그 위치의 수신 신호 세기 (dB). 빌딩 footprint 가 그림자처럼 약화 영역을 만듦."
    )


# === ② Building Map 도 이미지 ===============================================

with st.container(border=True):
    st.subheader("② 도시 환경도 — 위에서 본 이미지")
    st.markdown(
        "3D 도시 scene 을 **top-down 으로 투영** 하면 빌딩 footprint 가 2D 이진 이미지가 됩니다. "
        "Tx 위치는 그 이미지 위의 점 하나."
    )

    building_mask = np.zeros((H, W), dtype=np.float32)
    for bx1, bx2, by1, by2 in buildings:
        mask = (X >= bx1) & (X <= bx2) & (Y >= by1) & (Y <= by2)
        building_mask[mask] = 1.0

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("입력 — Building Map + Tx 위치", "출력 — Coverage Map"),
        horizontal_spacing=0.08,
    )
    fig.add_trace(go.Heatmap(
        z=building_mask, x=xs, y=ys,
        colorscale=[[0, "rgba(0,0,0,0.05)"], [1, PALETTE["primary"]]],
        showscale=False,
        hovertemplate="x=%{x:.1f}, y=%{y:.1f}<br>building=%{z:.0f}<extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=[tx_xy[0]], y=[tx_xy[1]], mode="markers",
        marker=dict(size=12, color=PALETTE["accent"], symbol="diamond",
                     line=dict(width=2, color="white")),
        showlegend=False, hoverinfo="skip",
    ), row=1, col=1)
    fig.add_trace(go.Heatmap(
        z=coverage_clean, x=xs, y=ys,
        colorscale="Viridis", showscale=False,
        hovertemplate="x=%{x:.1f}, y=%{y:.1f}<br>RSS=%{z:.1f} dB<extra></extra>",
    ), row=1, col=2)
    fig.update_xaxes(title_text="x (m)", scaleanchor="y", row=1, col=1)
    fig.update_xaxes(title_text="x (m)", scaleanchor="y2", row=1, col=2)
    fig.update_yaxes(title_text="y (m)", row=1, col=1)
    fig.update_yaxes(title_text="y (m)", row=1, col=2)
    fig.update_layout(
        height=360, margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        "두 이미지는 **같은 해상도, 같은 좌표계**. 픽셀 하나하나가 정렬돼 있어서, "
        "한 쪽에서 다른 쪽으로 가는 함수를 학습하는 게 자연스럽습니다."
    )


# === ③ image-to-image translation ===========================================

with st.container(border=True):
    st.subheader("③ 그러면 — image-to-image translation 문제")
    st.markdown(
        "입력도 이미지, 출력도 이미지. 컴퓨터 비전 사람들이 **가장 잘 푸는** 문제 setup."
    )
    st.markdown(
        "- 비슷한 예: 의료 영상 (CT → 분할 마스크), 위성 영상 (RGB → 도로 마스크), "
        "사진 (낮 → 밤), 게임 (low-res → high-res)\n"
        "- 표준 아키텍처: **U-Net** (encoder-decoder + skip connections), Pix2Pix (cGAN), "
        "최근엔 ViT / Diffusion 기반\n"
        "- 통신에서 이걸 그대로 가져온 게 → **RadioUNet** (Levie et al., 2020)"
    )


# === ④ Ray Tracing vs RadioUNet =============================================

with st.container(border=True):
    st.subheader("④ Ray Tracing vs RadioUNet — 같은 입출력, 다른 메커니즘")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            "**전통적 — Sionna RT**\n"
            "- 3D scene 의 모든 면을 ray 가 부딪힘\n"
            "- 각 path 의 반사·회절·산란 계산\n"
            "- 정확한 물리 기반\n"
            "- 도시 한 장면 = **수초~수십초**"
        )
    with c2:
        st.markdown(
            "**딥러닝 — RadioUNet**\n"
            "- 2D 입력 이미지 + Tx 위치 → CNN forward\n"
            "- 학습으로 ray-trace 결과를 *근사*\n"
            "- 학습 데이터 = Sionna RT 결과\n"
            "- 추론 = **수 ms**"
        )

    # speed comparison bar
    fig = go.Figure()
    fig.add_bar(
        x=["Sionna RT (정확)", "RadioUNet (학습)"],
        y=[15000, 5],  # ms
        marker_color=[PALETTE["accent"], PALETTE["good"]],
        text=["~15 sec", "~5 ms"],
        textposition="auto",
        hoverinfo="x+y",
    )
    fig.update_layout(
        height=260, margin=dict(l=10, r=10, t=10, b=10),
        yaxis=dict(
            title="대표 1회 추론 시간 (ms, 로그)",
            type="log",
            gridcolor="rgba(128,128,128,0.15)",
        ),
        xaxis=dict(gridcolor="rgba(128,128,128,0.15)"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "RadioUNet 논문 보고치 기준 약 **1000× ~ 3000×** 빠름. "
        "실시간 응용 (네트워크 계획, digital twin, 자동 cell 배치) 에 결정적."
    )


# === ⑤ RadioMapSeer 데이터셋 ================================================

with st.container(border=True):
    st.subheader("⑤ RadioMapSeer — 시뮬레이터가 만든 학습 데이터")
    st.markdown(
        "RadioUNet 의 supervised 학습 데이터셋:\n"
        "- 700+ 개 실제 도시 지도 영역\n"
        "- 각 지도마다 다양한 Tx 위치 → **56,000 장의 (input, output) pair**\n"
        "- **Label 을 만든 게 ray-tracing 시뮬레이터**"
    )
    st.markdown(
        "**핵심 패턴 — physics-based ML**:"
    )

    fig = go.Figure()
    nodes = [
        ("3D 도시", -3, 1, PALETTE["muted"]),
        ("Sionna RT", -1, 1, PALETTE["accent"]),
        ("Coverage Maps\n(56k pairs)", 1, 1, PALETTE["primary"]),
        ("U-Net 학습", 3, 1, PALETTE["good"]),
    ]
    for label, x, y, color in nodes:
        fig.add_scatter(
            x=[x], y=[y], mode="markers+text",
            marker=dict(size=60, color=color, symbol="square",
                         line=dict(width=2, color="white")),
            text=[f"<b>{label}</b>"], textposition="middle center",
            textfont=dict(color="white", size=11),
            hoverinfo="skip", showlegend=False,
        )
    for i in range(len(nodes) - 1):
        x1, x2 = nodes[i][1] + 0.4, nodes[i + 1][1] - 0.4
        fig.add_annotation(
            x=x2, y=1, ax=x1, ay=1, axref="x", ayref="y",
            xref="x", yref="y",
            showarrow=True, arrowhead=2, arrowsize=1.5, arrowcolor="rgba(128,128,128,0.7)",
        )
    fig.update_layout(
        height=200, margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(visible=False, range=[-4, 4]),
        yaxis=dict(visible=False, range=[0, 2]),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        "→ **시뮬레이터가 학습 데이터를 생성하고, 학습된 모델이 시뮬레이터를 대체.** "
        "Sionna 같은 도구가 단순한 'GPU 통신 라이브러리' 가 아니라 "
        "**ML 파이프라인의 데이터 생성 인프라** 로 쓰이는 이유."
    )


# === 🧠 학습된 RadioUNet 추론 시연 ==========================================

WEIGHTS_PATH = Path(__file__).resolve().parent.parent.parent / "assets" / "radiounet.pt"
DATASET_ROOT = Path(__file__).resolve().parent.parent.parent / "assets" / "radiomapseer"


@st.cache_resource(show_spinner=False)
def _load_model(weights_path: str):
    """Load weights once per session."""
    import torch
    from src.ml.radiounet import RadioUNet, load_weights
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = RadioUNet(base=32).to(device)
    load_weights(model, weights_path, device=device)
    return model, device


@st.cache_data(show_spinner=False)
def _list_val_samples(_paths_str: str, val_ratio: float = 0.1, seed: int = 42):
    """Same val split the training script uses, but cached for snappy UI."""
    from src.ml.radiomapseer import enumerate_samples, find_dataset, train_val_split
    paths = find_dataset(Path(_paths_str))
    all_samples = enumerate_samples(paths)
    _, val_samples = train_val_split(all_samples, val_ratio=val_ratio, seed=seed)
    return paths, val_samples


with st.container(border=True):
    st.subheader("🧠 학습된 RadioUNet 으로 라이브 추론")

    weights_exist = WEIGHTS_PATH.exists()
    dataset_exists = DATASET_ROOT.exists()

    if not weights_exist or not dataset_exists:
        st.warning(
            "이 시연을 돌리려면 **(1)** RadioMapSeer 다운로드 + "
            "**(2)** RadioUNet 학습 이 미리 완료되어 있어야 합니다."
        )
        st.markdown(
            "GPU 머신에서 한 번만 실행하시면 weight 가 `assets/radiounet.pt` 로 저장됩니다:"
        )
        st.code(
            "# 1) 데이터셋 다운로드 (~3 GB, 첫 1회만)\n"
            "python scripts/download_radiomapseer.py\n\n"
            "# 2) 학습 — RTX 3090 기준 ~30 분\n"
            "python scripts/train_radiounet.py --epochs 30 --batch 16\n",
            language="bash",
        )
        st.markdown(
            "현재 상태:\n"
            f"- 데이터셋 `assets/radiomapseer/` : "
            f"{'✅ 준비됨' if dataset_exists else '❌ 없음'}\n"
            f"- 가중치 `assets/radiounet.pt` : "
            f"{'✅ 준비됨' if weights_exist else '❌ 없음'}"
        )
    else:
        try:
            paths, val_samples = _list_val_samples(str(DATASET_ROOT))
        except Exception as exc:
            st.error(f"데이터셋 로드 실패: {exc}")
            val_samples = []
            paths = None

        if not val_samples:
            st.info("검증 셋이 비어 있습니다. 학습 시 `--max-samples` 가 너무 작았을 수 있어요.")
        else:
            sample_idx = st.slider(
                "검증 샘플 인덱스", 0, len(val_samples) - 1, 0,
                key="rui_sample_idx",
                help=(
                    f"학습 시 본 적 없는 {len(val_samples):,} 개의 validation 샘플 중 하나를 골라 "
                    "U-Net 으로 추론합니다."
                ),
            )
            sample = val_samples[sample_idx]

            from src.ml.radiomapseer import (
                load_antenna_position, load_building_map, load_coverage_map,
            )
            from src.ml.radiounet import infer

            try:
                building = load_building_map(paths, sample.map_id)
                tx_yx = load_antenna_position(paths, sample)
                ground_truth = load_coverage_map(paths, sample)
            except Exception as exc:
                st.error(f"샘플 로드 실패: {exc}")
                building = ground_truth = None
                tx_yx = (0, 0)

            if building is not None:
                try:
                    model, device = _load_model(str(WEIGHTS_PATH))
                except Exception as exc:
                    st.error(f"가중치 로드 실패: {exc}")
                    model = None
                    device = "cpu"

                if model is not None:
                    pred, elapsed_ms = infer(model, building, tx_yx, device=device)

                    error = pred - ground_truth
                    mae = float(np.abs(error).mean())
                    nmse_db = 10.0 * np.log10(
                        max(float((error ** 2).mean()) / max(float((ground_truth ** 2).mean()), 1e-12), 1e-12)
                    )

                    # 4-panel comparison
                    fig = make_subplots(
                        rows=1, cols=4,
                        subplot_titles=(
                            "Input: Buildings + Tx", "Ground truth (Sionna RT)",
                            "RadioUNet prediction", "Error (pred − GT)",
                        ),
                        horizontal_spacing=0.04,
                    )
                    # 1) input with Tx overlay
                    fig.add_trace(go.Heatmap(
                        z=building,
                        colorscale=[[0, "rgba(0,0,0,0.04)"], [1, PALETTE["primary"]]],
                        showscale=False,
                        hovertemplate="pixel (%{x}, %{y})<br>building=%{z:.2f}<extra></extra>",
                    ), row=1, col=1)
                    fig.add_trace(go.Scatter(
                        x=[tx_yx[1]], y=[tx_yx[0]],
                        mode="markers",
                        marker=dict(size=10, color=PALETTE["accent"], symbol="diamond",
                                     line=dict(width=1.5, color="white")),
                        showlegend=False, hoverinfo="skip",
                    ), row=1, col=1)
                    # 2-4) coverage panels
                    common_kwargs = dict(
                        colorscale="Viridis", zmin=0.0, zmax=1.0, showscale=False,
                    )
                    fig.add_trace(go.Heatmap(z=ground_truth, **common_kwargs,
                                              hovertemplate="GT=%{z:.3f}<extra></extra>"),
                                   row=1, col=2)
                    fig.add_trace(go.Heatmap(z=pred, **common_kwargs,
                                              hovertemplate="pred=%{z:.3f}<extra></extra>"),
                                   row=1, col=3)
                    err_lim = float(np.abs(error).max()) or 1e-3
                    fig.add_trace(go.Heatmap(
                        z=error, colorscale="RdBu",
                        zmid=0, zmin=-err_lim, zmax=err_lim, showscale=False,
                        hovertemplate="error=%{z:+.3f}<extra></extra>",
                    ), row=1, col=4)

                    for c in (1, 2, 3, 4):
                        fig.update_xaxes(visible=False, row=1, col=c)
                        fig.update_yaxes(visible=False, row=1, col=c,
                                         scaleanchor=f"x{c}", autorange="reversed")
                    fig.update_layout(
                        height=300, margin=dict(l=10, r=10, t=40, b=10),
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    )
                    st.plotly_chart(fig, width="stretch")

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Inference time", f"{elapsed_ms:.1f} ms",
                              help=f"Device: {device}. Sionna RT 로 같은 결과를 내려면 수 초.")
                    m2.metric("MAE (정규화 dB 공간)", f"{mae:.4f}")
                    m3.metric("NMSE", f"{nmse_db:+.2f} dB")
                    m4.metric("Map ID / Tx ID", f"{sample.map_id} / {sample.tx_id}")
                    st.caption(
                        f"학습된 U-Net 이 본 적 없는 validation 샘플에서 추론. "
                        f"Ground truth = 데이터셋 원 coverage map (Sionna 류 RT 시뮬레이터 결과). "
                        f"Error 패널의 흰색 영역 = 잘 맞은 곳, 빨강/파랑 = 과대/과소 추정."
                    )


# === ⑥ 다른 reframing 사례들 ================================================

with st.container(border=True):
    st.subheader("⑥ 통신의 다른 문제들도 ML problem setup 으로")

    st.markdown(
        "RadioUNet 만이 아니라, 통신의 다양한 문제들이 익숙한 ML 형식으로 reframe 되고 있어요."
    )

    examples = [
        {
            "통신 문제": "Coverage map 예측",
            "ML 문제 형식": "image-to-image",
            "대표 모델": "RadioUNet, DeepREM",
            "Sionna 와의 관계": "RT 결과를 label 로",
        },
        {
            "통신 문제": "CSI feedback 압축",
            "ML 문제 형식": "sequence-to-sequence / autoencoder",
            "대표 모델": "CsiNet, Transformer 압축기",
            "Sionna 와의 관계": "OFDMChannel + PUSCH 로 CSI 생성",
        },
        {
            "통신 문제": "Beam selection (mmWave)",
            "ML 문제 형식": "multi-class classification / bandit",
            "대표 모델": "KNN-Beam, position-aided CNN",
            "Sionna 와의 관계": "RT 로 beam 별 RSRP 라벨 생성",
        },
        {
            "통신 문제": "위치 추정 (localization)",
            "ML 문제 형식": "regression on CSI/RSSI 이미지",
            "대표 모델": "Fingerprint CNN, WiFi CSI 학습",
            "Sionna 와의 관계": "RT 로 위치별 CSI 시뮬레이션",
        },
        {
            "통신 문제": "Symbol detection",
            "ML 문제 형식": "supervised regression / unfolding",
            "대표 모델": "DetNet, OAMPNet",
            "Sionna 와의 관계": "Mapper/Channel/Demapper 로 학습용 (y, x) 쌍 생성",
        },
        {
            "통신 문제": "네트워크 트래픽/혼잡 제어",
            "ML 문제 형식": "graph neural network / RL",
            "대표 모델": "GNN-based scheduler",
            "Sionna 와의 관계": "SYS 모듈 로 시뮬레이션 (RL 환경)",
        },
    ]

    header = "| 통신 문제 | ML 문제 형식 | 대표 모델 | Sionna 와의 관계 |"
    sep = "|:---|:---|:---|:---|"
    rows = "\n".join(
        f"| {e['통신 문제']} | {e['ML 문제 형식']} | {e['대표 모델']} | {e['Sionna 와의 관계']} |"
        for e in examples
    )
    st.markdown(f"{header}\n{sep}\n{rows}")

    st.markdown(
        "**공통 패턴** — 통신 도메인의 문제를 ML 사람들이 익숙한 problem setup으로 다시 표현하면, "
        "그쪽 도구들이 통째로 사용 가능. **본인 연구도 이렇게 reframe 할 수 있는지** 한 번 생각해 볼 만 합니다."
    )


# === ⑦ 핵심 메시지 ==========================================================

with st.container(border=True):
    st.subheader("🎯 핵심 메시지")
    st.markdown(
        "통신 연구는 더 이상 **수식과 신호처리만의 영역**이 아닙니다. "
        "본인 문제를 ML 사람들의 언어로 다시 표현할 수 있으면, "
        "**그쪽 도구들이 전부 무기가 됩니다**."
    )
    c1, c2, c3 = st.columns(3)
    c1.markdown(
        f"##### {pill('CV 도구', 'info')}\n\n"
        "- U-Net / Pix2Pix\n"
        "- ViT / Diffusion\n"
        "- → coverage, beam map",
        unsafe_allow_html=True,
    )
    c2.markdown(
        f"##### {pill('NLP / Seq 도구', 'accent')}\n\n"
        "- Transformer\n"
        "- Autoencoder\n"
        "- → CSI 압축, symbol detection",
        unsafe_allow_html=True,
    )
    c3.markdown(
        f"##### {pill('GNN / RL 도구', 'good')}\n\n"
        "- Graph nets, GCN\n"
        "- DQN / PPO\n"
        "- → 스케줄링, 라우팅, beam 선택",
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown(
        "**참고 문헌:**\n"
        "- Levie et al., *RadioUNet: Fast Radio Map Estimation with Convolutional Neural Networks*, 2020\n"
        "- Wen et al., *Deep Learning for Massive MIMO CSI Feedback (CsiNet)*, 2018\n"
        "- Khan et al., *Beam Selection via Deep Learning (mmWave)*, 2020\n"
        "- He et al., *Model-Driven Deep Learning for Physical Layer Communications*, 2019"
    )
