"""Session-6 wrap: AI/ML 통합 사례 · 클라우드 분산 cameo · Q&A 자료.

콘텐츠 위주의 페이지 — RT 페이지처럼 무거운 컴퓨트는 없음. 강의자가
강의장에서 슬라이드 대신 띄워두고 한 탭씩 짚어가며 진행하는 용도.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _ui import apply_style, hero  # noqa: E402


st.set_page_config(page_title="Beyond | Sionna Lecture", page_icon="🚀", layout="wide")
apply_style()

hero(
    crumb="세션 6 · DAY 2",
    title="🚀 더 나아가서",
    subtitle="AI 통합 사례 · 클라우드 분산 시연 · Q&A",
)

st.markdown(
    """
    Day 2 마무리. 지금까지 본 Sionna PHY / RT 가 *그 자체로 뭘 할 수 있는가* 를 봤다면,
    이번 세션은 그 위에 무엇이 얹히는지 — **AI / ML 통합** , **연구 규모로 돌리기** ,
    그리고 **본인 연구에 어떻게 끼워넣을지** — 세 갈래로 나눠서 살펴봅니다.
    """
)


tab_ai, tab_k8s, tab_qa = st.tabs([
    "🤖 AI / ML 통합",
    "☁️ 클라우드 분산",
    "💬 Q&A · 자료",
])


# ===================================================================== AI / ML

with tab_ai:
    st.subheader("Differentiable simulator 가 열어주는 세 갈래")
    st.caption(
        "Sionna 가 다른 통신 시뮬레이터들과 결정적으로 갈리는 지점은 "
        "**모든 블록이 PyTorch 미분 가능한 함수** 라는 점입니다. "
        "이 한 가지가 AI / ML 결합의 가능성을 통째로 바꿉니다."
    )

    # ----- 1. Neural Receiver
    st.markdown("### 1. Neural Receiver — 수신단 통째 학습")
    cols = st.columns([3, 2])
    with cols[0]:
        st.markdown(
            """
            **핵심 아이디어**: 전통적인 수신기는 *Channel estimator → Equalizer →
            Demapper → Decoder* 가 줄줄이 연결돼 있고, 각 단을 따로 설계합니다.
            Neural receiver 는 이 사슬을 **하나의 신경망** 으로 대체합니다.

            - 입력: 수신 신호 `y`, 추정 노이즈 분산 `σ²`
            - 출력: bit-level LLR (혹은 hard bits)
            - 학습: end-to-end with cross-entropy on transmitted bits

            **언제 이기는가**:
            - Imperfect CSI / channel mismatch — 학습 데이터가 그 mismatch 를 본 경우
            - Low SNR + nonlinear 효과 (PA, ADC 양자화)
            - Pilot overhead 줄이기 (덜 자주, 덜 많이)
            """
        )
    with cols[1]:
        st.code(
            """# Sionna 2.x neural receiver 골격
class NeuralReceiver(torch.nn.Module):
    def __init__(self, num_bits_per_symbol):
        super().__init__()
        self.cnn = build_cnn(...)  # ResNet etc.
        self.head = torch.nn.Linear(...,
                       num_bits_per_symbol)

    def forward(self, y, no):
        # y: (batch, 14, 76, 2)  OFDM grid
        x = torch.cat([y, no_grid(no, y)], -1)
        feat = self.cnn(x)
        return self.head(feat)   # LLR""",
            language="python",
        )
    st.caption(
        "참고: NVIDIA Sionna 공식 튜토리얼의 Neural Receiver Notebook — "
        "5G NR PUSCH chain 위에 학습된 receiver 가 약 1 dB 이득을 보임."
    )

    st.divider()

    # ----- 2. Channel Prediction
    st.markdown("### 2. Channel Prediction — CSI 보간/예측")
    st.markdown(
        """
        고속 이동 (자율주행, 드론) 환경에선 channel estimate 가 빠르게 stale 됩니다.
        과거 CSI 샘플 시퀀스 → 미래 CSI 를 학습으로 예측하면, **pilot overhead 를 그대로
        두고도 effective Doppler 한계** 가 늘어납니다.

        - LSTM / Transformer 류 sequence model
        - Sionna RT 로 한 trajectory 의 CIR 시퀀스를 합성 → 학습 데이터로 사용 (오늘 본 trajectory animation 의 데이터화)
        - 검증: AWGN 채널 추정 + 예측치를 link-level chain 에 꽂아 BER 측정
        """
    )

    st.divider()

    # ----- 3. Beam selection / CSI feedback
    st.markdown("### 3. Beam Selection · CSI Feedback Compression")
    st.markdown(
        """
        mmWave / 6G 시스템은 송수신 모두 수십~수백 개의 candidate beam 을 둡니다.
        모든 beam pair 를 sweep 하는 건 latency / overhead 측면에서 부담이라
        **scene context (geometry, RT 결과) → 추천 beam** 학습이 활발한 분야:

        - 입력: Sionna RT 의 coverage map / 도시 geometry feature
        - 출력: top-K candidate beams
        - "Site-specific" learning — 학습된 모델이 그 도시 그 위치에 맞춰 동작
        """
    )

    st.divider()

    # ----- Why differentiable?
    st.markdown("### 그래서 왜 *differentiable* 가 중요한가")
    cols = st.columns(3)
    cols[0].metric(
        "Forward pass", "통신 chain 시뮬",
        help="Mapper → Channel → Demapper 등 모든 sionna.phy 블록이 nn.Module",
    )
    cols[1].metric(
        "Backward pass", "loss → 모델 파라미터",
        help="end-to-end gradient. AI 모델만 따로 학습할 필요 X",
    )
    cols[2].metric(
        "Sionna RT", "ray tracing 까지 미분 가능",
        help="Mitsuba 3 + Dr.Jit 기반. coverage map gradient 등 가능",
    )


# ============================================================== 클라우드 분산

with tab_k8s:
    st.subheader("Sionna 시뮬레이션을 *연구 규모* 로 돌리려면")
    st.caption(
        "한 번 돌리는 건 노트북 GPU 로도 가능하지만, "
        "neural receiver 학습 / Monte-Carlo BER curves / parameter sweeps 처럼 "
        "수천~수만 번 돌려야 하는 시나리오는 한 GPU 로 며칠이 걸립니다."
    )

    st.markdown("### 일하는 단위가 늘어나는 양상")
    cols = st.columns(4)
    cols[0].metric("1 회 시뮬", "~10 초", help="간단한 link-level chain, 단일 SNR")
    cols[1].metric("100 SNR sweep", "~17 분", help="Monte-Carlo BER curve")
    cols[2].metric(
        "10,000 회",
        "~28 시간 (1 GPU)",
        help="Neural receiver 학습 데이터 또는 hyperparameter sweep",
    )
    cols[3].metric(
        "10,000 회 (분산)",
        "~1 시간 (30 GPU)",
        help="Kubernetes / k3s 위에 worker pod 30개로 fan-out",
    )

    st.divider()

    st.markdown("### 분산 실행의 구조")
    st.markdown(
        """
        ```
              ┌──────────────────────┐
              │   submit_jobs.py     │   파라미터 sweep 정의 (예: SNR × scene × seed)
              └──────────┬───────────┘
                         │ kubectl apply
                         ▼
        ┌─────────────────────────────────────────────────┐
        │       k3s Cluster  ·  30 GPU worker pods       │
        │                                                 │
        │  ┌─Sionna sim job┐  ┌─Sionna sim job┐  ...    │
        │  │  (1 task)     │  │  (1 task)     │          │
        │  └───────┬───────┘  └───────┬───────┘          │
        │          ▼                  ▼                  │
        │  ┌──────────────────────────────────────┐      │
        │  │   shared volume: results / .h5 / .npz │      │
        │  └──────────────────────────────────────┘      │
        └────────────────────────┬────────────────────────┘
                                 │
                                 ▼
              ┌──────────────────────┐
              │   aggregate / plot   │   Streamlit / Notebook 으로 결과 확인
              └──────────────────────┘
        ```
        """
    )

    st.markdown("### 패키징 — Docker 한 번이면 모든 노드에서 같은 Sionna 환경")
    st.code(
        """# Dockerfile (이 강의 repo 의 docker/Dockerfile 발췌)
FROM nvidia/cuda:12.6.3-cudnn-devel-ubuntu24.04
RUN apt-get update && apt-get install -y python3 python3-pip libgl1 ...
RUN pip install torch --index-url https://download.pytorch.org/whl/cu126
RUN pip install sionna sionna-rt streamlit plotly matplotlib h5py

WORKDIR /workspace
COPY . .
ENTRYPOINT ["python", "scripts/run_one_sweep.py"]""",
        language="dockerfile",
    )

    st.markdown(
        """
        Sweep 한 줄 = pod 한 개. 결과는 shared volume 에 모이고, 강의 repo 의
        Streamlit 페이지로 곧장 확인 가능. **여러분의 연구 그룹이 GPU 가 한
        대 이상이면 이 패턴은 곧장 적용 가능합니다** — 6G Open Hub 인프라를
        함께 쓰고 싶으면 강의자에게 문의.
        """
    )

    with st.expander("같은 repo 안에서 분산 실행 시도해보고 싶다면"):
        st.markdown(
            """
            - 이 repo 가 Docker 로 빌드되어 있어 그대로 image 로 쓸 수 있습니다.
            - `docker build -t sionna-lecture:latest .`
            - K3s / minikube 만 있으면 `kubectl apply -f deploy/sionna-job.yaml` 로
              일괄 sweep 시작.
            - 별도 sweep template / aggregation pipeline 은 강의자 측 6G Open Hub
              repo 에 정리되어 있습니다 (요청 시 공유).
            """
        )


# =========================================================== Q&A & 자료

with tab_qa:
    st.subheader("연구 적용 시작점")
    st.caption(
        "본인 연구 주제에 따라 Sionna 가 어디서부터 도움이 되는지를 정리. "
        "강의 마지막 20분은 학생 분들 본인 연구 이야기를 듣고 구체적인 진입로를 같이 찾는 시간."
    )

    cols = st.columns(2)
    with cols[0]:
        st.markdown("#### 통신 모델링 / propagation 연구")
        st.markdown(
            """
            - Sionna RT 의 `RadioMaterial` 을 직접 정의해서 새 환경 (실내, 차량 내부,
              체내 통신) 의 전파 모델 검증
            - Coverage / link-budget 시뮬레이션 데이터로 표준화 기여
            - 시작점: 오늘 본 RT 페이지의 `coverage_map` 코드 + 본인 환경의 .obj 모델
            """
        )

        st.markdown("#### AI/ML for communications")
        st.markdown(
            """
            - End-to-end learning: 모듈레이션 / coding / receiver 통째로 학습
            - Channel prediction / beam selection (위의 AI 탭 참고)
            - 시작점: Sionna 공식 튜토리얼의 *Neural Receiver* / *AI for 5G NR PUSCH*
            """
        )

    with cols[1]:
        st.markdown("#### 시스템 레벨 / RAN")
        st.markdown(
            """
            - Sionna SYS 로 multi-cell BLER, scheduler, link adaptation 시뮬
            - O-RAN xApp / rApp 와 연계 — Sionna 가 *digital twin* 역할
            - 시작점: 오늘 강의 자료에는 안 들어왔지만 `sionna.sys` 모듈 자체 튜토리얼
              참고 (강의자에게 문의)
            """
        )

        st.markdown("#### RAN 인프라 · 클라우드 6G")
        st.markdown(
            """
            - 우리 연구실 6G Open Hub: K3s 위에 Sionna + 다른 시뮬레이터 통합
            - 학생 본인 시뮬을 cluster 에 올려 만 개 단위 sweep
            - 시작점: 강의자에게 access 요청
            """
        )

    st.divider()

    st.subheader("자료 / 링크")
    st.markdown(
        """
        - **Sionna 공식 문서** — <https://nvlabs.github.io/sionna/>
        - **Sionna RT 페이퍼** — *"Sionna RT: Differentiable Ray Tracing for Radio Propagation Modeling"*
        - **Sionna 2.0 발표** — NVIDIA blog post (검색: "Sionna 2.0 PyTorch")
        - **이 강의 repo** — 슬라이드/실습/Streamlit 데모 모두 포함 (강의자에게 클론 권한 요청)
        - **6G Open Hub** — 분산 시뮬레이션 / K3s 인프라 (요청 시 access)
        """
    )

    st.divider()

    st.subheader("마무리")
    st.markdown(
        """
        - **오늘 다룬 것** — Sionna 2.x PHY 로 link-level 시뮬, 결과 시각화 패턴,
          Sionna RT 로 도시 scene 위 path tracing / coverage / 다중 Tx-Rx /
          trajectory & 차량 트래픽 시나리오까지.
        - **여러분이 가져갈 것** — 본인 연구를 *코드로 굴리는* 한 가지 표준 도구.
          MATLAB Communications Toolbox 와 달리 AI 친화적, 오픈소스, GPU/분산 가능.
        - **다음 단계** — 본인 졸업 논문 / 학기 프로젝트의 한 component 를
          이 도구로 다시 짜보기. 막히면 연락.
        """
    )

    with st.expander("강의자 연락 / Q&A"):
        st.markdown(
            """
            - 이메일: *(채워주세요)*
            - 연구실 / 사무실: *(채워주세요)*
            - 이 강의 repo issue tracker: *(채워주세요)*
            """
        )
