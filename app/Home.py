import streamlit as st

st.set_page_config(
    page_title="Sionna Lecture",
    page_icon="📡",
    layout="wide",
)

st.title("📡 Sionna 활용 강의")
st.caption("통신 수업 수강 대학원생 대상 · 6시간 (3h × 2)")

st.markdown(
    """
    ## 강의 개요

    Sionna 2.x 를 활용한 **통신 시뮬레이션 도구 시연** 강의입니다.
    이론보다 *어떤 도구를 쓰면 무엇까지 가능한가* 에 초점을 둡니다.

    ## 6시간 로드맵

    ### Day 1 — Sionna 사용법과 결과 보기
    1. **Link-Level** — Mapper / Channel / Demapper, 5G NR PUSCH 한 사이클
    2. **Visualization** — Constellation, BER vs SNR sweep, CIR 시각화

    ### Day 2 — Sionna RT 와 Blender 시각화
    3. **Ray Tracing** — Mitsuba scene, path tracing, coverage map
    4. **Blender Gallery** — RT 결과의 발표용 시각화 모음
    5. **Beyond** — AI 통합 사례, 클라우드 분산 시연, Q&A

    ---
    좌측 사이드바에서 페이지를 선택하세요.
    """
)

with st.sidebar:
    st.subheader("환경")
    try:
        import torch

        st.write(f"**PyTorch**: `{torch.__version__}`")
        cuda_ok = torch.cuda.is_available()
        st.write(f"**CUDA available**: `{cuda_ok}`")
        if cuda_ok:
            st.write(f"**GPU**: `{torch.cuda.get_device_name(0)}`")
            st.write(f"**Capability**: `sm_{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]}`")
    except Exception as e:
        st.warning(f"PyTorch import 실패: {e}")

    try:
        import sionna  # noqa: F401

        st.write(f"**Sionna**: `{sionna.__version__}`")
    except Exception as e:
        st.warning(f"Sionna import 실패: {e}")
