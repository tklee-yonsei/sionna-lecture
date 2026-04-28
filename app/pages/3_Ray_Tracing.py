import streamlit as st

st.set_page_config(page_title="Ray Tracing | Sionna Lecture", page_icon="🏙️", layout="wide")

st.title("🏙️ Sionna RT")
st.caption("세션 4 — Mitsuba scene / path tracing / coverage map")

st.info("준비 중. RT 의 무거운 결과는 `scripts/precompute_rt.py` 에서 미리 계산해 놓고 여기서 불러오기.")

st.markdown(
    """
    ### 다룰 내용
    - Mitsuba scene 개념 — 3D 모델 + material properties
    - 도시 scene 로딩 → Tx/Rx 배치
    - Path tracing — 다중경로, 반사/회절 시각화
    - Coverage map / Radio map 생성
    - CIR 추출 — 통계적 채널과 비교
    """
)
