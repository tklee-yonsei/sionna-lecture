import streamlit as st

st.set_page_config(page_title="Link-Level | Sionna Lecture", page_icon="📡", layout="wide")

st.title("📡 Link-Level 시뮬레이션")
st.caption("세션 2 — Mapper / Channel / Demapper, 5G NR PUSCH end-to-end")

st.info("준비 중. 변조 방식 / 채널 모델 / 코딩 on-off 를 인터랙티브하게 비교하는 데모.")

st.markdown(
    """
    ### 다룰 내용
    - 핵심 컴포넌트 둘러보기 — Mapper / Channel / Demapper / OFDM blocks
    - 변조 방식별 BER 차이 (QPSK / 16QAM / 64QAM)
    - Channel model 비교 (AWGN / Rayleigh / CDL-A vs CDL-C)
    - LDPC 코딩 on/off 효과
    - 5G NR PUSCH end-to-end 한 사이클
    """
)
