import streamlit as st

st.set_page_config(page_title="Visualization | Sionna Lecture", page_icon="📊", layout="wide")

st.title("📊 결과 시각화")
st.caption("세션 3 — Constellation / BER sweep / CIR")

st.info("준비 중. matplotlib + plotly 조합으로 발표용 그림 만드는 패턴.")

st.markdown(
    """
    ### 다룰 내용
    - Constellation diagram, eye diagram
    - BER vs SNR — 파라미터 sweep 자동화
    - CIR / Channel frequency response 시각화
    - 재현 가능한 그림: style, layout, colormap
    - Plotly 인터랙티브 데모
    """
)
