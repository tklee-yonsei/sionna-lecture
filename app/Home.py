import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ui import apply_style, hero

st.set_page_config(
    page_title="Sionna Lecture",
    page_icon="📡",
    layout="wide",
)
apply_style()

hero(
    crumb="Day 1 · 통신 수업 수강 대학원생 대상",
    title="📡 Sionna 활용 강의",
    subtitle="Sionna 2.x — 어떤 도구를 쓰면 어디까지 갈 수 있는가",
)

st.markdown("""
## 로드맵

#### 세션 2 — Sionna PHY · 사용법과 결과 보기
1. **Link-Level** — Mapper / Channel / Demapper + LDPC R=1/2
2. **5G NR PUSCH** — 표준 한 사이클 (AWGN · CDL-A · CDL-C)
3. **Visualization** — Eye diagram, CIR, publication-grade matplotlib

#### 세션 4 — Sionna RT · 광선 추적
4. **Ray Tracing** — Mitsuba scene, path tracing, coverage map
5. **Blender Gallery** — 텍스처드 렌더링

#### 세션 6 — 마무리
6. **Beyond** — 더 나아가서

---
좌측 사이드바에서 페이지를 선택하세요.
""")

with st.sidebar:
    st.markdown("### 🛠 환경")
    try:
        import torch

        st.write(f"**PyTorch**: `{torch.__version__}`")
        cuda_ok = torch.cuda.is_available()
        st.write(f"**CUDA available**: `{cuda_ok}`")
        if cuda_ok:
            st.write(f"**GPU**: `{torch.cuda.get_device_name(0)}`")
            st.write(
                f"**Capability**: `sm_{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]}`"
            )
    except Exception as e:
        st.warning(f"PyTorch import 실패: {e}")

    try:
        import sionna  # noqa: F401

        st.write(f"**Sionna**: `{sionna.__version__}`")
    except Exception as e:
        st.warning(f"Sionna import 실패: {e}")
