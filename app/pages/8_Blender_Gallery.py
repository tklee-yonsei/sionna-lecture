"""Session-5 표면: 사전 렌더링된 Blender 결과를 자동 노출하는 갤러리.

페이지 자체는 콘텐츠 표시만 — 실제 작업 (export → Blender → 렌더) 은
``blender/`` 트랙에서 별도로 진행됩니다. 이 페이지는 ``assets/blender_renders/``
디렉토리의 이미지/영상을 스캔해서 발표용 그리드로 띄웁니다.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _ui import apply_style, hero  # noqa: E402


st.set_page_config(page_title="Blender Gallery | Sionna Lecture", page_icon="🎨", layout="wide")
apply_style()

hero(
    crumb="세션 5 · DAY 2",
    title="🎨 Blender 갤러리",
    subtitle="Sionna RT 결과의 발표용 시각화 — 강의의 메인 색깔",
)

st.markdown(
    """
    **워크플로**: Sionna RT 결과를 Python 으로 export → Blender 에서 import →
    수동으로 카메라/라이팅/렌더 → 결과를 `assets/blender_renders/` 에 저장 →
    이 페이지가 자동으로 노출.
    """
)

with st.expander("export → import 명령 (강의 중 라이브로 굳이 안 돌려도 됨)", expanded=False):
    st.code(
        """# 1. 컨테이너 안에서 Sionna RT bundle 만들기
python scripts/precompute_blender_export.py \\
    --scene simple_street_canyon \\
    --tx -25 0.1 25 \\
    --rx  25 0.1 1.5 \\
    --max-depth 3 \\
    --out blender/exports/canyon_demo

# 2. Blender 에서 import (GUI 또는 headless)
blender -b -P blender/scripts/import_sionna_scene.py -- \\
    --bundle blender/exports/canyon_demo/bundle.json

# 3. 렌더 → assets/blender_renders/ 에 저장하면 이 페이지에 즉시 노출""",
        language="bash",
    )


# --- gallery scan ---------------------------------------------------------

RENDERS_DIR = Path("/workspace/assets/blender_renders")

st.divider()
st.subheader("갤러리")

if not RENDERS_DIR.exists():
    st.warning(f"갤러리 디렉토리가 없습니다: `{RENDERS_DIR}`")
else:
    images = (
        sorted(RENDERS_DIR.glob("*.png"))
        + sorted(RENDERS_DIR.glob("*.jpg"))
        + sorted(RENDERS_DIR.glob("*.jpeg"))
    )
    videos = sorted(RENDERS_DIR.glob("*.mp4")) + sorted(RENDERS_DIR.glob("*.webm"))

    if not (images or videos):
        st.info(
            "아직 렌더 결과물이 없습니다. `blender/` 트랙에서 만든 결과를 "
            "`assets/blender_renders/` 디렉토리에 넣어주세요."
        )

    if images:
        st.markdown("#### 이미지")
        cols = st.columns(2)
        for i, img in enumerate(images):
            with cols[i % 2]:
                st.image(str(img), caption=img.name, width="stretch")

    if videos:
        st.markdown("#### 영상")
        for vid in videos:
            st.video(str(vid))
            st.caption(vid.name)


st.divider()
st.markdown(
    """
    ### 라이브 시연
    - `blender/live_demo/*.blend` 를 강의 중 별도 창으로 띄워두고 카메라 무브 정도만 시연
    - 복잡한 작업 (HDRI 셋업, 노드 그래프 수정) 은 사전 렌더링하여 이 갤러리로
    - 자세한 워크플로는 `blender/README.md`
    """
)
