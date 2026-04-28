from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Blender Gallery | Sionna Lecture", page_icon="🎨", layout="wide")

st.title("🎨 Blender 갤러리")
st.caption("세션 5 — Sionna RT 결과의 발표용 시각화 (강의의 메인 색깔)")

st.info(
    "이 페이지는 `assets/blender_renders/` 안의 이미지·영상을 자동 노출합니다. "
    "Blender 작업 자체는 별도 트랙(`blender/`)에서 수행."
)

renders_dir = Path("/workspace/assets/blender_renders")
if not renders_dir.exists():
    st.warning(f"갤러리 디렉토리가 비어 있습니다: `{renders_dir}`")
else:
    images = sorted(renders_dir.glob("*.png")) + sorted(renders_dir.glob("*.jpg"))
    videos = sorted(renders_dir.glob("*.mp4"))

    if not (images or videos):
        st.warning("아직 렌더 결과물이 없습니다. Blender 트랙에서 만든 결과를 여기 디렉토리에 넣어주세요.")

    if images:
        st.subheader("이미지")
        cols = st.columns(2)
        for i, img in enumerate(images):
            with cols[i % 2]:
                st.image(str(img), caption=img.name, use_container_width=True)

    if videos:
        st.subheader("영상")
        for vid in videos:
            st.video(str(vid))
            st.caption(vid.name)

st.divider()
st.markdown(
    """
    ### 라이브 시연
    `blender/live_demo/*.blend` 를 강의 중 별도 창으로 띄워 카메라 무브 정도만 시연.
    복잡한 작업은 사전 렌더링하여 이 갤러리로.
    """
)
