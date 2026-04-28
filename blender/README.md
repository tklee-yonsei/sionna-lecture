# Blender 트랙

Sionna RT 결과를 발표용 시각화로 만드는 별도 워크플로우. 강의의 메인 색깔 (세션 5) 이지만 Streamlit 표면과는 독립적으로 운영.

## 워크플로우

1. **결과 export** — `scripts/precompute_rt.py` 또는 RT 페이지에서 Sionna scene 의 ray paths / coverage map 을 numpy / glTF / OBJ 로 저장 (`assets/precomputed/`)
2. **Blender 임포트** — `blender/scripts/import_sionna_scene.py` 로 import
3. **시각화** — 카메라 / 라이팅 / 머티리얼 세팅 (`blender/scenes/*.blend` 에 저장)
4. **렌더** — 결과 PNG / MP4 를 `assets/blender_renders/` 로 저장
5. **갤러리 노출** — Streamlit `4_Blender_Gallery` 페이지가 자동 인식

## 라이브 시연

강의 중에는 `blender/live_demo/` 에 미리 세팅된 `.blend` 를 띄워두고 카메라 무브 정도만 시연. 사고 위험 줄이고 임팩트는 살리는 방식.

## 디렉토리

| 경로 | 용도 |
|------|------|
| `scenes/` | 작업 중인 `.blend` 파일 (rsync 제외) |
| `scripts/` | bpy 스크립트 — import / render / export |
| `live_demo/` | 강의 중 띄울 미리 세팅된 `.blend` |
