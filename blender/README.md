# Blender 트랙

Sionna RT 결과를 발표용 시각화로 만드는 별도 워크플로우. 강의의 메인 색깔 (세션 5) 이지만 Streamlit 표면과는 독립적으로 운영합니다.

## 전체 워크플로

```
[Sionna RT 시뮬]
   src.rt.scenes.trace_paths
   src.rt.geometry.extract_scene_geometry
        │
        ▼
[Python: bundle 생성]
   scripts/precompute_blender_export.py
        │
        ▼  (blender/exports/<name>/bundle.json + meshes/*.obj)
[Blender]
   blender/scripts/import_sionna_scene.py
        │
        ▼
[수동 카메라 / 라이팅 / 머티리얼]
        │
        ▼
[렌더 → assets/blender_renders/]
        │
        ▼
[Streamlit 갤러리 페이지가 자동 노출]
   app/pages/4_Blender_Gallery.py
```

## 빠른 사용법

### 1. Python 쪽에서 export

컨테이너 안에서 (또는 sionna 가 설치된 환경에서):

```bash
python scripts/precompute_blender_export.py \
    --scene simple_street_canyon \
    --tx -25 0.1 25 \
    --rx 25 0.1 1.5 \
    --max-depth 3 \
    --out blender/exports/canyon_demo
```

만들어지는 것:
- `blender/exports/canyon_demo/bundle.json` — 메타데이터 + path 좌표 + Tx/Rx
- `blender/exports/canyon_demo/meshes/*.obj` — 각 scene object 의 mesh

### 2. Blender 에서 import

GUI:
```
File → Import → import_sionna_scene.py 실행
```
또는 headless:
```bash
blender -b -P blender/scripts/import_sionna_scene.py -- \
    --bundle blender/exports/canyon_demo/bundle.json
```

생성되는 Blender object:
- 각 scene mesh — building / floor 머티리얼 적용
- 각 path — `path_rx<j>_tx<i>_p<k>` 이름의 curve, bounce 수별 색상 (LOS 빨강, 1-bnc 파랑, 2-bnc 초록, 3+ 주황)
- Tx / Rx — empty marker

### 3. 카메라 / 라이팅 / 렌더

수동으로 Blender 안에서:
1. 카메라 위치/각도 설정
2. 라이팅 (HDRI 권장)
3. 머티리얼 다듬기 (path bevel 두께 등 자유롭게)
4. F12 또는 `Render → Render Image` / `Render Animation`
5. **출력은 `assets/blender_renders/` 디렉토리에**:
   - `assets/blender_renders/<your_render>.png`
   - `assets/blender_renders/<your_animation>.mp4`

### 4. Streamlit 갤러리 자동 노출

`assets/blender_renders/` 안의 PNG/JPG/MP4 가 페이지에 자동으로 뜹니다.
새 렌더 추가 → 페이지 새로고침 → 즉시 반영.

## 라이브 시연 팁

강의 중 5분 내에 보여주려면:
- 미리 세팅된 `.blend` 파일을 `blender/live_demo/` 에 두고
- 강의 중에 새 frame 추가, 카메라 무브, F12 한 번 정도만
- 복잡한 작업 (HDRI 셋업, 노드 그래프 수정) 은 사전에 끝내두기

## 디렉토리

| 경로 | 용도 |
|------|------|
| `scenes/` | 작업 중인 `.blend` 파일 (rsync 제외) |
| `scripts/` | bpy 스크립트 — import / render / export |
| `live_demo/` | 강의 중 띄울 미리 세팅된 `.blend` |
| `exports/` | precompute 가 만든 bundle (rsync 제외 권장) |
