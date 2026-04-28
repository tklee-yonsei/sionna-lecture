# Sionna Lecture

대학원생 통신 수업 보조 강의 (3h × 2 = 6h) — Sionna 2.x 사용법, 결과 시각화, RT, Blender 갤러리.

## 환경

- **개발 머신**: macOS (이 repo)
- **시연 머신**: `ou` (Ubuntu 24.04, RTX 3090 24GB, Docker + nvidia runtime)
- **스택**: Sionna 2.x (PyTorch backend) · Python 3.12 · Streamlit

## 워크플로우 (로컬 개발 + 원격 실행)

```bash
# 로컬에서 코드 수정 → ou 로 sync
make sync

# 최초 1회 (또는 의존성 변경 시): 이미지 빌드 (~10-15분)
make build

# 컨테이너 기동
make up

# 강의자 노트북에서 브라우저로 보기 — 별도 터미널 유지
make port
# → http://localhost:8501
```

다른 명령:

| 명령 | 설명 |
|------|------|
| `make logs` | streamlit 로그 tail |
| `make ps` | 컨테이너 상태 |
| `make ssh` | 컨테이너 안 bash |
| `make down` | 컨테이너 정지 |
| `make smoke` | 컨테이너 내부에서 torch/cuda/sionna import sanity check |

## 디렉토리

| 경로 | 역할 |
|------|------|
| `app/` | Streamlit 데모 — 강의장에서 화면에 보이는 표면 |
| `src/` | 정리된 Sionna 활용 코드 (학생들이 강의 후 들여다볼 자산) |
| `blender/` | Blender 트랙 — 별도 워크플로우, 결과만 갤러리에 노출 |
| `scripts/` | 사전 계산 (RT 캐시 등 강의 중에 돌리면 안 되는 무거운 작업) |
| `assets/` | 사전 계산 결과 / Blender 렌더 (gitignore) |
| `docker/` | Dockerfile, compose |
| `slides/` | Notion 발표 자료 메모 |

## 강의 구성

### Day 1 — Sionna 사용법과 결과 보기 (3h)
1. **세션 1** — Sionna 입문, 모듈 구조, 환경
2. **세션 2** (page `1_Link_Level`) — Mapper / Channel / Demapper, 5G NR PUSCH
3. **세션 3** (page `2_Visualization`) — Constellation, BER sweep, CIR

### Day 2 — RT 와 Blender 시각화 (3h)
4. **세션 4** (page `3_Ray_Tracing`) — Mitsuba scene, path tracing, coverage map
5. **세션 5** (page `4_Blender_Gallery`) — Sionna RT → Blender 발표용 시각화
6. **세션 6** (page `5_Beyond`) — AI 사례 + 클라우드 분산 + Q&A
