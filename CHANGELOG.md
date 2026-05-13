# 변경 이력

이 프로젝트의 모든 주요 변경사항은 이 파일에 기록됩니다.

형식은 [Keep a Changelog](https://keepachangelog.com/ko/1.0.0/)를 따르며,
이 프로젝트는 [Semantic Versioning](https://semver.org/lang/ko/)을 준수합니다.

## 1.0.0 - 2026-05-13

### 추가됨 1.0.0

- **🔄 Reframing 페이지 (`pages/7_Reframing.py`) — 통신 문제를 ML 문제로**
  - "Coverage Map 은 이미지" → "image-to-image translation" → RadioUNet 으로 이어지는 7개 섹션
  - Sionna RT vs RadioUNet 속도 비교 (로그 스케일 막대그래프, ~1000× speedup 시각화)
  - RadioMapSeer 데이터 파이프라인 다이어그램 (3D 도시 → Sionna RT → 56k pairs → U-Net)
  - 통신 ↔ ML reframing 사례 표 (Coverage / CSI feedback / Beam / Localization / Symbol detection / 트래픽)
  - CV · NLP · GNN/RL 카테고리별 도구 매핑 + 참고 문헌 4건
- **🧠 학습된 RadioUNet 라이브 추론 섹션** (Reframing 페이지 내)
  - 가중치/데이터셋 자동 감지, 없으면 다운로드/학습 안내
  - 검증 샘플 5,608개 인덱스 슬라이더
  - 4-panel 비교 (Input + Tx · Ground truth · Prediction · Error)
  - 메트릭: Inference time · MAE · NMSE · Map/Tx ID
- **RadioUNet 학습 파이프라인** (`src/ml/` + `scripts/`)
  - `src/ml/radiomapseer.py` — RadioMapSeer (3GB, 56k 샘플) PyTorch Dataset, train/val split
  - `src/ml/radiounet.py` — U-Net (7.7M params, base=32), `infer(model, building, tx) → (pred, elapsed_ms)`
  - `scripts/download_radiomapseer.py` — Google Drive 자동 다운로드 (`gdown` 자동 설치), zip/tar/7z/rar 포맷 자동 감지 + unrar 자동 설치
  - `scripts/train_radiounet.py` — Adam + L1, 베스트 모델 저장, JSON 학습 로그
  - `scripts/infer_radiounet.py` — CLI sanity-check (`assets/radiounet_test.png` 4-panel grid 생성)
- **Coverage Map 토글** (Ray Tracing 페이지)
  - `Sionna RT (정확)` vs `Fast 2D approximation (RadioUNet-style)` 선택
  - `src/rt/fast_coverage.py` — 빌딩 bounding-box + LOS 64-sample ray-cast, 평균 50-100 ms
  - 메트릭에 compute time 표시 (Sionna RT 와 1000× 차이 직접 비교)
- **Makefile 백그라운드 학습 targets**
  - `make train-bg` — `docker compose exec -d` + `python -u` 로 detached 학습, SSH 끊겨도 살아남음
  - `make train-log` — `tail -f` 로 실시간 로그
  - `make train-status` — pgrep + nvidia-smi 결합
  - `make train-kill` — Ctrl+C 안 먹을 때 비상 종료
  - `make infer-test` — 학습 중에도 가중치 검증 가능

### 개선됨 1.0.0

- Streamlit 우측 상단 Deploy/햄버거 메뉴 클릭 영역 복원 (이전엔 투명 헤더로 클릭이 안 됨)
- `.rsyncignore` 에 `assets/radiomapseer/`, `assets/radiounet.pt`, 학습 로그 추가 — `rsync --delete` 가 GPU 머신의 학습 결과물을 삭제하지 않도록
- Docker 컨테이너 `shm_size: 8gb` 설정 추가 (PyTorch DataLoader `num_workers > 0` 에서 `/dev/shm` 부족 에러 방지)

### 수정됨 1.0.0

- Channel Models 페이지의 `_run_awgn` / `_run_rayleigh` 가 GPU 컨테이너에서 `cuda:0 vs cpu` device 불일치 에러 — numpy 변환을 산술 *전* 에 수행하도록 정리
- `channels.py:73` 의 `no / (h_flat.abs() ** 2)` device 불일치 잠재 버그 — `no.to(h_flat.device)` 로 정렬
- SSH+`docker compose exec -T` 조합에서 Ctrl+C 가 컨테이너 안 Python 프로세스로 전달 안 되던 문제 — `-T` 제거 + `ssh -t` 적용

## 0.3.0 - 2026-05-12

### 추가됨 0.3.0

- **🔬 Step by Step 페이지 (`pages/2_Step_by_Step.py`)** — 4-블록 chain 한 단계씩
  - 비트 → 심볼 (Mapper): 컬러 박스 비트열, m-비트 그룹핑, mini constellation
  - 심볼 → 수신 (Channel): 2-panel constellation + 송신→수신 화살표
  - 수신 → LLR (Demapper): 슬라이더로 한 심볼 선택, 거리 점선 + LLR 막대
  - LLR → 비트 (Hard decision): 정상/에러 색 구분 막대 + 송신 vs 복원 비트 비교 strip
- **🌫️ Channel Models 페이지 (`pages/3_Channel_Models.py`)** — AWGN · Rayleigh · Rician 비교
  - 각 채널에 "💡 언제 일어나나" 물리적 컨텍스트 섹션
  - AWGN: 잡음 구름, Re/Im 히스토그램 + 이론 PDF 오버레이
  - Rayleigh: 등화 전 구름, |h| Rayleigh PDF, ∠h Uniform PDF, ZF 등화, deep fade 타임라인
  - Rician (신규 채널): K-factor 슬라이더 (−10 ~ +20 dB), Rician PDF (scipy), AWGN ↔ Rayleigh 사이 연속 보간
  - "🛰 Ray Tracing → Rayleigh 연결" 섹션: N-경로 합산 head-to-tail 시각화 + |h| 분포 CLT 수렴
  - "📚 Sionna 가 더 제공하는 채널 모델" 표 (TDL, CDL, UMa/UMi/RMa, BSC, EDFA 등)
- **📊 Ray Tracing CIR 탭에 flat vs frequency-selective 분석 추가**
  - `Bc ≈ 1/στ` coherence bandwidth 계산
  - 신호 대역폭 4개 프리셋 (1 MHz · LTE 20 · 5G NR 100 · mmWave 400) 토글
  - `|H(f)|` 플롯 + ±3 dB flat zone 음영, peak-to-trough 메트릭, 판정 (flat / 약한 selective / 강한 selective)
  - 같은 채널 × 다른 시스템 비교 표
  - "OFDM이 하는 일" 설명 (15 kHz 부반송파 / Bc 비율 자동 계산)

### 개선됨 0.3.0

- `simulate_link` "코드 보기" 탭을 내부 탭 2개로 분할 — `_run_uncoded` (chain 본체 18줄) vs `simulate_link` (dispatcher) — 슬라이드의 "18줄" 약속을 학생이 직접 확인 가능
- `channels.py::apply_channel` 의 분기 구조를 `if / elif / elif` 패턴으로 정리 — 슬라이드의 "새 채널 추가 한 줄" 예시와 일치
- Rayleigh "언제 일어나나" 섹션 narrative 확장 (다중경로 → 보강·상쇄 간섭 → envelope → Rayleigh, "신호 막대기 흔들림" 비유 포함)

## 0.2.0 - 2026-05-11

### 추가됨 0.2.0

- **5G NR LDPC R=1/2 코딩 옵션** (Link Level 페이지)
  - `simulate_link()` 에 `coding="none"|"ldpc"`, `info_bits_per_codeword`, `coderate` 인자 추가
  - `_run_uncoded` / `_run_ldpc` 헬퍼 분리 — dispatcher 패턴
  - `frozen=True` `LinkResult` dataclass 에 `coding`, `coderate` 필드 추가
  - 사이드바 Coding 라디오 (Uncoded / LDPC R=1/2)
  - BER sweep 가 3 mod × 2 ch × 2 coding = 12 곡선 (LDPC cliff 시각화)
  - BER = 0 일 때 `< 1/N` 형태로 sampling floor 표시 (학생이 "0이 버그" 로 오해 안 하도록)
- **🔬 5G NR PUSCH 페이지 (`pages/3_5G_NR_PUSCH.py`)** — 표준 한 사이클
  - `src/phy/pusch.py` 새 모듈: `simulate_pusch(ebno_db, channel, mcs_index, batch_size)`
  - MCS preset 7개 (MCS 0 QPSK R≈0.12 ~ MCS 27 64QAM R≈0.89)
  - 채널 3종: AWGN · CDL-A (LOS) · CDL-C (urban NLOS), antenna array 자동 구성
  - Resource Grid 탭: DMRS pilot 위치 · 수신 |y| · (CDL) 채널 |H| 3-panel heatmap
  - BER vs Eb/N0 sweep (현재 채널 굵게, 수직 점선 = 현재 Eb/N0)
- **공유 UI 스타일 모듈 (`app/_ui.py`)**
  - `apply_style()` — 한 번 주입되는 글로벌 CSS (테마 비의존 `currentColor` 기반)
  - `hero(crumb, title, subtitle)` — 그라데이션 배너 컴포넌트
  - `pill(text, kind)` — 컨텍스트 태그 (info/accent/warn/good)
  - Wong colorblind-safe 팔레트 (`PALETTE`)

### 개선됨 0.2.0

- 모든 페이지에 `apply_style()` + `hero(...)` 적용 — 일관된 시각 정체성
- Pill 배지의 텍스트 색상이 라이트/다크 테마 모두에서 가독성 유지 (`prefers-color-scheme` 미디어 쿼리)
- Metric 라벨/카드 배경에 `color-mix(in srgb, currentColor X%, transparent)` 적용 — 모든 테마에서 또렷이
- 탭 간격 4px → 28px 로 확장, 활성 인디케이터 3px
- 모든 페이지의 사이드바 컨트롤을 **본문 상단의 `🎛️ 컨트롤` 카드** 로 이전 (Link Level, PUSCH, Ray Tracing, Home env info) — 사이드바는 페이지 네비게이션 전용
- Link Level 페이지 페이지 번호 재배치 — Link Level 다음에 PUSCH 가 오도록 (slides Part E 와 일치)

### 변경됨 0.2.0

- 페이지 번호 재정렬 (PUSCH/Step by Step/Channel Models 신설로 인해 여러 차례):
  - Visualization: `2_` → `4_/5_`
  - Ray Tracing: `3_` → `5_/6_`
  - Blender Gallery: `4_` → `7_/8_`
  - Beyond: `5_` → `8_/9_`

### 수정됨 0.2.0

- `test_app_*` 테스트의 페이지 경로 string 업데이트 (페이지 번호 재정렬 반영)
- `test_app_home`, `test_app_link_level`, `test_app_beyond` 의 title 검사를 `at.markdown` 까지 스캔하도록 수정 (커스텀 `hero` 컴포넌트가 `st.title` 을 대체)

## 0.1.0 - 2026-04-28

### 추가됨 0.1.0

- **세션 2 — Link-Level 시뮬레이션 (`pages/1_Link_Level.py`)**
  - `simulate_link(modulation, ebno_db, num_bits, channel)` — Mapper → Channel → Demapper 체인
  - 변조 3종: QPSK (2 bit/sym) · 16QAM (4) · 64QAM (6)
  - 채널 2종: AWGN · Rayleigh-flat (`FlatFadingChannel` + ZF 등화)
  - Constellation + 메트릭 + BER vs Eb/N0 sweep 탭
  - `inspect.getsource` 로 페이지 안에서 자기 소스코드 노출
- **세션 3 — Visualization (`pages/2_Visualization.py`)**
  - Eye diagram (Raised-cosine BPSK, SNR / roll-off α / sps / symbols 슬라이더)
  - Channel impulse response → 주파수 응답 (CIR stem + |H(f)| + ∠H(f) 3-panel)
  - Publication-grade matplotlib 스타일 비교 (`src/viz/style.py::publication_style()`)
- **세션 4 — Ray Tracing (`pages/3_Ray_Tracing.py`)**
  - Multi-Tx / multi-Rx 시나리오 (동적 add/remove, 위치 슬라이더)
  - `trace_paths`, `compute_coverage`, `extract_scene_geometry` 캐싱
  - 3D Paths · Coverage Map · CIR · Animation 4개 탭
  - Click-to-move: coverage 셀 클릭 → 선택 단말 위치 자동 갱신
  - Trajectory animation (이동 시나리오, 프레임별 path 재계산)
- **세션 5 — Blender Gallery (`pages/4_Blender_Gallery.py`)**
  - `assets/blender_renders/` 자동 스캔 → 갤러리 그리드
  - export → Blender import 워크플로 코드 expander
- **세션 6 — Beyond (`pages/5_Beyond.py`)**
  - AI/ML 통합 사례 · 클라우드 분산 · Q&A 자료 (콘텐츠 위주)
- **Docker 컨테이너 + CUDA 12.6 환경**
  - PyTorch CUDA wheels + Sionna 2.x + Sionna RT + Streamlit
  - `docker/Dockerfile`, `docker/docker-compose.yml` (포트 8501 publish, GPU 예약)
- **Makefile 워크플로** (원격 GPU 머신 `ou` SSH 기반)
  - `make sync` (rsync 로컬 → ou)
  - `make build / up / down / restart / logs / ps / ssh / port`
  - `make smoke / test` (컨테이너 안에서 pytest)
- **`src/phy/`** — `chains.py` (link-level chain), `channels.py` (AWGN/Rayleigh registry), `ber.py` (sweep helper)
- **`src/rt/`** — `scenes.py` (path tracing), `coverage.py` (RadioMapSolver wrapper), `geometry.py` (mesh extraction), `traffic.py` (vehicle scatter), `trajectory.py` (animation), `blender_export.py` (Blender 데이터 export), `click.py` (UI 인터랙션)
- **`src/viz/`** — `eye_diagram.py`, `channel_response.py`, `style.py` (Wong palette + rcParams)
- **테스트 슈트** (`tests/`) — pytest, `gpu` 마커로 CUDA 의존 테스트 분리, AppTest 기반 페이지 스모크 테스트
- **다국어 (한국어/영어)** — 페이지 본문은 한국어, 코드 주석/메시지는 영어 기조

### 기술 사항 0.1.0

- Python 3.11+, PyTorch CUDA 12.x, Sionna 2.x
- iOS/Android 지원 안 함 (Streamlit 웹 앱)
- 원격 GPU 머신 (RTX 3090, sm_86) 필요 — 로컬 CPU 컨테이너로도 일부 페이지 동작
