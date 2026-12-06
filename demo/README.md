# 웹 데모 (demo/)

블랙박스 사고 영상을 업로드하면 사고 유형 후보, 기본과실, 내 과실, 상황 설명을 보여 주는 웹 데모입니다.

```
영상 업로드 (Streamlit, WebDemo_1.py)
  → 백엔드 (FastAPI, api_server.py)
      → M2 영상 모델: 사고 유형 확률, 시점(1인칭/3인칭)
      → M3 상황 추출: 충돌 시점, 촬영 차량 A/B, 상황 속성
  → 결과 화면: 상위 3개 유형 · 기본과실 · 내 과실 · 상황 · 근거
```

## 파일

| 파일            | 역할 |
| --- | --- |
| `api_server.py` | 백엔드. 서버 시작 때 M2·M3를 한 번 불러오고, 업로드된 영상을 분석 |
| `WebDemo_1.py`  | 화면. 영상 업로드, 결과 표시, 브라우저 재생용 H.264 변환 |
| `sample/`       | 예시 영상과 미리 계산한 결과 (AI Hub 데이터라 저장소에 올리지 않음) |

## 준비

### 1. 패키지 설치

P-Project 폴더에서 실행합니다. Windows에서는 먼저 인코딩을 설정해야 설치 오류가 나지 않습니다.

```powershell
$env:PYTHONUTF8=1          # PowerShell
# set PYTHONUTF8=1         # cmd
pip install -r data_eval/requirements.txt
pip install -r data_eval/requirements-train.txt   # M2 (PyTorch는 파일 안 안내대로 따로 설치)
pip install -r situation/requirements.txt         # M3
pip install fastapi uvicorn python-multipart streamlit requests imageio-ffmpeg
```

### 2. 모델 파일

학습된 가중치는 저장소에 없으므로 공유 드라이브에서 받아 아래 위치에 둡니다.

```
P-Project/
├─ m2_videomae/runs/m2_ep20_seed2/
│   ├─ best.pt
│   └─ config.json
├─ situation/runs/F1/weights/best.pt
├─ situation/models/
│   ├─ picker.txt / picker.json
│   ├─ viewpoint.txt / viewpoint.json
│   ├─ ego.txt / ego.json
│   └─ attr_my_signal, attr_my_entry, attr_other_direction, attr_my_progress (.txt / .json)
└─ data_eval/type_table.csv
```

첫 실행 때 VideoMAE 기본 모델을 Hugging Face에서 내려받습니다. `HF_TOKEN` 경고는 무시해도 됩니다.

## 실행

터미널 두 개를 열고, 둘 다 P-Project 폴더에서 실행합니다.

```powershell
# 터미널 1: 백엔드
uvicorn demo.api_server:app --port 8000

# 터미널 2: 화면
streamlit run demo/WebDemo_1.py
```

- 백엔드 상태: http://localhost:8000/health
  - `"mode": "model"`이면 모델로 직접 분석합니다.
  - 모델 파일이 없으면 `"mode": "sample"`로 켜지고, `sample/explain_sample.jsonl`의 미리 계산한 결과만 보여 줍니다. 원인은 `load_errors`에 표시됩니다.
- 화면: http://localhost:8501

## 업로드 조건

| 항목 | 기준 |
| --- | --- |
| 형식 | mp4, avi, mov |
| 크기 | 200MB 이하 |
| 길이 | 3초 미만은 분석하지 않음 |
| 긴 영상 | 12초보다 길면 사고 시점을 입력받아 앞뒤 5초(10초)만 분석 |

업로드된 영상은 분석이 끝나면 바로 삭제됩니다.

## 주요 설정 (`api_server.py`)

| 이름 | 값 | 뜻 |
| --- | --- | --- |
| `M2_SEED` | 2 | M2 가중치 (`runs/m2_ep20_seed2`) |
| `LOW_CONF` | 0.3 | 1위 유형 확률이 이보다 낮으면 '확신 낮음' 표시 |
| `TEMPERATURE` | None | 유형 확률 보정 온도 (현재 미적용) |
| `CLIP_S` / `LONG_VIDEO_S` / `SHORT_VIDEO_S` | 10 / 12 / 3초 | 분석 구간 · 자르기 기준 · 최소 길이 |

## API

| 메서드 | 경로 | 설명 |
| --- | --- | --- |
| GET | `/health` | 서버 상태, 모델 로드 여부, 오류 |
| GET | `/samples` | 미리 계산된 예시 영상 목록 |
| GET | `/results/{video_name}` | 예시 영상의 미리 계산된 결과 |
| POST | `/analyze` | 영상 파일(`video`)과 선택 입력 `center_s`(사고 시점, 초)로 분석. 12초보다 긴데 `center_s`가 없으면 422 `need_center` |

## 현재 상태

- 시점(1인칭/3인칭)은 M2 시점 헤드로 정하고, 유형 순위는 M2 확률을 그대로 씁니다 (`situation/full_pipeline.py`와 같은 흐름).
- 3인칭 영상은 내 과실 없이 A:B 기본과실만 보여 줍니다.
- 근거 설명(M4·M5)은 아직 연결 전이라 예시 문장으로 표시됩니다.

## 데이터 출처

이 결과물은 한국지능정보사회진흥원의 AI Hub 교통사고 영상 데이터를 활용하였습니다.
