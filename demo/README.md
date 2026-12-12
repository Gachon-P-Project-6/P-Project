# 웹 데모 (demo/)

블랙박스 사고 영상과 간단한 사고 상황 입력으로 사고 유형, 기본과실, 내 과실, 인정기준 근거를 보여 주는 웹 데모입니다.

```
영상 + 사고 상황 질문 입력 (Streamlit, WebDemo_1.py)
  → 백엔드 (FastAPI, api_server.py)
      → M2 영상 모델: 사고 유형 확률, 시점(1인칭/3인칭)
      → M3 상황 추출: 충돌 시점, 상황 속성
      → 사용자 답 반영 (situation/full_pipeline.py apply_answers): 내 차 A/B, 보정 확률, 2안
      → M4·M5 RAG (main.py, RAG/): 상황으로 인정기준 검색 → LLM 근거 설명
  → 결과 화면: 가장 가능성 높은 판단(1안) · 2안 · 근거 · 상황 · 타임라인
  → 정보가 부족하면 질문을 더 하고, 답만 다시 보내 판단 (영상 재분석 없음)
```

## 파일

| 파일            | 역할 |
| --- | --- |
| `api_server.py` | 백엔드. 서버 시작 때 M2·M3·RAG를 한 번 불러오고, 업로드된 영상을 분석. 분석 결과를 잠깐 보관해 답만 바뀌면 다시 판단 |
| `WebDemo_1.py`  | 화면. 영상과 상황 질문 입력, 결과 표시, 되묻기, 브라우저 재생용 H.264 변환 |
| `sample/`       | 예시 영상과 미리 계산한 결과 (AI Hub 데이터라 저장소에 올리지 않음) |

데모는 `situation/`(M3, `user_side.py`, `full_pipeline.py`), `m2_videomae/`(M2), `main.py`와 `RAG/`(근거 설명) 코드를 함께 씁니다.

## 준비

### 1. 패키지 설치

P-Project 폴더에서 실행합니다. Windows에서는 먼저 인코딩을 설정해야 설치 오류가 나지 않습니다.

```powershell
$env:PYTHONUTF8=1          # PowerShell
# set PYTHONUTF8=1         # cmd
pip install -r data_eval/requirements.txt
pip install -r data_eval/requirements-train.txt   # M2 (PyTorch는 파일 안 안내대로 따로 설치)
pip install -r situation/requirements.txt         # M3
pip install langchain-community langchain-openai langchain-text-splitters faiss-cpu sentence-transformers python-dotenv filelock   # RAG
pip install fastapi uvicorn python-multipart streamlit requests imageio-ffmpeg
```

### 2. 모델 파일과 설정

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
├─ RAG/.env                  ← OPENAI_API_KEY=... (팀원에게 따로 받음, 저장소에 올리지 않음)
└─ data_eval/type_table.csv
```

첫 실행 때 VideoMAE 기본 모델과 임베딩 모델(bge-m3, 약 2GB)을 Hugging Face에서 내려받습니다. `HF_TOKEN` 경고는 무시해도 됩니다.
처음 한 번 인정기준 청크를 임베딩해 `RAG/.cache/vlm/`에 인덱스를 저장합니다. 노트북 CPU에서 25분 정도 걸렸고, 다음부터는 저장된 인덱스를 씁니다.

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
  - `"rag_loaded": true`면 근거 설명, `"user_input": true`면 상황 입력과 되묻기가 동작합니다.
  - 모델 파일이 없으면 `"mode": "sample"`로 켜지고, `sample/explain_sample.jsonl`의 미리 계산한 결과만 보여 줍니다. 원인은 `load_errors`에 표시됩니다.
- 화면: http://localhost:8501
- 외부에서 접속하려면 세 번째 터미널에서 `cloudflared tunnel --url http://localhost:8501`을 실행하고 나온 주소를 공유합니다. 분석은 한 번에 한 영상씩 처리됩니다.

## 화면 흐름

1. **입력**: 영상과 함께 질문 2개(내 차 진행, 상대 차가 온 쪽)를 받고, 나머지 3개(길 넓이, 진입 순서, 신호)는 선택으로 받습니다. 질문은 `situation/user_side.py`의 `QUESTIONS`입니다.
2. **결과**: 가장 가능성 높은 판단(1안)과, 과실이 다른 2안이 있으면 "상황에 따라 바뀔 수 있어요"로 함께 보여 줍니다. 1위 확률이 낮으면 2안 대신 과실 범위를 보여 줍니다.
3. **되묻기**: 답으로 내 차 A/B가 갈리지 않거나 근거 판단이 보류되면, 더 필요한 질문을 보여 주고 답만 다시 보내 판단합니다. 내 차를 유형 설명 두 줄 중에서 직접 고를 수도 있습니다.
4. **분석 불가 구분**: 충돌 순간을 찾지 못하면 분석 불가, 충돌 확신도가 낮으면 "영상 확인 필요"로 따로 안내합니다.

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
| `LOW_CONF` | 0.3 | 1위 유형 확률(보정 전)이 이보다 낮으면 '확신 낮음' 표시 |
| `TEMPERATURE` | None | 추가 보정 온도. 화면 확률은 `full_pipeline.add_calibrated`의 보정 확률(온도 1.34)을 씀 |
| `UNCLEAR_COLLISION` | 0.5 | 충돌 확신도가 이보다 낮으면 '영상 확인 필요' 안내 |
| `KEEP_RESULTS` | 30 | 다시 판단용으로 보관하는 분석 결과 수 |
| `CLIP_S` / `LONG_VIDEO_S` / `SHORT_VIDEO_S` | 10 / 12 / 3초 | 분석 구간 · 자르기 기준 · 최소 길이 |

## API

| 메서드 | 경로 | 설명 |
| --- | --- | --- |
| GET | `/health` | 서버 상태, 모델·RAG·사용자 입력 기능 로드 여부, 오류 |
| GET | `/questions` | 화면용 상황 질문과 보기 |
| GET | `/samples` | 미리 계산된 예시 영상 목록 |
| GET | `/results/{video_name}` | 예시 영상의 미리 계산된 결과 |
| POST | `/analyze` | 영상 파일(`video`), 선택 입력 `center_s`(사고 시점, 초), `answers`(상황 답 JSON)로 분석. 12초보다 긴데 `center_s`가 없으면 422 `need_center` |
| POST | `/answer` | `{"analysis_id", "answers", "side"}`로 영상 재분석 없이 다시 판단. `side`는 사용자가 직접 고른 내 차(A/B, 선택) |

## 현재 상태

- 시점(1인칭/3인칭)은 M2 시점 헤드로 정하고, 유형 순위는 M2 확률을 그대로 씁니다 (`situation/full_pipeline.py`와 같은 흐름).
- 내 차 A/B는 사용자 답으로 정하고(`user_side.py`), 답으로 갈리지 않으면 M3 판정을 씁니다.
- 3인칭 영상은 내 과실 없이 A:B 기본과실만 보여 줍니다.
- 근거 설명은 상황(사용자 답 포함)으로 인정기준을 검색해 LLM이 만듭니다. 1위 유형의 기본과실과 다를 수 있어 화면에 안내합니다.

## 데이터 출처

이 결과물은 한국지능정보사회진흥원의 AI Hub 교통사고 영상 데이터를 활용하였습니다.
