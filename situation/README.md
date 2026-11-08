# M3 상황 추출 (situation)

블랙박스 영상에서 차량, 신호등, 횡단보도 등을 찾아 추적하고, 사고 상황(내 차 신호, 진입 순서, 상대 차 방향, 내 차 진행 방향, 충돌 시점)을 뽑는 부분입니다.
뽑은 상황은 영상 모델(M2)의 유형 점수를 보정하는 데 쓰고, 데모 화면의 타임라인에도 표시합니다.

## 하는 일

1. **탐지와 추적**: YOLOv8s를 AI Hub 프레임 라벨로 추가 학습하고 ByteTrack으로 추적합니다. 영상은 5fps로 읽습니다.
   학습 영상을 반으로 나눠 모델 두 개를 만들고, 학습 영상은 그 영상을 학습하지 않은 쪽 모델로 탐지합니다. 개발·테스트 영상은 첫 번째 모델로 탐지합니다.
2. **규칙 특징**: 신호등 색, 횡단보도를 지나간 시점, 상대 차가 처음 보인 위치와 속도, 광류로 본 내 차 회전, 충돌 시점
3. **속성 확률**: 위 특징으로 LightGBM을 학습해 내 차 신호, 진입 순서, 상대 차 방향, 내 차 진행 방향의 확률을 냅니다. 단서가 부족하면 `unknown`으로 둡니다.

1인칭 영상만 다룹니다. 3인칭(CCTV 등)은 모든 속성이 `unknown`입니다.

**촬영 차량은 A일 수도, B일 수도 있습니다.** 프레임 라벨에서 화면에 박스가 있는 쪽이 상대 차라서, 없는 쪽을 촬영 차량으로 봅니다 (`party.py`).
학습 세트 1인칭 중 촬영 차량이 A인 영상이 1,938개, B인 영상이 1,464개입니다. 그래서 속성은 A/B가 아니라 '내 차' 기준으로 예측합니다.
광류로 확인한 결과도 같습니다: 이 기준으로 정답을 만들면 좌회전 영상의 회전량 중앙값이 +7.5, 우회전이 −13.4인데, '촬영 차량 = 항상 B'로 만들면 +0.2, −0.7로 구분이 안 됩니다.

## 출력

| 파일 | 내용 |
|---|---|
| `det.jsonl` | 영상별 탐지 결과 (박스, 종류, 점수, 추적 ID) |
| `situation.json` | 영상별 상황 (속성 확률, 충돌 시점, 상대 차). `out/situation_{train,dev}.jsonl`에 영상 1개당 1줄 |

형식은 팀 설계 문서 기준이고, 속성 값 이름은 1차 점검(11/8)에서 확정합니다.

## 준비

```
pip install -r ../data_eval/requirements.txt -r requirements.txt
```

- PyTorch는 GPU에 맞는 CUDA 버전으로 따로 설치합니다. 최신 GPU는 CUDA 12.8 이상용(`cu128`)이 필요합니다.
- `data_eval/labels.csv`, `data_eval/situation_labels.csv`가 있어야 합니다 (data_eval README 참고).
- 원본 영상(mp4)이 필요합니다. 프레임 공유본(세로 224px)은 신호등을 구분하기에 해상도가 낮습니다.

## 실행 순서

P-Project 폴더에서 실행합니다. 원천 영상 zip은 `데이터/095.교통사고 영상 데이터/01.데이터/1.Training/` 아래에 둡니다.

| 순서 | 명령 | 하는 일 |
|---|---|---|
| 1 | `python situation/attributes.py` | 유형별 속성표, 그룹 대칭 검사 |
| 2 | `python situation/make_folds.py` | 학습 영상을 F1/F2로 나눔 |
| 3 | `python situation/check_frames.py` | 영상 점검, 라벨 프레임 번호와 mp4 프레임 번호가 맞는지 확인 |
| 4 | `python situation/detect.py --split dev --limit 10` | 사전학습 YOLO로 탐지·추적, 처리 시간 측정 |
| 5 | `python situation/make_yolo_data.py` | YOLO 학습 이미지와 라벨 (영상당 10장) |
| 6 | `python situation/train_yolo.py --fold F1` 그리고 `--fold F2` | 겹마다 추가 학습 (각각 몇 시간) |
| 7 | `python situation/detect.py --split train --fold F2 --weights situation/runs/F1/weights/best.pt --fold-of-model F1` | 교차 탐지 (F1 영상은 F2 모델로 같은 방식, 개발 영상은 F1 모델) |
| 8 | `python situation/party.py` | 프레임 라벨에서 상대 차 박스와 촬영 차량(A/B) 찾기 |
| 9 | `python situation/flow.py` | 배경 광류 (내 차 회전·속도) |
| 10 | `python situation/features.py` | 규칙 특징, 충돌 시각, 상대 트랙 고르기 |
| 11 | `python situation/train_attrs.py` | 속성 4개 LightGBM, 개발 세트 채점, situation.json |

테스트 영상은 스크립트에서 기본으로 막혀 있습니다 (2차 점검 이후 테스트 채점 때만 사용).

**분할 버전:** 5~7단계(YOLO 학습 데이터, F1/F2 학습, 교차 탐지)는 분할 v1으로 했고, 8단계부터는 v2(`data_eval/splits/v2`, 중복 정리본)를 씁니다 (`common.SPLIT_VERSION`).
v2 학습·개발 영상은 모두 v1 학습·개발 안에 있어서, 어느 영상이든 그 영상을 학습하지 않은 YOLO의 탐지 결과가 이미 있습니다. 그래서 다시 탐지하지 않아도 됩니다.

## 일정

11/3 ~ 11/23. 11/22 전에 M2와 합쳐서 개발 세트 결과를 확인합니다.
