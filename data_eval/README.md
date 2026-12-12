# M1 데이터·평가 (data_eval)

AI Hub 교통사고 영상(차대차 교차로 4종, 5,324건)의 **라벨 정리, 데이터 분할, 프레임 추출, 공통 데이터 로더, 평가·통계** 코드입니다.
모든 모델(B0~B5, 제안 방법)이 같은 데이터, 같은 번호, 같은 채점 기준을 쓰도록 하는 것이 목적입니다.

> 진행 상황, 할 일, 결정사항은 노션에 정리합니다: **<노션 링크>**

## 꼭 지켜야 할 것 (전원)

1. **데이터 분할은 `splits/v2`만 씁니다.** train 3,797 / dev 450 / test 645건입니다. v1에는 같은 장면이 이름만 바뀌어 여러 번 들어간 영상이 있어 테스트 73건이 학습 쪽에 사본을 갖고 있었습니다(점수가 부풀 수 있음). v2는 이 중복을 정리했습니다. 코드 기본값은 모두 v2입니다(`dataset.SPLIT_VERSION`). 모델과 설정은 dev로 고르고, **test는 모든 설정을 확정한 뒤 마지막에 한 번만** 평가합니다.
2. **유형·요소 번호는 `label_space.json`을 따릅니다.** 각자 번호를 새로 매기면 결과를 서로 비교할 수 없습니다. `dataset.py`의 `LabelSpace.load()`로 불러옵니다.
3. **VideoMAE를 불러온 뒤에는 `fix_videomae_qv_bias()`를 반드시 호출합니다.** transformers 5.x에서는 사전학습 어텐션 bias(q_bias, v_bias)가 자동으로 들어가지 않아서, 그대로 쓰면 성능이 떨어집니다.
   ```python
   from transformers import VideoMAEForVideoClassification
   from videomae_utils import fix_videomae_qv_bias
   ckpt = "MCG-NJU/videomae-base-finetuned-kinetics"
   model = VideoMAEForVideoClassification.from_pretrained(ckpt, num_labels=..., ignore_mismatched_sizes=True)
   fix_videomae_qv_bias(model, ckpt)   # "12/12개 층" 이 나오면 정상
   ```
4. **예측 결과는 `PREDICTION_FORMAT.md` 형식의 CSV로 내고 `evaluate.py`로 채점합니다.** 파일 이름은 `predictions/<방법이름>_<split>_seed<번호>.csv`입니다 (예: `proposed_dev_seed1.csv`). 만든 예측 파일은 **구글 드라이브의 `predictions` 폴더**에 올려 주세요. M1이 모아서 같은 기준으로 채점·통계를 냅니다.
5. **AI Hub 데이터와 거기서 나온 파일(영상, 프레임, labels.csv)은 GitHub에 올리지 않습니다.** 재배포 금지입니다. 팀 공유 드라이브로만 주고받습니다.

## 역할별로 쓸 파일

| 누가 | 파일 | 용도 |
|---|---|---|
| M2 (모델) | `train_template.py` | **학습 틀.** 데이터 → VideoMAE(bias 보정 포함) → 예측 파일까지 연결돼 있음. 모델 부분(`build_model`, `forward`, `compute_loss`)만 바꾸면 됨. 그대로 돌리면 B4 기준선 |
| | `dataset.py` | 공통 데이터 로더. `ClipDataset`이 영상마다 `(16, 3, 224, 224)` 프레임과 정답(유형, 4개 요소, 과실비율)을 줍니다 |
| | `videomae_utils.py` | VideoMAE bias 보정 (위 3번) |
| | `b3_official/` | B3(요소별 분류) 공식 기준선. 학습·조합 방법은 `b3_official/README_B3.md` |
| | `dataset.py`의 `write_predictions()` | 모델 확률을 예측 CSV 형식으로 저장 |
| M3 (상황 판단·RAG) | `ClipDataset(..., with_situation=True)` | 신호 색(`my_signal`)·진입 순서(`first_entry`) 정답 포함 |
| | `evaluate_situation.py` | 신호·진입 순서 정확도. 기준값("항상 내가 먼저" 등)과 같이 보고합니다 |
| M1 | `calibrate.py` | 확신도 보정(온도 보정). 개발 세트로 온도 T를 정하고(5겹 교차검증으로 성적 계산), 테스트에는 같은 T를 적용. 1위 답은 그대로, ECE만 줄어듦. M2 개발 세트: ECE 15.5% → 10.7% |
| M1 | `make_rag_cases.py` | 판단 기준표·근거 설명(RAG) 시험용 묶음. 통합 결과 JSON(explain)과 정답(유형, A/B 과실, 내 차, 내 과실, 신호·진입 순서)을 영상마다 한 줄로 → `rag_cases/rag_cases_<split>.jsonl` (드라이브로만 공유). 프롬프트는 dev로만 고치고 test는 마지막에 한 번 |
| 전원 | `run_all_eval.py` | **한 번에 채점.** `predictions/`의 파일을 형식 검사 → 채점 → 종합표 → 통계 검정까지. 올리기 전에 `--check-only`로 형식만 확인 가능 |
| | `evaluate.py` | 예측 CSV 하나를 채점합니다. Top-1/3, 과실 MAE, 야간·희소 유형 등 부분집합 결과 |
| | `stats.py` | 여러 시드 평균, 신뢰구간, 방법 간 유의성 검정 (McNemar, Holm 보정) |
| | `summarize.py` | 보고서용 표 4개 (주요 지표, 부분집합, ablation, 계획서 목표 대비) |
| M1 | `dedup_check.py` | 프레임을 비교해 중복 영상 찾기 (계획서 '중복 의심 22건' 확인) |
| | `baseline_b0.py` | B0 기준선 (최빈 유형, 상수 30%) |

## 빠른 시작

**1) 설치**
```
pip install -r requirements.txt
pip install -r requirements-train.txt      # 학습할 때만. PyTorch는 requirements-train.txt 안의 안내대로 따로 설치
```

**2) GitHub에 없는 파일을 공유 드라이브에서 받아 이 폴더에 넣기**
```
data_eval/
├── labels.csv               ← 공유 드라이브
├── situation_labels.csv     ← 공유 드라이브 (M3만)
└── frames/                  ← 공유 드라이브 (약 2GB, 영상 폴더 5,324개 + video_info.csv 등)
```
AI Hub 데이터를 직접 받은 경우에는 `build_labels.py` → `extract_frames.py` 순서로 직접 만들 수도 있습니다 (아래 상세 설명 참고).

**3) 데이터 로더 확인**
```python
from torch.utils.data import DataLoader
from dataset import LabelSpace, ClipDataset

ls = LabelSpace.load()                        # label_space.json
train = ClipDataset("train", ls, train_aug=True)
x = next(iter(DataLoader(train, batch_size=4)))
print(x["pixel_values"].shape, x["type"])     # torch.Size([4, 16, 3, 224, 224]) tensor([...])
```
정답이 없는 항목은 `-100`(IGNORE)이므로 `CrossEntropyLoss(ignore_index=-100)`을 씁니다.

**4) 예측 저장과 채점**
```python
from dataset import write_predictions
write_predictions("predictions/proposed_dev_seed1.csv", video_names, type_probs, ls)   # type_probs: (N, 97) 확률
```
```
python run_all_eval.py --split dev --check-only      # 형식만 확인 (드라이브에 올리기 전에)
python run_all_eval.py --split dev                   # 형식 검사 + 채점 + 종합표 + 통계 검정 한 번에
```

## GitHub에 없는 것

| 파일 | 이유 | 받는 곳 |
|---|---|---|
| 영상, `frames/` | AI Hub 재배포 금지, 용량 큼 | 팀 공유 드라이브 |
| `labels.csv`, `situation_labels.csv` | AI Hub 라벨에서 나온 파일 | 팀 공유 드라이브 |
| `manual_review/` 정답·평가자 엑셀·영상 | 평가자에게 정답이 보이면 안 됨 | M1이 평가자에게 따로 전달 |
| `predictions/` (모델 예측 파일) | 산출물 (팀 규칙: 코드만 올림) | 팀 공유 드라이브 `predictions` 폴더에 올리기 |
| `runs/`, `results/`, `figures/`, `*.pt` | 산출물 (팀 규칙: 코드만 올림) | 팀 공유 드라이브 |

`splits/v1`·`splits/v2`, `label_space.json`, `type_table.csv`는 영상 ID와 번호표만 담은 작은 공통 설정 파일이라 함께 올립니다.

## 문의

M1 데이터·평가 담당에게 물어봐 주세요. 데이터나 번호표가 바뀌면 `splits/v2`처럼 새 버전으로 만들고 노션에 공지합니다 (기존 v1은 고치지 않습니다).

---
---

# 상세 설명

아래는 각 단계의 실행 방법, 결과 숫자, 확인한 내용입니다.

# 라벨 표 (build_labels.py)

## 파일

| 파일 | 내용 | GitHub |
|---|---|---|
| `build_labels.py` | 라벨 JSON(zip)을 읽어 라벨 표를 만들고 검사·통계를 출력하는 코드 | 올림 |
| `type_table.csv` | 데이터 설명서 '대표도면'의 사고유형 0~433별 과실비율 A/B 표 | 올림 |
| `labels.csv` | 차대차 교차로 4종, 영상 5,324건의 라벨 표 (영상 1개 = 1행) | **올리지 않음** (AI Hub 데이터) |

## 실행

```
python build_labels.py --data "<라벨데이터 폴더>\095.교통사고 영상 데이터\01.데이터"
```

파이썬 표준 라이브러리만 사용하며 zip을 풀지 않고 바로 읽습니다.

## labels.csv 주요 열

- `split_source`: `train`(AI Hub 학습 세트) / `test`(AI Hub 검증 세트 = 본 과제 테스트). 개발 세트 분리는 다음 단계에서 한다.
- `rate_A`: 사고객체 A의 과실비율. 1인칭 영상의 촬영 차량은 설명서상 B지만 실제로는 **A인 영상이 절반이 넘는다**(프레임 라벨 기준 A 2,411 / B 1,874 / 판정 불가 238). 영상마다 어느 쪽인지는 `ego_sides.csv` 참고. '내 과실'을 화면에 보여 줄 때 주의.
- `table_rate_A`: 유형표의 기본과실 A.
- `schema`: 원래 JSON 형식 (`rate_single`, `rateAB`, `rateAB+accident_type`).
- `flags`: `rate_mismatch`(과실비율이 유형표와 다름, 24건), `cctv`(CCTV 영상, 36건).

## 계획서 숫자 재현 결과

| 항목 | 계획서 | 재현 |
|---|---|---|
| 과실비율 = 기본과실 | 99.6% | 99.55% |
| 4개 요소 조합으로 유형 결정 | 99.7% | 99.70% |
| 유형 수 | 98개 (정리 후 97개) | 98개 (불일치 제외 후 97개) |
| 학습 데이터 조합 수 | 114개 | 116개 (정의 확인 필요) |
| B0 최빈 유형 정확도 | 6.5% | 6.51% (v1) → 7.8% (v2, 최빈 유형이 바뀜) |
| B0 상수 30% MAE / 정확 일치 | 22.7%p / 21.6% | 22.68%p / 21.55% |
| 희소 유형 비율 | 13.6% (88건) | 13.6% (88건, v1) → 16.0% (103건, v2) |
| 테스트 5건 이상 유형 | 37개 | 37개 |

| 헷갈리는 유형 비율 (테스트) | 37% (239건) | 38.1% (246건) |
| 헷갈리는 유형 상한 | 88.4% | 88.1% (학습 최빈값 기준 87.1%) |

헷갈리는 유형은 `confusable_groups.py`의 v2 정의로 확정했다. 차이(7건)는 집계 시점의 라벨 정리 차이로 본다. 중복 의심 22건은 `dedup_check.py`로 프레임을 비교해 확인한다.

## 참고

- `type_table.csv`의 글자 열(장소·특징·진행방향)은 PDF에서 줄바꿈된 칸이 잘려 있을 수 있다. 과실비율 숫자 열은 정확하다.

---

# 데이터 분할 (split v2, 중복 정리 / v1은 기록용)

**v2를 쓴다.** v2는 v1과 같은 규칙에 중복 처리를 더했다 (`make_split.py --dup results/duplicates.csv`, `dedup_check.py` 결과 사용).

| 세트 | v1 | v2 | 바뀐 점 |
|---|---|---|---|
| train | 4,210 | 3,797 | 테스트 사본 85, 라벨이 서로 다른 같은 장면 묶음 183, 같은 장면 추가 사본 145를 뺌 |
| dev | 450 | 450 | 묶음 단위로 다시 뽑아 학습과 같은 장면이 없음 |
| test | 645 | 645 | 그대로 (AI Hub 검증 세트) |
| excluded | 19 | 432 | 제외 사유는 `excluded.csv`의 `exclude_reason` |

- 중복 검사: 영상마다 프레임 4장을 16x16 밝기 패턴으로 비교. 중복 묶음 287개, 사본 344개. 무작위 16쌍을 눈으로 확인해 모두 실제 중복이었다.
- v1에서는 테스트 73건(11%), 개발 42건이 학습 쪽에 같은 장면을 갖고 있었다. v2는 세트 사이 중복이 0이다.
- 같은 장면인데 사고 유형 라벨이 다른 묶음이 110개 있었다. 어느 라벨이 맞는지 알 수 없어 학습에서 뺐다. 테스트 안의 이런 영상은 그대로 둔다(공식 정답).
- 유형 번호표(`label_space.json`, 97개)는 v1 기준 그대로 쓴다. v2 학습 세트에서는 122번 유형(원래 1건)이 빠졌지만 번호는 바꾸지 않는다.

## (기록) v1

## 실행

```
python make_split.py --labels labels.csv --out splits/v1 --seed 42 --dev-size 450
```

## 결과

| 세트 | 건수 | 설명 |
|---|---|---|
| train | 4,210 | AI Hub 학습 세트 − 제외 19건 − 개발 450건 |
| dev | 450 | AI Hub 학습 세트에서 사고 유형별 층화 추출 (학습 10건 미만 유형은 넣지 않음) |
| test | 645 | AI Hub 검증 세트 전체. 고정, 모델 선택에 사용 금지 |
| excluded | 19 | 학습 세트 중 과실비율이 유형표와 다른 영상 |

- 장소 비율과 1인칭 비율(약 85%)은 세 세트가 비슷하다.
- CCTV 영상은 제외하지 않았다(train 26, dev 4, test 6). `labels.csv`의 `flags`로 부분집합 분석에 쓴다.
- `splits/v1/*.csv`는 영상 ID만 담고 있어 GitHub에 올려도 된다.

## 라벨 검사에서 확인한 것

- 과실비율 불일치 24건 중 **16건이 사고 유형 0번**이다. 0번 유형의 영상은 과실비율이 20~70으로 제각각이라(유형표 기본과실 80), 유형이 입력되지 않은 기본값으로 보인다. 나머지 8건은 과실비율이 0으로 입력된 영상이다.
- 계획서의 '라벨 정리 후 97개 유형'은 0번 유형을 뺀 것과 같다.
- **테스트에도 0번 유형 4건과 과실비율 0 입력 1건이 있다.** 계획서대로 테스트 645건은 그대로 두되, 최종 결과에는 이 5건을 뺀 640건 기준 점수도 함께 보고한다.

---

# 영상 점검 + 프레임 추출

## 준비 (처음 한 번)

```
pip install opencv-python numpy
```

## 실행

zip은 풀지 않아도 된다. 먼저 zip마다 5개씩만 시험한다.

```
python extract_frames.py --data "<원천데이터 폴더>\095.교통사고 영상 데이터\01.데이터" --labels labels.csv --out frames --limit 5
```

문제없으면 `--limit 5`를 빼고 전체를 돌린다. 중간에 멈춰도 다시 실행하면 이어서 한다.

## 결과

| 파일 | 내용 | 공유 |
|---|---|---|
| `frames/<영상이름>/00.jpg ~ 15.jpg` | 영상마다 16장, 10초를 16구간으로 나눈 가운데 프레임. 세로 224px, 가로는 원본 비율 유지 | 팀 공유 드라이브 (GitHub X) |
| `frames/video_info.csv` | 영상별 점검 결과 (열림 여부, fps, 프레임 수, 길이, 해상도) | 공유 드라이브 |
| `frames/frame_index.csv` | 프레임 번호 대응표: 뽑은 k번째 프레임 = 원본 몇 번째 프레임 = 몇 초 = AI Hub 이미지(15fps) 몇 번 | 공유 드라이브 |
| `frames/missing.csv` | 라벨만 있고 영상이 없거나, 영상만 있고 라벨이 없는 것 | 공유 드라이브 |

- 가로 비율을 유지한 이유: 블랙박스 영상은 옆에서 오는 차량이 중요해서, 224×224로 가운데를 자르면 사고 차량이 잘릴 수 있다. 224×224로 자를지 늘릴지는 영상 모델(M2)이 학습할 때 정한다.
- 좌우 반전은 하지 않는다 (진행 방향 정보가 뒤집힘).

## 시험 결과 (VS 회전교차로 33개)

- 33개 모두 정상, 전부 15fps, 150프레임, 10.0초
- 해상도는 1920×1080, 1920×926, 1184×664 등 영상마다 다름
- 33개에 프레임 용량 약 12MB → 전체 5,324개면 약 2GB 예상

---

# 평가 (evaluate.py)

## 예측 파일 형식

`PREDICTION_FORMAT.md` 참고. 필수 열은 `video_name`, `top1_type`, `top1_prob` 3개이고, Top-3·과실비율·요소 예측은 선택이다. 팀원들은 이 형식으로 예측 CSV를 내면 된다.

## 실행

```
python confusable_groups.py                     # 헷갈리는 유형 묶음 (처음 한 번)
python baseline_b0.py --split dev               # B0 예측 만들기
python evaluate.py --pred predictions/b0_type_dev.csv --split dev --out results/b0_type_dev
```

## 계산하는 지표 (계획서 6.1)

- 유형: Top-1, Top-3, Macro-F1(평가 세트에 5건 이상인 유형), 존재하지 않는 유형·조합 출력 비율
- 과실: 정확 일치율, MAE(%p). `pred_rate_A`가 없으면 1위 유형의 기본과실로 계산
- 신뢰도: ECE, 신뢰도 상위 50%만 답했을 때의 Top-1
- 부분집합: clean(라벨 불일치 제외), 1/3인칭, 헷갈리는 유형, 희소 유형, CCTV, 길이 특이, 교차로 종류별

## B0 결과 (개발 세트 450건)

| 지표 | b0_type (최빈 유형) | b0_const30 (과실 30 고정) |
|---|---|---|
| 유형 Top-1 | 9.1% | 9.1% |
| 유형 Top-3 | 22.7% | 22.7% |
| 과실 정확 일치 | 15.6% | 22.0% |
| 과실 MAE | 37.98%p | 22.82%p |

- 계획서의 B0(6.5%, 22.7%p, 21.6%)는 테스트 세트 기준이다. 개발 세트 기준으로는 위와 같다. 테스트 점수는 모델을 확정한 뒤 다른 방법과 함께 한 번에 계산한다.
- 헷갈리는 유형 묶음(`confusable_groups.csv`)은 13개 묶음, 38개 유형이다 (v2 정의). 장소·장소 특징이 같고 진행 방향 설명에서 신호 색과 진입 순서만 다른 유형끼리 묶었다. v1은 PDF에서 잘린 문장을 써서 41.7%로 과대 집계됐다. 자세한 정의는 `confusable_groups.py` 맨 위 설명 참고.

---

# B3 (공식 방식 재현)

`b3_official/README_B3.md` 참고. 요소 4개를 VideoMAE로 따로 학습한 뒤 조합한다. 본 학습은 **GPU PC에서 실행**한다. 노트북 CPU로 영상 8개, 1에폭 시험 실행을 해서 학습부터 확률 저장까지 정상 동작을 확인했다.

## VideoMAE 가중치 보정 (videomae_utils.py) ★모든 VideoMAE 사용자

최신 transformers(5.x)에서 `MCG-NJU/videomae-*`를 불러오면 12개 층의 어텐션 bias가 사전학습 값으로 들어가지 않는다(저장 파일은 `q_bias`/`v_bias`, 모델은 `query.bias`/`value.bias`를 찾음). 불러온 직후 아래 두 줄로 보정한다. 보정 후 시험 학습의 손실이 1.7710 → 1.7129로 바뀌어 실제로 적용됨을 확인했다.

```python
from videomae_utils import fix_videomae_qv_bias
fix_videomae_qv_bias(model, "MCG-NJU/videomae-base-finetuned-kinetics")
```

M2(제안 방법), B1, B4도 반드시 같은 보정을 해야 공정한 비교가 된다.

---

# 통계 검정 (stats.py)

계획서 6.1 '성능 검증 방법'의 반복 실험·통계 검정·보정을 계산한다.

## 실행

```
python stats.py --split dev --reference proposed
python stats.py --split test --reference proposed            # 모델 확정 후
python stats.py --split test --reference proposed --clean    # 라벨 불일치 5건 뺀 640건 기준
```

`predictions/` 폴더에서 `<방법>_<split>_seed<번호>.csv` 이름의 파일을 자동으로 모은다. 시드가 없는 방법은 `<방법>_<split>.csv` (예: `b0_type_dev.csv`).

## 계산하는 것

| 항목 | 방법 |
|---|---|
| 시드 종합 | 방법마다 시드별 점수의 평균과 [최소~최대] |
| 95% 신뢰구간 | 영상을 복원 추출하는 부트스트랩 10,000회 (시드 평균 점수 기준) |
| 짝비교 | 같은 영상에서 '기준 방법 − 비교 방법' 차이의 부트스트랩 신뢰구간과 p값. 정확도는 시드별 McNemar 정확 검정도 함께 기록 |
| 동시 비교 보정 | 지표마다 Holm 보정 |
| 판정 | 보정 p < 0.05이고 신뢰구간이 0을 포함하지 않으면 '유의하게 우수/열등', 아니면 '판단 불가' |

지표는 유형 Top-1, Top-3, 과실 MAE 3개다.

## 결과 파일

- `results/stats_<split>_methods.csv`: 방법별 지표
- `results/stats_<split>_comparisons.csv`: 짝비교 결과
- `results/stats_<split>_report.md`: 최종보고서 6장에 붙여 넣을 표

가짜 예측 3개 방법 × 시드 3개로 동작을 확인했다. 차이가 +0.4%p처럼 작으면 '판단 불가'로 나온다.

---

# 결과 종합표 (summarize.py)

`predictions/`의 모든 예측 파일을 `evaluate.py`와 같은 기준으로 채점해 표 하나로 모은다.

## 실행

```
python summarize.py --split dev
python summarize.py --split test      # 모델 확정 후
```

## 만드는 표 (`results/summary_<split>.md`)

1. **주요 지표**: 방법별 Top-1, Top-3, Macro-F1, 과실 정확 일치, 과실 MAE, 없는 출력, ECE, 신뢰도 상위 50% Top-1. 시드가 여러 개면 '평균 [최소~최대]'
2. **부분집합별 Top-1**: 헷갈리는 유형, 희소 유형, 1·3인칭, 교차로 종류별, clean
3. **구성요소 제거 실험**: `proposed_no_<구성요소>` 파일이 있으면 제안 방법 대비 차이
4. **계획서 목표 달성**: 제안 방법이 6.1 목표치(Top-1 50%, Top-3 60%, 과실 일치 55%, MAE 15%p, 없는 조합 0%, ECE 10%p)를 넘었는지

`results/summary_<split>_long.csv`에는 방법 × 시드 × 부분집합 × 지표 전체가 들어 있다 (엑셀 피벗용).

## 파일 이름 규칙

| 방법 | 파일 이름 예 |
|---|---|
| B0 | `b0_type_dev.csv`, `b0_const30_dev.csv` |
| B1~B5 | `b1_dev_seed1.csv` … `b5_dev_seed1.csv` |
| 제안 방법 | `proposed_dev_seed1.csv` |
| 구성요소 제거 | `proposed_no_combo_…`(조합 제한), `proposed_no_typehead_…`(유형 헤드), `proposed_no_cue_…`(신호·진입 순서 보정), `proposed_no_calib_…`(신뢰도 보정) |

유의성 판정은 `stats.py` 결과를 함께 본다. `evaluate.py`의 채점 부분은 `evaluate_predictions()` 함수로 분리해 두었다(채점 결과는 이전과 동일).

---

# 신호 색·진입 순서 정답 (situation_labels.py, evaluate_situation.py)

계획서 6.1 '신호·진입 순서의 정답은 유형 설명문에서 자동으로 만든다'에 해당한다.

## 실행

```
python situation_labels.py                                              # 정답 만들기
python evaluate_situation.py --split dev                                # 기준값(최빈값)만
python evaluate_situation.py --split dev --pred predictions/situation_m3_dev.csv   # M3 예측 채점
```

## 방법

- `type_table.csv`에 **`a_progress_full`, `b_progress_full` 열을 추가**했다. PDF에서 여러 줄로 나뉜 칸을 합친 A·B 진행 설명 전체다 (예: 69번 `[녹색 좌회전 신호]좌회전, [적색신호] 충돌`). 기존 `*_text` 열은 잘린 칸이 있으니 이 열을 쓴다. 데이터에 있는 98개 유형은 원문과 대조해 확인했다.
- 설명의 `[녹색신호]`, `[적색신호]`, `[황색신호]`, `[녹색 좌회전 신호]`, `[무신호]`를 신호 정답으로, `(선진입)`, `(후진입)`을 진입 순서 정답으로 쓴다.
- 신호는 진입할 때(`*_entry`)와 충돌할 때(`*_collision`)를 나눈다. 예: `[녹색신호], 직진, [적색신호] 충돌` → entry=green, collision=red.
- 1인칭 영상의 '내 차'는 **프레임 라벨에서 화면에 박스가 없는 쪽**으로 본다 (`me_side` 열). M3(`situation/party.py`)와 같은 규칙이다. 먼저 `python ego_side.py --data <01.데이터 폴더>`로 `ego_sides.csv`를 만든다. 프레임 라벨로 정할 수 없는 영상(1인칭의 약 5%)만 과실이 적은 쪽으로 채운다.
- 데이터 설명서는 '1인칭은 본인을 B로 간주'라고 하지만, 영상 160개를 사람이 확인한 결과와 비교한 일치율(신호 / 진입 순서)은 이렇다: 설명서 규칙 60% / 64%, 과실 적은 쪽 81% / 82%, **프레임 라벨 84% / 97%**. 다른 규칙은 `--me-rule low_fault`, `--me-rule spec`.

## 결과

| | 유형 수 | 1인칭 영상 (학습 / 개발 / 테스트) |
|---|---|---|
| 신호 정답 있음 | 33개 | 1,025 / 119 / 168건 |
| 진입 순서 정답 있음 | 9개 | 257 / 28 / 54건 |

- `situation_types.csv`: 유형별 신호·진입 순서 (사람이 검토하기 쉬운 표)
- `situation_labels.csv`: 영상별 정답 (AI Hub 라벨에서 나온 것이므로 GitHub에 올리지 않음)

## 주의: 목표치와 기준값

정답이 두 가지다. **최종 보고는 사람 정답(human)을 기본으로 하고, 자동 정답은 건수가 많은 보조 결과로 쓴다.**

| 과제 | 계획서 목표 | 사람 정답 테스트 (건수, 최빈값 기준) | 자동 정답 테스트 (건수, 최빈값 기준) |
|---|---|---|---|
| 내 차 신호 색 | 80% 이상 | 88건, 31.8% ('green') | 159건, 67.9% ('green') |
| 진입 순서 | 70% 이상 | 75건, 60.0% ('me') | 54건, 79.6% ('me') |

- 자동 정답은 건수가 많고, 사람 정답은 사람이 영상을 직접 본 값이다. 두 결과를 함께 보고한다. 진입 순서는 자동 정답에서도 '내가 먼저'가 80%라 최빈값 기준과 비교해 보고한다.
- 사람 정답은 신호등 없는 교차로('신호등 없음' → `no_signal`)와 자동 정답이 없는 유형도 포함한다.
- 채점: `python evaluate_situation.py --pred <예측> --split test --gold human` (사람 정답), `--gold auto` (자동 정답).

## 수작업 검토 결과 (평가자 1명)

- 영상 160개(개발 60, 테스트 100)를 사람이 보고 내 차 신호와 진입 순서를 표시했다(`평가자1.xlsx`). 평가자는 1명으로 진행하고, 필요하면 평가자 2를 추가한다(`manual_agreement.py`가 자동으로 kappa까지 계산).
- 판단 불가·안 보임: 신호 20건(12.5%), 진입 순서 39건(24.4%).
- 자동 정답과의 일치율(설명서 규칙, answer_key.csv): 신호 55.4%, 진입 순서 63.6% → '내 차' 규칙을 과실 적은 쪽으로 바꾸면 신호 80.9%, 진입 순서 81.8%, 프레임 라벨 규칙(M3와 같음)으로 바꾸면 신호 83.8%, 진입 순서 97.0%. 지금은 프레임 라벨 규칙을 쓴다.
- 결과 파일: `manual_review/agreement_report.md`, `disagreements.csv`, `human_labels.csv` (GitHub에 올리지 않음).

---

# 수작업 정답 (manual_review 폴더)

계획서 6.1: 신호·진입 순서 정답 일부(개발 60건, 테스트 100건)를 팀원 2명이 따로 표시해 일치도를 확인한다.

## 구성

| 파일 | 내용 | 누구에게 |
|---|---|---|
| `평가자1.xlsx`, `평가자2.xlsx` | 영상 160개 목록 + 노란 칸(내 차 신호, 진입 순서)을 목록에서 고르는 시트. '안내' 시트에 방법 설명 | 평가자 2명에게 하나씩 |
| `review_list.csv` | 번호 ↔ 영상 이름 | - |
| `answer_key.csv` | 자동 정답 | **평가자에게 보여 주지 않음** |
| `make_review_set.py` | 위 파일을 만드는 코드 (시드 7 고정) | - |
| `export_review_videos.py` | 영상 160개를 zip에서 꺼내 `review_videos/`에 저장 (번호_영상이름.mp4) | 노트북에서 실행 |
| `manual_agreement.py` | 두 시트를 비교해 일치율·Cohen's kappa·자동 정답 정확도 계산 | 표시가 끝나면 실행 |

## 뽑은 영상

1인칭 영상만. 진입 순서 정답이 있는 영상은 전부 넣고(개발 29, 테스트 54), 나머지는 신호 색 비율대로 채웠다.

| 세트 | 건수 | 진입 순서 정답 | 신호 정답 |
|---|---|---|---|
| dev | 60 | 29 | green 15, green_left 6, red 10 |
| test | 100 | 54 | green 26, red 11, green_left 9 |

## 순서

```
python manual_review/export_review_videos.py --data "<원천데이터 폴더>\095.교통사고 영상 데이터\01.데이터"
```
→ `review_videos/` 폴더(약 1.2GB)와 평가자 시트를 두 사람에게 전달 → 각자 표시 → 시트를 다시 `manual_review/`에 넣고:
```
python manual_review/manual_agreement.py
```
→ `agreement_report.md`(보고서용 표), `disagreements.csv`(다시 보고 합의할 영상)

## 충돌 시점 정답 (M3 요청)

AI Hub 라벨에는 충돌 프레임이 없어 M3의 충돌 시점 추정을 채점할 수 없다. 개발 세트(v2) 1인칭 영상 60개에 사람이 충돌 시각을 표시한다. 평가자 1명.

| 파일 | 내용 |
|---|---|
| `make_collision_set.py` | 개발 세트 1인칭 388개에서 교차로 종류 비율대로 60개 고르기 (seed 11) → `collision_list.csv` |
| `collision_list.csv` | 번호 ↔ 영상 이름 (T자형 15, 사거리 신호등없음 16, 사거리 신호등있음 25, 회전 4) |
| `collision_tool.html` | 브라우저(크롬·엣지)에서 여는 표시 도구. 0.01초·프레임 단위로 넘겨 보며 Enter로 표시, 자동 저장, CSV 내려받기 |
| `evaluate_collision.py` | 사람 표시 vs M3 추정 vs 기준선(클립 중앙): ±0.5초·±1초 안 비율, 평균·중앙값 오차, 짝 부트스트랩 |

표시 기준: 두 차가 처음 닿는 프레임. 가려지면 차체가 흔들리기 시작하는 프레임. 안 보이면 '충돌 안 보임'(채점에서 뺌). 확신 정도는 확실/애매로 남겨 '확실'만 따로도 채점한다.

```
python manual_review/export_review_videos.py --data "<원천데이터 폴더>\095.교통사고 영상 데이터\01.데이터" --list manual_review/collision_list.csv --out manual_review/collision_videos
```
→ `collision_tool.html`을 열고 `collision_videos/` 영상 60개를 한꺼번에 불러와 표시 → 내려받은 `collision_labels.csv`를 `manual_review/`에 둠 →
```
python manual_review/evaluate_collision.py --pred <M3 situation_dev.jsonl 또는 video_name,collision_s CSV>
```
→ `manual_review/collision_report.md`

**테스트 세트 (최종 확인용).** 개발 세트 60건은 M3가 설정을 고르는 데 썼으므로, 최종 숫자는 테스트 세트 1인칭 60건(같은 방식, `t01_…` 파일)으로 따로 잰다. 이 정답은 M3에 공유하지 않고 M3 테스트 결과가 나온 뒤 한 번만 채점한다.
```
python manual_review/make_collision_set.py --set test        → collision_list_test.csv (T자형 17, 신호등있음 22, 신호등없음 17, 회전 4)
python manual_review/export_review_videos.py --data "<원천데이터 폴더>\095.교통사고 영상 데이터\01.데이터" --list manual_review/collision_list_test.csv --out manual_review/collision_videos_test
python manual_review/evaluate_collision.py --pred <situation_test.jsonl> --labels manual_review/collision_labels_test.csv   → collision_report_test.md
```
원본 mp4가 브라우저에서 재생되지 않으면(MPEG-4 Part 2) H.264로 바꾼다: `ffmpeg -i 입력.mp4 -c:v libx264 -crf 21 -g 15 -an 출력.mp4` (프레임 수·15fps 유지)

---

# 야간 영상 표시 (brightness.py)

라벨에 날씨·주야 정보가 없어서(계획서 6.1) 프레임 밝기로 야간 영상을 자동 분류한다.

## 실행 (노트북, 몇 분)

```
python brightness.py
```

## 판정 규칙

1. 화면 녹화 프로그램 등으로 생긴 **검은 테두리를 먼저 잘라낸다.** 테두리를 자르지 않으면 낮 영상이 어둡게 재져서 야간으로 잘못 판정된다(1차 버전의 문제).
2. 실제 화면 부분에서 16장 평균으로 잰다.
   - `c_top`: 화면 위쪽 1/3(하늘·건물) 평균 밝기
   - `c_p75`: 화면 밝기 상위 25% 지점
3. **야간 = `c_top` < 50, 또는 (`c_top` < 70 그리고 `c_p75` < 70)**

## 기준을 정한 방법

1차 버전(테두리 미처리)을 전체 5,324개에 돌린 뒤, 낮밤이 헷갈리는 구간의 영상 100개를 뽑아 사람이 직접 보고 낮/밤을 표시했다(애매한 해 질 녘 3개 제외, 97개). 이 97개에서 오류가 가장 적은 규칙을 골랐다.

| 규칙 | 97개 중 틀린 수 |
|---|---|
| 1차 (테두리 미처리, top_y·bright_ratio) | 다수 (검은 테두리 낮 영상 → 야간, 전조등 밤 영상 → 주간) |
| **최종 (테두리 제거, c_top·c_p75)** | **3개** (흐린 낮 2개, 비 오는 밤 1개) |

이 97개는 일부러 헷갈리는 영상만 모은 것이라, 전체 영상에서의 오류율은 이보다 훨씬 낮다. 기준을 바꿀 때는 `python brightness.py --top-dark 45`처럼 다시 실행한다(밝기는 다시 재지 않음).

## 결과

- `frames/brightness.csv`: 영상별 `c_top`, `c_p75`, `c_mean`, `crop`(잘라낸 테두리 비율), `is_night`
- `frames/brightness_check.jpg`: 야간 판정 중 가장 밝은 12개 + 주간 판정 중 가장 어두운 12개

## 전체 실행 결과

- 야간 **1,134개 / 5,324개 (21.3%)**: 학습 890, 개발 97, 테스트 142, 제외 5
- 검은 테두리를 잘라낸 영상 2,798개
- 사람이 표시한 97개와 비교: 3개 다름 (16장 평균으로 다시 재도 같은 3개)
- 판정이 애매한 경계 구간(`c_top` 45~75)의 영상은 287개(5.4%)다. 확인용 그림에서 이 구간의 약 1/3이 틀렸으므로 **전체 오류는 약 2%로 추정**한다. 결과를 보고할 때는 '밝기 기반 자동 분류'라고 밝힌다.

## 평가에 추가된 부분집합

`evaluate.py`와 `summarize.py`에 다음 부분집합이 추가됐다.

- **야간 / 주간**: `frames/brightness.csv`가 있을 때
- **저해상도(세로<720)**: `frames/video_info.csv`의 해상도 기준 (480×272, 640×360 등)

우천은 영상만으로 자동 판정하기 어려워 이번에는 넣지 않았다.

---

# 공통 데이터 로더 (dataset.py, label_space.json)

모든 모듈(M2 영상 모델, B1·B3·B4, M3)이 **같은 방식으로 데이터를 읽기 위한 코드**다. 계획서 6.1 '같은 데이터 분할과 같은 전처리'를 지키는 장치.

## 들어 있는 것

| 이름 | 하는 일 |
|---|---|
| `LabelSpace` (`label_space.json`) | 유형 97개, 요소별 값(장소 5, 특징 23, A 진행 70, B 진행 66), 유효 조합 115개의 **번호를 학습 세트 기준으로 고정**. 조합 제한 디코딩용 표(`combo_index()`, `combo_type_index()`)와 유형별 기본과실(`rate_by_type_index()`) 포함 |
| `ClipDataset` | 분할 이름을 넣으면 `pixel_values` (16, 3, 224, 224)와 유형·요소·시점·과실비율 라벨을 돌려줌. PyTorch `DataLoader`에 그대로 넣으면 됨 |
| `write_predictions()` | 모델 확률 → `PREDICTION_FORMAT.md` 형식 CSV. `evaluate.py`로 바로 채점 |

## 사용 예

```python
from torch.utils.data import DataLoader
from dataset import LabelSpace, ClipDataset, write_predictions

ls = LabelSpace.load()
train = ClipDataset("train", ls, train_aug=True)
loader = DataLoader(train, batch_size=4, shuffle=True, num_workers=4)
for batch in loader:
    x = batch["pixel_values"]      # (B, 16, 3, 224, 224)  VideoMAE 입력 모양
    y = batch["type"]              # 유형 인덱스 0~96, 학습에 없던 유형은 -100
    ...
write_predictions("predictions/proposed_dev_seed1.csv", dev.video_names, type_probs, ls)
```

## 옵션

- `resize`: `"squash"`(기본, 화면 전체를 224×224로) / `"pad"`(비율 유지 + 검은 띠) / `"center"`(가운데 자르기). 블랙박스는 옆에서 오는 차량이 중요해서 기본은 자르지 않는다.
- `num_frames`: 16(기본). 8로 하면 16장 중 고르게 8장 (B5 범용 VLM 등).
- `train_aug=True`: 밝기·대비 증강. **좌우 반전은 하지 않는다** (진행 방향 정보가 뒤집힘).
- `with_situation=True`: 신호 색·진입 순서 정답(`my_signal`, `first_entry`)도 함께 (M3용).
- `class_weights()`: 희소 유형 보정용 가중치 (선택).

## 라벨 공간에서 확인한 것

- 유효 조합은 v1 학습 세트(4,210개) 기준 **115개**다. 계획서의 114개와 1개 차이 (계획서는 개발 세트를 떼기 전 기준이고, 요소 값 오류 영상을 추가로 뺀 것으로 보임).
- 개발 세트 450개 중 449개가 유효 조합 표 안에 있고, 모두 유형이 맞다.
- 테스트 세트에서 표 밖의 조합은 2개, 학습에 없는 유형(0번)은 4개다. 어떤 모델도 맞힐 수 없는 영상이다.

## 시험

노트북에서 가져온 프레임 33개로 3가지 resize 방식, 8장 추출, 신호·진입 순서 라벨을 확인했다. 영상 1개 읽는 데 0.03~0.1초. 가짜 확률로 `write_predictions()` → `evaluate.py` 연결도 확인했다. 노트북(PyTorch CPU)에서 `DataLoader`에 넣어 `torch.Size([4, 16, 3, 224, 224])`와 유형 인덱스 텐서가 나오는 것을 확인했다.

---

# 데이터 통계 그림 (make_figures.py, figures 폴더)

멘토링 자료와 최종보고서에 넣을 그림. `pip install matplotlib` 후 `python make_figures.py`로 다시 만든다.

| 그림 | 내용 | 핵심 |
|---|---|---|
| `fig1_split.png` | 교차로 종류별 학습/개발/테스트 영상 수 | 세 세트의 교차로 비율이 비슷함 |
| `fig2_type_tail.png` | 사고 유형별 학습 영상 수 (많은 순) | 97개 중 59개가 30건 미만, 상위 10개가 49.5% |
| `fig3_rate.png` | 과실비율 A 분포 | 13종류, 5% 단위 값은 0.5% |
| `fig4_traits.png` | 세트별 1인칭·야간·저해상도·헷갈리는 유형·희소 유형 비율 | 세 세트의 성격이 비슷함 |
| `summary.md` | 그림에 쓰인 숫자와 설명 문장 | 보고서에 붙여 넣기용 |

- 색: 학습 = 파랑, 개발 = 주황, 테스트 = 청록 (모든 그림에서 같음). 색약 검사(colorblind-safe) 통과. 청록은 배경 대비가 조금 낮아 막대마다 숫자를 직접 표기했다.
- 그림은 개별 영상이 아닌 집계 숫자만 담고 있어 발표 자료에 써도 된다.

---

# GitHub에 올리기 (.gitignore, requirements, export_for_github.py)

팀 규칙: **코드만 올리고 산출물은 올리지 않는다.** AI Hub 데이터와 거기서 나온 파일도 재배포하면 안 되므로 올리지 않는다.

| 올림 (54개, 약 0.9MB) | 안 올림 (`.gitignore`) |
|---|---|
| 코드 `.py`, `run_b3.bat`, `b3_official/` | 영상·zip, `frames/` (약 2GB, 팀 공유 드라이브) |
| `README.md`, `PREDICTION_FORMAT.md`, `requirements*.txt` | `labels.csv`, `situation_labels.csv` (AI Hub 라벨에서 나옴) |
| 공통 설정: `label_space.json`, `type_table.csv`, `confusable_groups.csv`, `situation_types.csv`, `splits/v1/*`, `splits/v2/*` | `runs/`, `predictions/`, `results/`, `figures/`, `*.pt` (산출물) |
| `manual_review/review_list.csv`, `collision_list.csv`, `collision_list_test.csv`, `collision_tool.html`과 `.py` 5개 | 수작업 정답·평가자 엑셀·영상 (평가자에게 정답이 보이면 안 됨) |

- 공통 설정 파일은 작고(영상 ID·번호표만 담음) 팀 전원이 같은 번호와 같은 분할을 써야 하므로 함께 올린다. 팀에서 다르게 정하면 이 파일들은 공유 드라이브로 옮긴다.
- 설치: `pip install -r requirements.txt` (학습할 때는 `-r requirements-train.txt`와 PyTorch를 추가로 설치)

올리는 방법:
1. 팀 레포를 내려받는다 (`git clone <레포 주소>` 또는 GitHub Desktop).
2. 이 폴더에서 `python export_for_github.py --to "<레포 폴더>\data_eval" --dry-run`으로 목록을 확인한다.
3. `--dry-run`을 빼고 실행하면 올릴 파일만 레포로 복사된다. `.gitignore`도 같이 복사된다.
4. 레포에서 `git add data_eval` → `git commit` → `git push` (GitHub Desktop이면 Commit → Push).
