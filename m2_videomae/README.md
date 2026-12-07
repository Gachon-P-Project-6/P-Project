# M2: Multi-task VideoMAE

VideoMAE 백본을 공유하고 6개 분류 헤드로 각 과제를 학습하는 모델입니다.

## 코드 구성

- `model_multitask.py`: VideoMAE 백본과 6개 분류 헤드 정의
- `train_multitask_template.py`: 학습, 개발 세트 검증, 예측 결과 저장
- `infer.py`: 단일 영상 추론 및 JSON 출력, 선택적 조합 제한 디코딩
- `__init__.py`: 패키지 초기화 파일

## 모델 구성

하나의 공유 백본에서 다음 과제를 예측합니다.

- `place`: 장소
- `feature`: 특징
- `a_progress`: A 진행
- `b_progress`: B 진행
- `type`: 사고 유형
- `pov`: 시점

각 과제의 유효 라벨에 대해 교차 엔트로피 손실을 계산하고 합산합니다.
개발 세트의 `type` 헤드 Top-1 정확도가 가장 높은 모델을 저장합니다.

## 실행 준비

프로젝트 루트에서 실행합니다.
`data_eval`의 공통 데이터 로더, 라벨 설정, 분할 파일과 프레임 데이터가 필요합니다.
데이터는 팀에서 승인한 경로로 별도 준비합니다.

## 학습

아래는 실행 예시입니다. 실제 실험 설정에 맞게 옵션을 지정합니다.

```bash
python m2_videomae/train_multitask_template.py --name m2_example --seed 1 --epochs 20
```

실험 결과를 덮어쓰지 않도록 실험마다 다른 `--name`을 사용합니다.

## 학습 실험 및 성능

10에폭 실험(seed 1)과 20에폭 실험(seed 1·2·3)의 `config.json`과 `log.csv`를 기준으로 정리했습니다.
성능은 조합 디코딩을 적용하지 않은 `type` 헤드의 개발 세트 Top-1 정확도입니다.
로그에 소수점 네 자리로 저장된 정확도를 백분율로 표시했습니다.

| 실험 이름 | 총 학습 에폭 | 초기 학습률 | Seed | 최고 Dev Top-1 | 최고 성능 에폭 | 마지막 에폭 Dev Top-1 | 학습·검증 누적 시간 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m2_baseline` | 10 | `5e-5` | 1 | 54.89% | 10 | 54.89% | 26.5분 |
| `m2_ep20` | 20 | `5e-5` | 1 | 60.00% | 13 | 58.89% | 47.6분 |
| `m2_ep20` | 20 | `5e-5` | 2 | 60.22% | 15 | 60.00% | 47.7분 |
| `m2_ep20` | 20 | `5e-5` | 3 | 58.67% | 16 | 57.56% | 52.7분 |

`best.pt`는 최고 Dev Top-1을 기록한 에폭의 가중치입니다.
`m2_ep20`의 저장된 최적 모델은 seed 1은 13에폭, seed 2는 15에폭, seed 3은 16에폭 모델입니다.
동일한 seed 1에서 20에폭 실험의 최고 정확도는 10에폭 실험보다 5.11%p 높았습니다.
이는 개발 세트 결과이며 테스트 세트 성능은 이 표에 포함하지 않습니다.

### 20에폭 실험의 시드별 개발 세트 평가

각 시드의 `best.pt`로 생성한 유형 헤드 단독 CSV를 공통 `evaluate.py`로 채점한 결과입니다.
세 시드 모두 개발 영상 450건을 사용했습니다. 조합 디코딩과 M3 보정은 적용하지 않았습니다.

| 지표 | Seed 1 | Seed 2 | Seed 3 | 평균 ± 표본 표준편차 |
| --- | ---: | ---: | ---: | ---: |
| 유형 Top-1 | 60.00% | 60.22% | 58.67% | 59.63% ± 0.84%p |
| 유형 Top-3 | 78.44% | 76.22% | 76.00% | 76.89% ± 1.35%p |
| Macro-F1 | 54.48% | 56.45% | 54.85% | 55.26% ± 1.05%p |
| 과실 정확 일치 | 64.00% | 65.56% | 61.56% | 63.70% ± 2.02%p |
| 과실 MAE ↓ | 13.57%p | 13.54%p | 15.18%p | 14.10 ± 0.94%p |
| ECE ↓ | 15.52% | 15.57% | 15.49% | 15.53% ± 0.04%p |

평균과 표본 표준편차(ddof=1)는 반올림 전 평가값으로 계산했습니다.
과실은 별도 회귀 헤드의 출력이 아니라 예측 1위 유형의 기본 과실비율로 평가합니다.
이 결과를 이후 조합 디코딩 및 M3 보정의 세 시드 비교 기준선으로 사용합니다.

### 공통 학습 설정

- 사전학습 체크포인트: `MCG-NJU/videomae-base-finetuned-kinetics`
- Optimizer: AdamW
- 배치 크기: 4, gradient accumulation: 4, 실질 배치 크기: 16
- 학습률 스케줄: cosine decay, warmup 비율: 0.1
- Weight decay: 0.05
- Resize 방식: `squash`
- DataLoader workers: 4
- 데이터 개수 제한 없음 (`--limit 0`)
- Gradient checkpointing 비활성화, CUDA 환경에서 AMP 사용

저장된 설정에 맞춘 실행 명령은 다음과 같습니다.

```bash
python m2_videomae/train_multitask_template.py --name m2_baseline --epochs 10 --lr 5e-5 --seed 1 --batch 4 --accum 4 --warmup 0.1 --weight-decay 0.05 --workers 4 --resize squash
python m2_videomae/train_multitask_template.py --name m2_ep20 --epochs 20 --lr 5e-5 --seed 1 --batch 4 --accum 4 --warmup 0.1 --weight-decay 0.05 --workers 4 --resize squash
python m2_videomae/train_multitask_template.py --name m2_ep20 --epochs 20 --lr 5e-5 --seed 2 --batch 4 --accum 4 --warmup 0.1 --weight-decay 0.05 --workers 4 --resize squash
python m2_videomae/train_multitask_template.py --name m2_ep20 --epochs 20 --lr 5e-5 --seed 3 --batch 4 --accum 4 --warmup 0.1 --weight-decay 0.05 --workers 4 --resize squash
```

위 실험 이름으로 다시 실행하면 기존 결과를 덮어쓸 수 있으므로, 재실행 시에는 새 `--name`을 사용합니다.
`m2_smoke`는 영상 수를 16개로 제한한 1에폭 동작 확인용 실험으로, 본 학습 비교에서 제외했습니다.

## 예측

학습 때 사용한 `--name`과 `--seed`를 지정합니다.

```bash
python m2_videomae/train_multitask_template.py --name m2_example --seed 1 --predict-only
```

테스트 세트도 예측하려면 `--predict-test`를 추가합니다.

개발 세트 예측 파일을 유지하고 **테스트 세트만 예측**하려면 `--predict-only --test-only`를 사용합니다.
다음은 저장된 시드 2 최적 모델로 테스트 CSV·NPZ·메타데이터만 생성하는 명령입니다.
재학습하지 않으며 모델 가중치와 학습 설정을 변경하지 않습니다. 전체 평가에는 `--limit`를 넣지 않습니다.

```powershell
python m2_videomae/train_multitask_template.py --name m2_ep20 --seed 2 --predict-only --test-only
```

결과는 `m2_videomae/predictions/m2_ep20_test_seed2.csv`, `.npz`, `_metadata.json`으로 저장됩니다.
`--predict-test`는 기존 동작대로 dev와 test를 모두 예측하고, `--test-only`는 dev 예측을 건너뜁니다.

## 단일 영상 추론

프로젝트 루트에서 실행합니다. 온도 보정과 M3 보정은 적용하지 않습니다.
기본 모델은 `m2_ep20` seed 1이며, 해당 실행 폴더의 `best.pt`와 `config.json`을 읽습니다.
라벨이나 데이터 분할 파일은 필요하지 않으며, 공통 `label_space.json`은 사용합니다.

### 실행 준비

1. 학습에 사용한 가상환경을 활성화합니다.
2. 추론할 영상의 경로를 준비합니다. 아래 예시의 `C:/videos/sample.mp4`를 실제 경로로 바꿉니다.
3. 사용할 시드 폴더에 `best.pt`와 `config.json`이 함께 있는지 확인합니다.

```text
m2_videomae/runs/m2_ep20_seed1/
├── best.pt
└── config.json
```

새로 학습하지 않고 저장된 가중치를 사용합니다. 초기 모델 구조를 불러오기 위해
학습 설정에 기록된 사전학습 체크포인트의 로컬 캐시 또는 다운로드 가능한 환경도 필요합니다.

### 기본 실행과 조합 디코딩

```powershell
# 유형 헤드 단독 Top-3
python m2_videomae/infer.py --video "C:/videos/sample.mp4" --seed 1 --out m2_videomae/predictions/sample_raw.json

# 유형과 요소 점수를 결합하고 Top-3 각 유형의 최고 점수 유효 조합도 출력
python m2_videomae/infer.py --video "C:/videos/sample.mp4" --seed 1 --decode --type-weight 0.5 --out m2_videomae/predictions/sample_combo.json
```

`0.5`는 조합 디코딩 사용법을 보여 주는 예시입니다. 세 시드 개발 성능에서는 유형 헤드 단독이 가장 높았습니다.
두 명령 모두 6개 헤드의 원본 확률을 저장하며, 최종 상위 3개 유형을 고르는 방식이 다릅니다.

다른 시드나 별도 보관한 가중치를 사용하거나, 파일 저장 없이 화면으로 확인하려면 다음처럼 실행합니다.

```powershell
# 시드 2 사용 (시드 3은 --seed 3)
python m2_videomae/infer.py --video "C:/videos/sample.mp4" --seed 2 --out m2_videomae/predictions/sample_seed2.json

# 공유 드라이브에서 내려받은 모델 사용. 같은 폴더의 config.json을 함께 준비
python m2_videomae/infer.py --video "C:/videos/sample.mp4" --checkpoint "C:/models/m2_ep20_seed1/best.pt" --out m2_videomae/predictions/sample_external.json

# 결과 JSON을 화면에 출력
python m2_videomae/infer.py --video "C:/videos/sample.mp4" --seed 1
```

### 실행 옵션

- `--seed 2` 또는 `--seed 3`: 해당 시드의 최적 모델 사용. 시드를 결합하지 않습니다.
- `--checkpoint`: 다른 위치의 템플릿 `best.pt` 지정. 같은 폴더에 학습 `config.json`이 있어야 합니다.
- `--label-space`: 학습 때 사용한 번호표를 별도 경로에서 읽을 때 지정합니다. 출력 클래스 순서를 유지해야 합니다.
- `--decode`와 `--type-weight`는 함께 지정하며, 가중치는 0~1입니다.
- `--device cpu` 또는 `--device cuda`: 장치 지정. 기본은 CUDA 사용 가능 여부에 따라 선택합니다.
- `--no-amp`: CUDA 혼합 정밀도를 끕니다.
- `--out` 생략 시 JSON을 표준 출력에 표시합니다. 기존 결과 파일은 덮어쓰지 않습니다.

영상 전체를 16구간으로 나눈 중앙 프레임을 선택합니다. 높이 224 축소와 JPEG 품질 90 변환을 거쳐,
학습 config의 resize와 공통 정규화를 적용합니다. 이는 M1 프레임 추출 및 학습 전처리와 같은 절차입니다.

### 출력 내용과 확인 방법

`--out`으로 지정한 JSON 한 개를 생성합니다. 단일 영상 추론은 CSV나 NPZ를 추가로 생성하지 않습니다.
파일 저장이 완료되면 터미널에는 다음과 같이 표시됩니다. 모델 로딩 로그도 함께 표시될 수 있습니다.

```text
저장: m2_videomae/predictions/sample_raw.json
```

저장된 결과는 편집기로 열거나 PowerShell에서 다음 명령으로 확인할 수 있습니다.

```powershell
$result = Get-Content -LiteralPath m2_videomae/predictions/sample_raw.json -Raw -Encoding UTF8 | ConvertFrom-Json
$result.top3 | Format-List
```

| 필드 | 내용 |
| --- | --- |
| `video_name` | 확장자를 제외한 영상 파일 이름 |
| `model` | 모델 이름, 시드, 가중치 경로, 장치, AMP 여부 |
| `type_probs` | 유형 헤드의 97개 전체 softmax 확률. 키는 원본 유형 코드 |
| `head_probs` | 나머지 5개 헤드의 전체 확률. 키는 원본 클래스 코드이며 시점은 `1`/`3` |
| `top3` | 최종 유형 3개와 기본 과실비율 A. 단독 추론은 `prob`, 조합 디코딩은 `score` 사용 |
| `top3[].combination` | 디코딩 시 각 유형의 최고 점수 조합. `place`, `feature`, `a_progress`, `b_progress` 원본 코드 |
| `decoded_type_scores` | 디코딩 시에만 포함하는 전체 유형 정규화 점수. 원본 `type_probs`는 유지 |
| `decoding` | 적용 여부, 유형 가중치, 점수 의미, 라벨 공간 출처와 후보 조합 수 |
| `preprocessing` | resize, 샘플링 방식, 실제 선택한 원본 프레임 번호 등 |
| `timing` | 모델 로딩·전처리·추론 시간. `total_s`는 로딩 및 파일 저장 시간을 제외한 영상 처리 시간 |

`rate_A`는 예측 유형에 연결된 A 차량의 기본 과실이며, 내 차 과실이나 최종 과실 판정이 아닙니다.
조합 디코딩의 `score`는 정규화된 순위 점수이며 보정된 정답 확률이 아닙니다.
M3에 유형 헤드 확률을 전달하려면 JSON 전체가 아니라 `type_probs` 딕셔너리를 전달합니다.
현재 코드는 촬영 차량의 A/B를 판별하지 않고 `my_side`나 내 차 과실도 출력하지 않습니다.

파일이 없다는 오류가 발생하면 영상 경로와 모델 폴더를 확인합니다.
기존 출력 파일이 있다는 오류가 발생하면 새 `--out` 파일 이름을 지정합니다.
GPU 메모리가 부족하면 `--device cpu`로 실행할 수 있지만 처리 시간이 길어집니다.

### 다른 파이썬 코드에서 호출

Python에서 모델을 한 번 로드하고 여러 영상을 처리할 수도 있습니다.

```python
from m2_videomae.infer import VideoModel

model = VideoModel(seed=1)
result = model.run("C:/videos/sample.mp4", use_decode=True, type_weight=0.5)
```

## 결과물

- `runs/<name>_seed<seed>/best.pt`: 최적 모델 가중치
- `runs/<name>_seed<seed>/config.json`: 학습 설정
- `runs/<name>_seed<seed>/log.csv`: 학습 기록
- `predictions/`: type 헤드 Top-3 CSV, 6개 헤드 확률 NPZ, 메타데이터 JSON

위 경로는 `m2_videomae/` 폴더 기준입니다.
예측 CSV는 `type` 헤드의 확률을 사용하며 조합 디코딩은 적용하지 않습니다.

## 조합 제한 디코딩 실험

`decode_combinations.py`는 저장된 NPZ를 읽으며 재학습하지 않습니다.
조합 점수는 `λ log(p_type) + (1−λ) mean(log(p_elements))`입니다.
같은 유형의 조합 중 최고 점수를 유형 점수로 사용하고, 유형별 점수를
softmax로 정규화합니다. Top-3는 서로 다른 유형입니다.
`λ=1`은 유형 헤드 단독 확률을 재현하고, 같은 유형 안의 조합은 요소 점수로 고릅니다.
시점 헤드는 점수 결합에 사용하지 않습니다.

```powershell
python m2_videomae/decode_combinations.py --input m2_videomae/predictions/m2_ep20_dev_seed1.npz --type-weight 0.5 --output m2_videomae/predictions/my_combo_dev.csv
python data_eval/evaluate.py --pred m2_videomae/predictions/my_combo_dev.csv --split dev
```

기존 출력은 덮어쓰지 않습니다. CSV 외에 전체 유형 점수 NPZ와 계산 방식 JSON을 저장합니다.
CSV의 `topN_prob`는 평가 도구 호환을 위한 정규화 점수이며 보정된 정답 확률이 아닙니다.
NPZ의 `selected_combo_indices`는 선택된 1위 조합의 요소 인덱스입니다.
이 JSON은 실험 메타데이터이며 M4/M5용 영상별 결과 JSON은 아닙니다.

아래는 `m2_ep20` seed 1·2·3 각각의 개발 세트 450건에 동일한 유형 가중치를 적용한 결과입니다.
\
### 유형 Top-1 정확도

| 유형 가중치 λ | Seed 1 | Seed 2 | Seed 3 | 세 시드 평균 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 56.67% | 58.67% | 57.11% | 57.48% |
| 0.25 | 58.22% | 60.44% | 57.78% | 58.81% |
| 0.5 | 59.11% | 60.44% | 58.22% | 59.26% |
| 0.75 | 59.56% | 60.22% | 57.78% | 59.19% |
| 1 | 60.00% | 60.22% | 58.67% | 59.63% |

### 유형 Top-3 정확도

| 유형 가중치 λ | Seed 1 | Seed 2 | Seed 3 | 세 시드 평균 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 74.44% | 73.56% | 71.33% | 73.11% |
| 0.25 | 76.67% | 74.89% | 73.11% | 74.89% |
| 0.5 | 78.00% | 75.56% | 74.67% | 76.07% |
| 0.75 | 78.44% | 76.44% | 75.56% | 76.81% |
| 1 | 78.44% | 76.22% | 76.00% | 76.89% |

Seed 2에서는 λ=0.25 또는 0.5일 때 Top-1이 유형 헤드 단독보다 0.22%p 높았습니다.
다만 세 시드 평균에서는 λ=1(유형 헤드 단독)의 Top-1 59.63%, Top-3 76.89%가 가장 높았으며,
현재 비교한 가중치에서는 요소 점수 결합이 평균 성능을 높이지 못했습니다.
결과 파일은 `predictions/m2_ep20_combo_w<가중치>_dev_seed<시드>` 이름으로 저장합니다.
각 설정마다 예측 CSV, 유형 점수 NPZ, 디코딩 설정 JSON과 평가 보고서 4개를 보관합니다.
테스트 세트는 사용하지 않았습니다. M3 보정과 신뢰도 보정은 포함하지 않습니다.
현재 디코더는 클래스 순서를 유지하는 기존 v1 라벨 공간의 유효 조합을 사용합니다.
평가 코드는 v2 학습 조합을 기준으로 검사하므로, 이 실험의 invalid_output_rate는
0이 아닐 수 있습니다. 운영용 조합 목록의 기준 버전은 후속 통합 전에 합의해야 합니다.

## 최종 테스트 모델 및 예측 제출

최종 테스트 모델은 **`m2_ep20` 시드 2**로 확정했습니다.
20에폭 학습 중 개발 세트 유형 Top-1이 가장 높았던 **15에폭의 `best.pt`**를 사용합니다.
저장된 모델로 v2 테스트 세트 645건을 예측했으며, 유형 헤드 단독 출력을 사용했습니다.
조합 제한 디코딩, M3 보정 및 온도 보정은 이 제출 결과에 적용하지 않았습니다.

다음 두 파일을 구글 드라이브의
`M1_데이터평가_공유/data_eval/predictions` 폴더에 업로드했습니다.

- `m2_ep20_test_seed2.csv`: 영상별 유형 헤드 상위 3개 유형과 확률. M1 공통 평가용
- `m2_ep20_test_seed2.npz`: 영상 ID, 6개 헤드의 전체 확률과 클래스 코드

로컬 예측 파일은 `m2_videomae/predictions/`에 있습니다.

## 데이터 및 산출물 관리

모델 결과물은 팀 공유 드라이브의 `M2_VideoMAE_OUT` 폴더에 저장합니다.
실험별로 폴더를 구분하여 모델 가중치, 학습 설정, 학습 로그와 예측 결과를 보관합니다.

팀 규칙에 따라 코드와 문서만 Git으로 공유합니다.
AI Hub 원본 데이터와 파생 파일, 학습 가중치 및 예측·평가 산출물은
저장소에 포함하지 않습니다.
