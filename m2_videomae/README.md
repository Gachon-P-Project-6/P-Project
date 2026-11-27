# M2: Multi-task VideoMAE

VideoMAE 백본을 공유하고 6개 분류 헤드로 각 과제를 학습하는 모델입니다.

## 코드 구성

- `model_multitask.py`: VideoMAE 백본과 6개 분류 헤드 정의
- `train_multitask_template.py`: 학습, 개발 세트 검증, 예측 결과 저장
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

## 데이터 및 산출물 관리

모델 결과물은 팀 공유 드라이브의 `M2_VideoMAE_OUT` 폴더에 저장합니다.
실험별로 폴더를 구분하여 모델 가중치, 학습 설정, 학습 로그와 예측 결과를 보관합니다.

팀 규칙에 따라 코드와 문서만 Git으로 공유합니다.
AI Hub 원본 데이터와 파생 파일, 학습 가중치 및 예측·평가 산출물은
저장소에 포함하지 않습니다.
