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

두 본 학습 실험의 `config.json`과 `log.csv`를 기준으로 정리했습니다.
성능은 조합 디코딩을 적용하지 않은 `type` 헤드의 개발 세트 Top-1 정확도입니다.
로그에 소수점 네 자리로 저장된 정확도를 백분율로 표시했습니다.

| 실험 이름 | 총 학습 에폭 | 초기 학습률 | Seed | 최고 Dev Top-1 | 최고 성능 에폭 | 마지막 에폭 Dev Top-1 | 학습·검증 누적 시간 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m2_baseline` | 10 | `5e-5` | 1 | 54.89% | 10 | 54.89% | 26.5분 |
| `m2_ep20` | 20 | `5e-5` | 1 | 60.00% | 13 | 58.89% | 47.6분 |

`best.pt`는 최고 Dev Top-1을 기록한 에폭의 가중치입니다.
따라서 `m2_ep20`의 저장된 최적 모델은 마지막 20에폭이 아닌 13에폭 모델입니다.
20에폭 실험의 최고 정확도는 10에폭 실험보다 5.11%p 높았습니다.
이는 개발 세트 결과이며 테스트 세트 성능은 이 표에 포함하지 않습니다.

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

## 데이터 및 산출물 관리

모델 결과물은 팀 공유 드라이브의 `M2_VideoMAE_OUT` 폴더에 저장합니다.
실험별로 폴더를 구분하여 모델 가중치, 학습 설정, 학습 로그와 예측 결과를 보관합니다.

팀 규칙에 따라 코드와 문서만 Git으로 공유합니다.
AI Hub 원본 데이터와 파생 파일, 학습 가중치 및 예측·평가 산출물은
저장소에 포함하지 않습니다.
