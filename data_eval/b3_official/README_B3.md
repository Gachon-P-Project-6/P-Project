# B3: AI Hub 공식 방식 재현

계획서 6.1의 B3 = "공식 방식 재현: 4개 요소를 모델 4개로 따로 분류해 조합". 가장 직접적인 벤치마크다.

## 방식

1. 4개 요소(사고 장소, 장소 특징, A 진행, B 진행)마다 VideoMAE 분류 모델을 **따로** 학습한다 (`train_element.py`).
2. 요소마다 1위 값을 골라 조합하고, 학습 데이터의 '조합 → 유형' 표에서 유형을 찾는다 (`combine.py`).
3. 조합이 학습 데이터에 없으면 유형 = -1로 둔다. 공식 방식의 약점인 '존재하지 않는 조합 출력'이 `evaluate.py`의 `존재하지 않는 출력` 지표로 측정된다.
4. 2·3위 유형과, 1위가 없는 조합일 때의 과실비율은 '학습 데이터에 있는 조합 중 요소 확률의 곱이 가장 큰 것'으로 채운다.

## 공정한 비교 조건 (계획서 6.1)

- 입력: 같은 프레임(`frames/`, 영상당 16장), 같은 분할(`splits/v1`), 같은 전처리(224×224, 좌우 반전 없음, 밝기·대비 증강)
- 모델: M2(제안 방법)와 **같은 VideoMAE 사전학습 가중치** (`--checkpoint`)
- 예산: 4개 모델 **각각** M2와 같은 에폭 수·학습률 탐색 범위. 10주차 1차 점검에서 팀이 정한 값으로 `--epochs`, `--lr`을 맞춘다.
- 모델 선택: 개발 세트 정확도가 가장 높은 에폭. 테스트는 12/1 이후 한 번만.

## 실행 (GPU PC에서, m1_데이터평가 폴더 기준)

### 1. 설치 (처음 한 번)
```
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install transformers pillow numpy
```
`cu121`은 GPU PC의 CUDA 버전에 맞게 바꾼다 (pytorch.org의 설치 안내 참고).

### 2. 시험 실행 (영상 64개, 1에폭: 코드가 도는지만 확인)
```
python b3_official/train_element.py --element place --limit 64 --epochs 1
```
메모리 부족(CUDA out of memory)이 나면 `--batch 2 --accum 8` 또는 `--grad-ckpt`를 붙인다.

### 3. 본 학습 (요소 4개 × 시드 3개 = 12번)
```
run_b3.bat
```
또는 하나씩:
```
python b3_official/train_element.py --element place   --seed 1
python b3_official/train_element.py --element feature --seed 1
python b3_official/train_element.py --element a       --seed 1
python b3_official/train_element.py --element b       --seed 1
```

### 4. 조합 + 채점 (개발 세트)
```
python b3_official/combine.py --split dev --seed 1
python evaluate.py --pred predictions/b3_dev_seed1.csv --split dev --out results/b3_dev_seed1
```

### 5. 테스트 (12/1 이후, 모든 방법 확정 후 한 번만)
```
python b3_official/train_element.py --element place --seed 1 --predict-only --predict-test
(feature, a, b도 같은 방법)
python b3_official/combine.py --split test --seed 1
python evaluate.py --pred predictions/b3_test_seed1.csv --split test --out results/b3_test_seed1
```

## 결과 파일

- `runs/b3/<요소>_seed<시드>/best.pt`: 모델 가중치 (약 350MB, GitHub에 올리지 않음)
- `runs/b3/<요소>_seed<시드>/log.csv`: 에폭별 손실·개발 정확도
- `runs/b3/<요소>_seed<시드>/probs_dev.npz`, `probs_test.npz`: 요소별 확률
- `predictions/b3_<split>_seed<시드>.csv`: 평가용 예측 파일

## 예상 시간

VideoMAE-base, 학습 영상 4,210개, 10에폭 기준으로 12GB GPU에서 요소 하나에 수 시간이 걸릴 수 있다 (실측 전 추정). 시험 실행(2단계)에서 1에폭 시간을 재고 전체 일정을 다시 계산한다.

## 참고

- **실행 확인 (10/28, 노트북 CPU):** 영상 8개, 1에폭으로 학습부터 확률 저장까지 정상 동작했다(0.6분). GPU PC에서도 2단계 시험 실행을 먼저 해서 1에폭 시간을 잰다.
- **VideoMAE 가중치 보정:** 최신 transformers(5.x)는 저장 파일의 어텐션 bias(`q_bias`, `v_bias`)를 불러오지 못한다(불러오기 표에 UNEXPECTED / MISSING으로 나옴). `train_element.py`는 불러온 직후 `videomae_utils.fix_videomae_qv_bias()`로 12개 층을 모두 보정한다. 실행 중 `[videomae] 어텐션 bias 보정: 12/12개 층`이 나오면 정상이다. **M2(제안 방법)와 B1·B4도 같은 보정을 해야 공정한 비교가 된다.**
- 사전학습 가중치는 기본값 Kinetics-400(`MCG-NJU/videomae-base-finetuned-kinetics`)이다. M2가 SSv2를 쓰면 `--checkpoint MCG-NJU/videomae-base-finetuned-ssv2`로 맞춘다.
