"""단일 영상 M2 추론. 학습 템플릿의 best.pt/config.json을 사용한다."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_eval.dataset import ClipDataset, ELEMENTS, LabelSpace, MEAN, STD
from m2_videomae.decode_combinations import decode
from m2_videomae.model_multitask import MultiTaskVideoMAE


def preprocess_video(path, resize):
    """M1 추출과 동일한 구간 중앙 16장 → 높이224 → JPEG90 → 공통 전처리."""
    import cv2

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"영상을 열 수 없습니다: {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        n = 0
        while cap.grab():
            n += 1
    finally:
        cap.release()
    if n == 0:
        raise ValueError("읽을 수 있는 영상 프레임이 없습니다.")
    indices = [min(n - 1, int((k + 0.5) * n / 16)) for k in range(16)]
    wanted = set(indices)
    frames = {}
    # _load_frame은 라벨을 사용하지 않는다. 학습과 동일한 크기 조정 코드를 재사용한다.
    transform = ClipDataset.__new__(ClipDataset)
    transform.size, transform.resize = 224, resize
    cap = cv2.VideoCapture(str(path))
    try:
        for index in range(max(indices) + 1):
            if not cap.grab():
                break
            if index not in wanted:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"프레임 읽기 실패: {index}")
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (int(round(w * 224 / h)), 224), interpolation=cv2.INTER_AREA)
            ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise ValueError(f"JPEG 변환 실패: {index}")
            frames[index] = transform._load_frame(io.BytesIO(encoded.tobytes()))
    finally:
        cap.release()
    if set(frames) != wanted:
        raise ValueError("샘플링한 프레임을 모두 읽지 못했습니다.")
    x = np.stack([frames[i] for i in indices])
    x = ((x - MEAN) / STD).transpose(0, 3, 1, 2).astype(np.float32)
    return torch.from_numpy(x).unsqueeze(0), {
        "num_frames": 16, "size": 224, "resize": resize,
        "sampling": "16_segment_midpoints", "source_frame_count": n,
        "source_fps": fps if np.isfinite(fps) and fps > 0 else None,
        "source_frame_indices": indices, "intermediate_jpeg_quality": 90,
    }


def build_result(probabilities, ls, use_decode=False, type_weight=None):
    """원본 확률과 최종 순위를 구분하고 상위 3개 유형별 원본 코드 조합을 반환한다."""
    classes = {**ls.elements, "type": ls.types, "pov": [1, 3]}
    for task in (*ELEMENTS, "type", "pov"):
        p = np.asarray(probabilities[task])
        if p.shape != (1, len(classes[task])) or not np.isfinite(p).all():
            raise ValueError(f"잘못된 헤드 출력: {task}")
        if np.any((p < 0) | (p > 1)) or not np.allclose(p.sum(1), 1, atol=1e-5):
            raise ValueError(f"잘못된 헤드 확률: {task}")
    def mapping(task):
        return {str(c): float(p) for c, p in zip(classes[task], probabilities[task][0])}
    scores = probabilities['type']
    best = None
    if use_decode:
        if type_weight is None:
            raise ValueError("조합 디코딩에는 유형 가중치가 필요합니다.")
        scores, best = decode(probabilities, ls, type_weight)
    top3 = []
    for index in np.argsort(-scores[0], kind='stable')[:3]:
        code = ls.types[index]
        item = {"type": int(code), "rate_A": float(ls.rate_A[code])}
        item['score' if use_decode else 'prob'] = float(scores[0, index])
        if use_decode:
            combo = ls.combos[best[0, index]]
            item['combination'] = {task: int(value) for task, value in zip(ELEMENTS, combo)}
        top3.append(item)
    result = {
        "type_probs": mapping('type'),
        "head_probs": {task: mapping(task) for task in (*ELEMENTS, 'pov')},
        "top3": top3,
        "decoding": {"enabled": use_decode, "type_weight": type_weight if use_decode else None,
                     "score_semantics": "normalized_combination_score" if use_decode else "raw_type_softmax",
                     "label_space_source": ls.d.get('source'), "valid_combination_count": len(ls.combos)},
    }
    if use_decode:
        result['decoded_type_scores'] = {str(c): float(p) for c, p in zip(ls.types, scores[0])}
    return result


class VideoModel:
    """모델을 한 번 불러오고 run()으로 영상별 JSON 호환 딕셔너리를 반환한다."""
    def __init__(self, name='m2_ep20', seed=1, checkpoint=None, device='auto', no_amp=False,
                 label_space=None):
        start = time.perf_counter()
        self.path = Path(checkpoint).resolve() if checkpoint else ROOT / 'm2_videomae' / 'runs' / f'{name}_seed{seed}' / 'best.pt'
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        with self.path.with_name('config.json').open(encoding='utf-8') as f:
            self.train_config = json.load(f)
        self.ls = LabelSpace.load(str(label_space) if label_space else None)
        self.device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device)
        self.amp = self.device.type == 'cuda' and not no_amp
        # 표준 출력은 JSON용으로 유지하고 모델 로딩 로그는 표준 오류로 보낸다.
        with redirect_stdout(sys.stderr):
            self.model = MultiTaskVideoMAE(self.ls, checkpoint=self.train_config['checkpoint'])
        state = torch.load(self.path, map_location='cpu', weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        self.load_s = time.perf_counter() - start

    def run(self, video_path, use_decode=False, type_weight=None):
        if use_decode and (type_weight is None or not np.isfinite(type_weight) or not 0 <= type_weight <= 1):
            raise ValueError("조합 디코딩 가중치는 0~1로 지정하세요.")
        start = time.perf_counter()
        x, preprocessing = preprocess_video(video_path, self.train_config['resize'])
        prepared = time.perf_counter()
        with torch.inference_mode():
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.amp):
                outputs = self.model(pixel_values=x.to(self.device))
            probabilities = {task: torch.softmax(value.float(), dim=-1).cpu().numpy() for task, value in outputs.items()}
        inferred = time.perf_counter()
        result = build_result(probabilities, self.ls, use_decode, type_weight)
        result.update({
            'video_name': Path(video_path).stem,
            'model': {'name': self.train_config['name'], 'seed': self.train_config['seed'],
                      'checkpoint': str(self.path), 'device': str(self.device), 'amp': self.amp},
            'preprocessing': preprocessing,
            'timing': {'model_load_s': round(self.load_s, 4),
                       'preprocess_s': round(prepared - start, 4),
                       'inference_s': round(inferred - prepared, 4),
                       'total_s': round(time.perf_counter() - start, 4)},
        })
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True, type=Path, help='추론할 영상 파일 경로')
    parser.add_argument('--name', default='m2_ep20', help='학습 실험 이름')
    parser.add_argument('--seed', type=int, default=1, help='사용할 학습 시드')
    parser.add_argument('--checkpoint', type=Path, help='best.pt 경로. 같은 폴더의 config.json 사용')
    parser.add_argument('--label-space', type=Path, help='학습 때 사용한 label_space.json')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto', help='추론 장치. 기본값은 자동 선택')
    parser.add_argument('--no-amp', action='store_true', help='혼합 정밀도 추론 비활성화')
    parser.add_argument('--decode', action='store_true', help='조합 제한 디코딩 적용')
    parser.add_argument('--type-weight', type=float, help='조합 점수의 유형 가중치: 0~1')
    parser.add_argument('--out', type=Path, help='결과 JSON 저장 경로. 생략하면 화면에 출력')
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f'영상 파일이 없습니다: {args.video}')
    if args.decode != (args.type_weight is not None):
        parser.error('--decode와 --type-weight를 함께 지정하세요.')
    if args.type_weight is not None and (not np.isfinite(args.type_weight) or not 0 <= args.type_weight <= 1):
        parser.error('--type-weight는 0~1이어야 합니다.')
    if args.out and args.out.exists():
        parser.error('기존 출력 파일이 있습니다. 새 --out 경로를 지정하세요.')
    model = VideoModel(args.name, args.seed, args.checkpoint, args.device, args.no_amp, args.label_space)
    result = model.run(args.video, args.decode, args.type_weight)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('x', encoding='utf-8') as f:
            f.write(text + '\n')
        print(f'저장: {args.out}', file=sys.stderr)
    else:
        if hasattr(sys.stdout, 'reconfigure'):
            sys.stdout.reconfigure(encoding='utf-8')
        print(text)


if __name__ == '__main__':
    main()
