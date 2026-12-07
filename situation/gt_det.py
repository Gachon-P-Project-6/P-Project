"""
M3 상황 추출 - 오류 분해용 '정답 박스 탐지 파일' (gt_det.py)

설계 12.1 오류 분해: 같은 특징·분류기를 정답 박스(프레임 라벨)와 YOLO 박스에 각각 적용해
탐지 오류와 규칙·분류기 오류를 나눈다. 이 스크립트는 프레임 라벨을 det.jsonl과 같은 형식으로 바꾼다.

- 프레임: YOLO 탐지 파일과 같은 프레임(5fps)을 쓴다. 라벨은 영상 150프레임 중 약 120프레임에 있으므로
  해당 프레임에 라벨이 없으면 ±2프레임 안의 가장 가까운 라벨 프레임을 쓴다.
- 점수는 1.0, 추적은 detect.py와 같은 ByteTrack (라벨에는 객체 ID가 없다).
- 좌표는 라벨 해상도에서 영상 해상도로 바꾼다.

사용법 (P-Project 폴더에서, detect.py 교차 탐지가 끝난 뒤):
    python situation/gt_det.py
    python situation/features.py --det situation/det_gt/gt.jsonl --out situation/features_gt.csv
    python situation/train_attrs.py --features situation/features_gt.csv --out situation/out/gt --models situation/models/gt
결과:
    situation/det_gt/gt.jsonl   (라벨에서 나온 값이라 GitHub에 올리지 않음)
"""
import argparse, json, os, sys, zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import common as C

NEAR = (0, -1, 1, -2, 2)   # 라벨 프레임이 없을 때 찾아볼 차이 (가까운 순)


def read_zip(zip_path, need):
    """zip 하나 → {영상: {seq: (라벨 W, H, [(클래스, x1, y1, x2, y2)])}} (need에 있는 영상만)"""
    out = {}
    with zipfile.ZipFile(zip_path) as z:
        for m in z.namelist():
            v = m.split("/")[0]
            if not m.endswith(".json") or v not in need:
                continue
            d = json.loads(z.read(m).decode("utf-8-sig"))
            out.setdefault(v, {}).setdefault(d["sequence_frame_number"], (d["width"], d["height"], C.boxes_of(d)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=C.DATA_ROOT)
    ap.add_argument("--det", nargs="+", default=[os.path.join(C.HERE, "det", f) for f in
                                                  ("train_F1_F2.jsonl", "train_F2_F1.jsonl", "dev_F1.jsonl")])
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--out", default=os.path.join(C.HERE, "det_gt", "gt.jsonl"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml
    track_cfg = IterableSimpleNamespace(**YAML.load(check_yaml(args.tracker)))

    # 학습·개발 영상만 (테스트 라벨은 읽지 않는다)
    splits = C.load_splits()
    meta = {}
    for path in args.det:
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if splits.get(r["video_name"]) in ("train", "dev"):
                    meta[r["video_name"]] = {k: r[k] for k in ("src_fps", "step", "width", "height")} | \
                                            {"idx": [fr["idx"] for fr in r["frames"]]}
    zips = C._zips(args.data, ("TL_", "VL_"), "이미지")
    lab = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for part in ex.map(read_zip, zips, [set(meta)] * len(zips)):
            for v, d in part.items():
                for s, x in d.items():
                    lab.setdefault(v, {}).setdefault(s, x)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    n_fr = n_hit = 0
    with open(args.out, "w", encoding="utf-8") as fo:
        for v in sorted(meta):
            if v not in lab:
                continue
            m, L = meta[v], lab[v]
            W, H = m["width"], m["height"]
            tracker = BYTETracker(args=track_cfg)
            frames = []
            for i in m["idx"]:
                s0 = i - C.LABEL_OFFSET
                s = next((s0 + d for d in NEAR if s0 + d in L), None)
                n_fr += 1
                rows, names = [], []
                if s is not None:
                    n_hit += 1
                    lw, lh, bs = L[s]
                    for c, x1, y1, x2, y2 in bs:
                        rows.append([x1 * W / lw, y1 * H / lh, x2 * W / lw, y2 * H / lh, 1.0, C.CLASSES.index(c)])
                        names.append(c)
                det = Boxes(np.array(rows, dtype=np.float32).reshape(-1, 6), (H, W))
                tracks = tracker.update(det, None)
                tid = {int(t[-1]): int(t[4]) for t in tracks}
                frames.append({"idx": i, "t": round(i / m["src_fps"], 3),
                               "boxes": [{"xyxy": [round(x, 1) for x in r[:4]], "cls": c, "score": 1.0,
                                          "track_id": tid.get(j, -1)} for j, (r, c) in enumerate(zip(rows, names))]})
            fo.write(json.dumps({"video_name": v, "fold_model": "gt", "weights": "labels", "src_fps": m["src_fps"],
                                 "step": m["step"], "width": W, "height": H, "frames": frames}, ensure_ascii=False) + "\n")
    print(f"영상 {sum(v in lab for v in meta)}개 / 탐지 파일 {len(meta)}개, 프레임 {n_fr}개 중 라벨 있음 {n_hit / n_fr:.1%}")
    print(f"결과: {args.out}")


if __name__ == "__main__":
    main()
