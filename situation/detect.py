"""
M3 상황 추출 - 탐지와 추적 (detect.py)

영상을 5fps(15fps 영상에서 3프레임마다)로 읽어 YOLO로 탐지하고 ByteTrack으로 추적한 뒤 det.jsonl에 영상 1개당 1줄로 저장한다.
프레임 이미지는 저장하지 않는다.

탐지 박스는 모두 저장하고, 추적기가 이어 붙인 박스에만 track_id를 단다(나머지는 -1).
(11/9 수정) 처음에는 ultralytics의 model.track() 결과를 그대로 저장했는데, 이 함수는 추적이 확정된 박스만 남기고
새 트랙이 확정되기 전 프레임은 박스를 통째로 숨긴다. 그래서 신호등·횡단보도처럼 작거나 화면에서 빨리 지나가는 물체가
대부분 사라졌다 (dev 30개 영상 라벨 신호등 재현율: 저장본 31.5%, 추적 없이 탐지 80.8%).

- 사전학습 모델(yolov8s.pt, COCO): 기준선. 차량·보행자·이륜차·자전거·신호등(색 구분 없음)만 나온다.
- 우리가 학습한 모델(runs/F1/weights/best.pt 등): 9종 클래스가 그대로 나온다.
- 교차 적합: 학습 영상 중 F1 영상은 F2 모델로, F2 영상은 F1 모델로 탐지한다(--fold-of-model).
  개발·테스트 영상은 F1 모델로 탐지한다.

사용법 (P-Project 폴더에서):
    python situation/detect.py --split dev --limit 10                       # 사전학습 모델로 개발 영상 10개
    python situation/detect.py --split train --fold F2 --weights situation/runs/F1/weights/best.pt --fold-of-model F1
결과:
    situation/det/<이름>.jsonl   (이미 처리한 영상은 건너뛰므로 멈춰도 이어서 실행 가능)
"""
import argparse, json, os, sys, time

import common as C


def detect_video(model, track_cfg, v, imgsz=1280, conf=0.1, target_fps=5.0):
    """영상 1개 탐지·추적 → det.jsonl 한 줄의 본문 (video_name 등 기록용 키 제외). v는 common.Video와 같은 모양"""
    from ultralytics.trackers.byte_tracker import BYTETracker
    coco = len(model.names) == 80
    step = max(1, round(v.fps / target_fps))
    frames = []
    tracker = BYTETracker(args=track_cfg)   # 영상마다 새 추적기
    for i, fr in v.frames(step=step):
        r = model.predict(fr, imgsz=imgsz, conf=conf, verbose=False)[0]
        det = r.boxes.cpu().numpy()
        tracks = tracker.update(det, fr)
        tid = {int(t[-1]): int(t[4]) for t in tracks}   # 탐지 번호 → 트랙 id
        boxes = []
        for j, b in enumerate(r.boxes):
            c = int(b.cls)
            name_c = C.COCO_TO_OURS.get(c) if coco else model.names[c]
            if name_c is None:
                continue
            boxes.append({"xyxy": [round(x, 1) for x in b.xyxy[0].tolist()], "cls": name_c,
                          "score": round(float(b.conf), 3), "track_id": tid.get(j, -1)})
        frames.append({"idx": i, "t": round(i / v.fps, 3), "boxes": boxes})
    return {"src_fps": v.fps, "step": step, "width": v.width, "height": v.height, "frames": frames}


def tracker_config(name="bytetrack.yaml"):
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml
    return IterableSimpleNamespace(**YAML.load(check_yaml(name)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=C.DATA_ROOT)
    ap.add_argument("--place", default="")
    ap.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    ap.add_argument("--fold", choices=["F1", "F2"], help="학습 영상 중 이 겹만 (교차 적합용)")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--weights", default="yolov8s.pt")
    ap.add_argument("--fold-of-model", default="pretrained", help="기록용: 이 모델을 학습한 겹 (F1 / F2 / pretrained)")
    ap.add_argument("--target-fps", type=float, default=5.0)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    C.guard_split(args.split, args.allow_test)

    from ultralytics import YOLO

    # YOLO 단계는 v1 분할 기준 (YOLO를 v1 학습 세트로 학습했으므로, v1 개발 영상만 F1 모델로 탐지해야 그 영상을 안 본 모델이 된다)
    splits = C.load_splits("v1")
    track_cfg = tracker_config(args.tracker)
    prefixes = ("VS_",) if args.split == "test" else ("TS_",)
    vids = C.video_index(args.data, args.place, prefixes)
    names = sorted(v for v in vids if splits.get(v) == args.split)
    if args.fold:
        folds = C.load_folds()
        names = [v for v in names if folds.get(v) == args.fold]
    if args.limit:
        names = names[:args.limit]
    if not names:
        sys.exit("처리할 영상이 없습니다. zip 경로와 --split, --fold를 확인하세요.")

    model = YOLO(args.weights)
    coco = len(model.names) == 80
    out = args.out or os.path.join(C.HERE, "det", f"{args.split}{'_' + args.fold if args.fold else ''}_{args.fold_of_model}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = set()
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            done = {json.loads(l)["video_name"] for l in f if l.strip()}
    todo = [v for v in names if v not in done]
    print(f"{args.split} 영상 {len(names)}개 중 {len(todo)}개 처리 (모델: {args.weights}, {'COCO' if coco else '9종'})\n")

    times = []
    with open(out, "a", encoding="utf-8") as fo:
        for n, name in enumerate(todo):
            t0 = time.time()
            with C.Video(*vids[name]) as v:
                body = detect_video(model, track_cfg, v, args.imgsz, args.conf, args.target_fps)
            rec = {"video_name": name, "fold_model": args.fold_of_model, "weights": os.path.basename(args.weights), **body}
            dt = time.time() - t0
            rec["elapsed_s"] = round(dt, 2)
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fo.flush()
            times.append(dt)
            if (n + 1) % 10 == 0 or n + 1 == len(todo):
                print(f"  {n + 1}/{len(todo)}  영상당 평균 {sum(times) / len(times):.1f}초")

    if times:
        print(f"\n영상 1개 처리 시간: 평균 {sum(times) / len(times):.1f}초, 최대 {max(times):.1f}초 (꺼내기·디코딩 포함)")
    print(f"결과: {out}")


if __name__ == "__main__":
    main()
