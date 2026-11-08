"""
M3 상황 추출 - 탐지와 추적 (detect.py)

영상을 5fps(15fps 영상에서 3프레임마다)로 읽어 YOLO로 탐지하고 ByteTrack으로 추적한 뒤 det.jsonl에 영상 1개당 1줄로 저장한다.
프레임 이미지는 저장하지 않는다.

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

    splits = C.load_splits("v1" if args.fold else C.SPLIT_VERSION)   # --fold(교차 탐지)는 v1 학습 세트 기준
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
                step = max(1, round(v.fps / args.target_fps))
                frames = []
                for k, (i, fr) in enumerate(v.frames(step=step)):
                    # 첫 프레임에서 추적기를 새로 만들고(persist=False), 이후 프레임은 이어서 추적
                    r = model.track(fr, imgsz=args.imgsz, conf=args.conf, tracker=args.tracker,
                                    persist=k > 0, verbose=False)[0]
                    boxes = []
                    for b in r.boxes:
                        c = int(b.cls)
                        name_c = C.COCO_TO_OURS.get(c) if coco else model.names[c]
                        if name_c is None:
                            continue
                        boxes.append({"xyxy": [round(x, 1) for x in b.xyxy[0].tolist()], "cls": name_c,
                                      "score": round(float(b.conf), 3),
                                      "track_id": int(b.id) if b.id is not None else -1})
                    frames.append({"idx": i, "t": round(i / v.fps, 3), "boxes": boxes})
                rec = {"video_name": name, "fold_model": args.fold_of_model, "weights": os.path.basename(args.weights),
                       "src_fps": v.fps, "step": step, "width": v.width, "height": v.height, "frames": frames}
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
