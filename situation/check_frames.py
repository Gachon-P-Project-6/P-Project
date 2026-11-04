"""
M3 상황 추출 - 원천 영상 점검과 프레임 번호 맞추기 (check_frames.py)

YOLO 학습 이미지는 mp4에서 직접 뽑으므로, 라벨의 프레임 번호(sequence_frame_number, 1부터)와
mp4 프레임 번호(0부터)가 정확히 맞아야 한다. 몇 프레임만 어긋나도 움직이는 차의 박스가 빗나간다.

확인 방법: 라벨이 있는 프레임마다 mp4 번호를 '라벨 번호 + c'(c = -3 ~ +3)로 바꿔 가며 사전학습 YOLO로 차량을 찾고,
라벨 차량 박스와 가장 잘 겹치는(IoU) c를 고른다. c가 common.LABEL_OFFSET(-1)에서 가장 높으면 정상.

사용법 (P-Project 폴더에서, 원천 영상 zip을 받은 뒤):
    python situation/check_frames.py                      # 받아 둔 TS zip에서 학습·개발 영상 8개
    python situation/check_frames.py --videos 20 --place 회전교차로
결과:
    화면: 영상 점검(fps, 프레임 수, 해상도 일치), 어긋남 c별 평균 IoU
    situation/check/*.jpg: 라벨 박스를 그린 확인용 그림 (영상마다 2장, 직접 눈으로 확인)
"""
import argparse, collections, os, random, sys

import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=C.DATA_ROOT)
    ap.add_argument("--place", default="", help="장소 이름 일부 (예: 회전교차로)")
    ap.add_argument("--videos", type=int, default=8)
    ap.add_argument("--frames-per-video", type=int, default=6)
    ap.add_argument("--weights", default="yolov8s.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--out", default=os.path.join(C.HERE, "check"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    import cv2
    from ultralytics import YOLO

    splits = C.load_splits()
    vids = C.video_index(args.data, args.place, prefixes=("TS_",))
    names = sorted(v for v in vids if splits.get(v) in ("train", "dev"))
    if not names:
        sys.exit("학습·개발 영상이 든 TS_차대차_영상 zip을 찾지 못했습니다. --data 경로를 확인하세요.")
    random.Random(args.seed).shuffle(names)
    names = names[:args.videos]
    labels = C.label_index(args.data, args.place, set(names))
    print(f"영상 zip 안 학습·개발 영상 {len(vids)}개 중 {len(names)}개 점검\n")

    model = YOLO(args.weights)
    os.makedirs(args.out, exist_ok=True)
    offsets = range(-3, 4)
    score = collections.defaultdict(list)
    info = collections.Counter()

    for n, name in enumerate(names):
        if name not in labels:
            info["프레임 라벨 없음"] += 1
            continue
        fl = C.read_frame_labels(labels[name])
        with C.Video(*vids[name]) as v:
            frames = dict(v.frames())
            info[f"fps {v.fps:g}"] += 1
            info[f"프레임 수 {len(frames)}"] += 1
            any_label = next(iter(fl.values()))
            info["해상도 일치" if (any_label["width"], any_label["height"]) == (v.width, v.height) else "해상도 다름"] += 1

            # 차량 박스가 있는 라벨 프레임 몇 장
            seqs = [s for s in sorted(fl) if any(b[0] == "vehicle" for b in C.boxes_of(fl[s]))]
            seqs = seqs[:: max(1, len(seqs) // args.frames_per_video)][:args.frames_per_video]
            for s in seqs:
                gt = [b[1:] for b in C.boxes_of(fl[s]) if b[0] == "vehicle"]
                for c in offsets:
                    i = s + c
                    if i not in frames:
                        continue
                    r = model.predict(frames[i], imgsz=args.imgsz, classes=[2, 5, 7], verbose=False)[0]
                    det = r.boxes.xyxy.cpu().numpy().tolist()
                    score[c].append(sum(max((C.iou(g, d) for d in det), default=0.0) for g in gt) / len(gt))

            # 확인용 그림 2장 (LABEL_OFFSET 기준)
            for s in seqs[:2]:
                i = s + C.LABEL_OFFSET
                if i not in frames:
                    continue
                img = frames[i].copy()
                for cls, x1, y1, x2, y2 in C.boxes_of(fl[s]):
                    cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(img, cls, (int(x1), max(15, int(y1) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                C.imwrite(os.path.join(args.out, f"{name}_seq{s:03d}.jpg"), img)
        print(f"  {n + 1}/{len(names)}")

    print("\n[영상 점검]", dict(info))
    print("\n[프레임 번호 어긋남 c별 평균 IoU]  mp4 번호 = 라벨 번호 + c")
    best = max(score, key=lambda c: sum(score[c]) / len(score[c])) if score else None
    for c in offsets:
        if score[c]:
            m = sum(score[c]) / len(score[c])
            print(f"  c = {c:+d}  IoU {m:.3f}  ({len(score[c])}장){'  ← 가장 높음' if c == best else ''}")
    if best is not None and sum(score[best]) / len(score[best]) < 0.3:
        print("\n가장 높은 IoU도 0.3 미만이라 판단할 수 없음. 확인용 그림을 직접 보고 --videos를 늘려 다시 실행")
    elif best is not None:
        print(f"\n현재 설정 LABEL_OFFSET = {C.LABEL_OFFSET:+d} → "
              + ("맞음" if best == C.LABEL_OFFSET else f"common.py의 LABEL_OFFSET을 {best:+d}로 바꿔야 함"))
    print(f"확인용 그림: {args.out}")


if __name__ == "__main__":
    main()
