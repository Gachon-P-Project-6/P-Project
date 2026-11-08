"""
M3 상황 추출 - YOLO 학습 데이터 만들기 (make_yolo_data.py)

학습 영상(F1, F2)과 개발 영상에서 라벨이 있는 프레임을 영상마다 10장씩 고르게 뽑아
이미지(jpg, 긴 변 1280)와 YOLO 라벨(txt: 클래스 cx cy w h, 0~1)을 만든다.
    data_F1.yaml: F1 영상으로 학습, 개발 영상으로 검증  → 이 모델로 F2 영상을 탐지
    data_F2.yaml: F2 영상으로 학습, 개발 영상으로 검증  → 이 모델로 F1 영상을 탐지
테스트 영상은 쓰지 않는다.

사용법 (P-Project 폴더에서, check_frames.py로 프레임 번호를 확인한 뒤):
    python situation/make_yolo_data.py --place 회전교차로      # 받아 둔 zip만으로 먼저 시험
    python situation/make_yolo_data.py                         # TS 영상 4개를 모두 받은 뒤 전체
결과:
    situation/yolo_data/images, labels, F1.txt, F2.txt, dev.txt, data_F1.yaml, data_F2.yaml
이미 만든 영상은 건너뛰므로 멈춰도 다시 실행하면 이어서 한다. AI Hub 데이터라 GitHub에 올리지 않는다.
"""
import argparse, collections, os, sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import common as C


def pick(seqs, k):
    """라벨이 있는 프레임 번호 중 k장을 고른 간격으로"""
    seqs = sorted(seqs)
    if len(seqs) <= k:
        return seqs
    return [seqs[int((j + 0.5) * len(seqs) / k)] for j in range(k)]


def process_one(name, video, label, out, per_video, long_side, offset):
    import cv2
    fl = C.read_frame_labels(label)
    chosen = pick(fl, per_video)
    want = {s + offset: s for s in chosen}
    stats = collections.Counter()
    written = []
    with C.Video(*video) as v:
        # 라벨 이미지와 영상의 화면비가 다르면(예: 라벨 1646x926, 영상 1920x926) 박스가 어긋날 수 있어 영상째 뺀다.
        # 세로 1픽셀 차이 같은 것은 0~1 좌표로 바꾸면 영향이 없다.
        lw, lh = next(iter(fl.values()))["width"], next(iter(fl.values()))["height"]
        if abs(lw / lh - v.width / v.height) > 0.01 * (v.width / v.height):
            return name, [], collections.Counter({"(화면비가 달라 뺀 영상)": 1})
        for i, fr in v.frames(wanted=set(want)):
            s = want[i]
            lab = fl[s]
            W, H = lab["width"], lab["height"]
            h, w = fr.shape[:2]
            scale = long_side / max(h, w)
            if scale < 1:
                fr = cv2.resize(fr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            stem = f"{name}_{s:03d}"
            lines = []
            for cls, x1, y1, x2, y2 in C.boxes_of(lab):
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                lines.append(f"{C.CLASSES.index(cls)} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                             f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
                stats[cls] += 1
            C.imwrite(os.path.join(out, "images", stem + ".jpg"), fr)
            with open(os.path.join(out, "labels", stem + ".txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
            written.append(os.path.join(out, "images", stem + ".jpg"))
    return name, written, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=C.DATA_ROOT)
    ap.add_argument("--place", default="")
    ap.add_argument("--per-video", type=int, default=10)
    ap.add_argument("--long-side", type=int, default=1280)
    ap.add_argument("--offset", type=int, default=C.LABEL_OFFSET)
    ap.add_argument("--out", default=os.path.join(C.HERE, "yolo_data"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    splits, folds = C.load_splits("v1"), C.load_folds()   # YOLO는 v1 학습 세트로 학습
    group = lambda v: folds.get(v) if splits.get(v) == "train" else ("dev" if splits.get(v) == "dev" else None)
    vids = C.video_index(args.data, args.place, prefixes=("TS_",))
    names = sorted(v for v in vids if group(v))
    labels = C.label_index(args.data, args.place, set(names))
    names = [v for v in names if v in labels]
    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "labels"), exist_ok=True)

    done_path = os.path.join(args.out, "done.txt")
    done = {}
    if os.path.exists(done_path):
        with open(done_path, encoding="utf-8") as f:
            for line in f:
                v, *imgs = line.rstrip("\n").split("\t")
                done[v] = imgs
    todo = [v for v in names if v not in done]
    print(f"영상 {len(names)}개 (F1 {sum(group(v) == 'F1' for v in names)}, F2 {sum(group(v) == 'F2' for v in names)}, "
          f"dev {sum(group(v) == 'dev' for v in names)}) 중 {len(todo)}개 처리, 작업 {args.workers}개\n")

    total = collections.Counter()
    with open(done_path, "a", encoding="utf-8") as fd, ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, v, vids[v], labels[v], args.out, args.per_video, args.long_side, args.offset)
                for v in todo]
        for n, fut in enumerate(as_completed(futs)):
            name, written, stats = fut.result()
            done[name] = written
            total.update(stats)
            fd.write("\t".join([name] + written) + "\n")
            fd.flush()
            if (n + 1) % 100 == 0 or n + 1 == len(todo):
                print(f"  {n + 1}/{len(todo)}")

    for g in ("F1", "F2", "dev"):
        imgs = [p for v in names if group(v) == g for p in done.get(v, [])]
        with open(os.path.join(args.out, f"{g}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(imgs))
        print(f"{g}: 영상 {sum(group(v) == g for v in names)}개, 이미지 {len(imgs)}장")
    for g in ("F1", "F2"):
        with open(os.path.join(args.out, f"data_{g}.yaml"), "w", encoding="utf-8") as f:
            f.write(f"path: {args.out}\ntrain: {g}.txt\nval: dev.txt\nnames:\n")
            f.writelines(f"  {i}: {c}\n" for i, c in enumerate(C.CLASSES))
    if total:
        print("\n이번에 만든 박스 수:", dict(total.most_common()))
    print(f"결과: {args.out}")


if __name__ == "__main__":
    main()
