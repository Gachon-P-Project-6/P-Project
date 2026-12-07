"""
M3 상황 추출 - 사전학습 YOLO와 추가 학습 YOLO 비교 (compare_pretrained.py)

계획서 6.1 상황 추출 기준선: '객체 탐지는 추가 학습 없이 사전학습 YOLO를 그대로 쓴 결과와 비교한다.
사전학습 모델에는 횡단보도 같은 클래스가 없으므로 두 모델에 공통으로 있는 차량, 보행자, 이륜차, 자전거, 신호등 클래스로 비교한다.'

- 평가 이미지: yolo_data/dev.txt (개발 영상의 프레임 라벨 이미지, F1·F2 모델 모두 학습에 쓰지 않음)
- 공통 클래스 5종으로 정답과 예측을 바꾼 뒤, 공통 클래스마다 NMS를 다시 하고 채점한다
    우리 9종: vehicle → 차량, pedestrian → 보행자, two-wheeled-vehicle → 이륜차, bike → 자전거,
              traffic-light-green/red/etc → 신호등 (색 구분 없이 합침), crosswalk·traffic-sign은 뺌
    COCO 80종: car·bus·truck → 차량, person → 보행자, motorcycle → 이륜차, bicycle → 자전거, traffic light → 신호등
- 지표: 정밀도·재현율(평균 F1이 가장 높은 확신도 문턱에서), mAP@0.5, mAP@0.5:0.95 (ultralytics ap_per_class)
- 모든 모델에 같은 입력 크기(1280), 같은 확신도 하한(0.001), 같은 NMS(IoU 0.7)를 쓴다

사용법 (P-Project 폴더에서, GPU 권장, 몇 분):
    python situation/compare_pretrained.py
결과:
    화면 표와 situation/out/compare_pretrained.json (집계만)
"""
import argparse, json, os, sys, time

import numpy as np

import common as C

COMMON = ["vehicle", "pedestrian", "two-wheeled-vehicle", "bike", "traffic-light"]
OURS_TO_COMMON = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 4, 6: 4}            # 7 crosswalk, 8 traffic-sign 제외
COCO_TO_COMMON = {2: 0, 5: 0, 7: 0, 0: 1, 3: 2, 1: 3, 9: 4}
IOUV = np.linspace(0.5, 0.95, 10)


def iou_matrix(a, b):
    """a (n,4), b (m,4) xyxy → (n,m)"""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(pred_box, pred_cls, gt_box, gt_cls):
    """ultralytics DetectionValidator.match_predictions와 같은 방식. (예측 수, 10) 참/거짓"""
    tp = np.zeros((len(pred_box), len(IOUV)), bool)
    if not len(pred_box) or not len(gt_box):
        return tp
    iou = iou_matrix(gt_box, pred_box) * (gt_cls[:, None] == pred_cls[None, :])
    for i, t in enumerate(IOUV):
        g, p = np.nonzero(iou >= t)
        if not len(g):
            continue
        m = np.stack([g, p, iou[g, p]], 1)
        m = m[m[:, 2].argsort()[::-1]]
        m = m[np.unique(m[:, 1], return_index=True)[1]]
        m = m[np.unique(m[:, 0], return_index=True)[1]]
        tp[m[:, 1].astype(int), i] = True
    return tp


def nms_per_class(box, score, cls, iou_thr=0.7):
    import torch
    from torchvision.ops import batched_nms
    if not len(box):
        return np.zeros(0, int)
    keep = batched_nms(torch.tensor(box, dtype=torch.float32), torch.tensor(score, dtype=torch.float32),
                       torch.tensor(cls), iou_thr)
    return keep.numpy()


def read_gt(img_path, W, H):
    lab = img_path.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep).rsplit(".", 1)[0] + ".txt"
    box, cls = [], []
    if os.path.exists(lab):
        for line in open(lab, encoding="utf-8"):
            v = line.split()
            if len(v) != 5 or int(v[0]) not in OURS_TO_COMMON:
                continue
            cx, cy, w, h = (float(x) for x in v[1:])
            box.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
            cls.append(OURS_TO_COMMON[int(v[0])])
    return np.array(box, float).reshape(-1, 4), np.array(cls, int)


def evaluate(weights, imgs, mapping, args):
    from ultralytics import YOLO
    from ultralytics.utils.metrics import ap_per_class
    model = YOLO(weights)
    keep_cls = sorted(mapping)
    stats = {"tp": [], "conf": [], "pred_cls": [], "target_cls": []}
    t0 = time.time()
    for k in range(0, len(imgs), args.batch):
        chunk = imgs[k:k + args.batch]
        for path, r in zip(chunk, model.predict(chunk, imgsz=args.imgsz, conf=0.001, iou=0.7, max_det=300,
                                                 classes=keep_cls, verbose=False)):
            H, W = r.orig_shape
            gb, gc = read_gt(path, W, H)
            b = r.boxes.xyxy.cpu().numpy(); s = r.boxes.conf.cpu().numpy()
            c = np.array([mapping[int(x)] for x in r.boxes.cls.cpu().numpy()], int)
            keep = nms_per_class(b, s, c)          # 신호등 색 3종을 합친 뒤 겹치는 박스 정리
            b, s, c = b[keep], s[keep], c[keep]
            stats["tp"].append(match(b, c, gb, gc)); stats["conf"].append(s)
            stats["pred_cls"].append(c); stats["target_cls"].append(gc)
        if (k // args.batch) % 50 == 0:
            print(f"  {os.path.basename(weights)}: {min(k + args.batch, len(imgs))}/{len(imgs)}", flush=True)
    st = {k: np.concatenate(v, 0) for k, v in stats.items()}
    res = ap_per_class(st["tp"], st["conf"], st["pred_cls"], st["target_cls"], names={i: n for i, n in enumerate(COMMON)})
    tp, fp, p, r, f1, ap, ucls = res[:7]
    per = {}
    for j, c in enumerate(ucls):
        per[COMMON[int(c)]] = {"n": int((st["target_cls"] == c).sum()), "P": float(p[j]), "R": float(r[j]),
                               "AP50": float(ap[j, 0]), "AP50_95": float(ap[j].mean())}
    return {"weights": os.path.basename(os.path.dirname(os.path.dirname(weights))) or weights,
            "P": float(p.mean()), "R": float(r.mean()), "mAP50": float(ap[:, 0].mean()), "mAP50_95": float(ap.mean()),
            "per_class": per, "sec": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=os.path.join(C.HERE, "yolo_data", "dev.txt"))
    ap.add_argument("--pretrained", default=os.path.join(C.PROJECT, "yolov8s.pt"))
    ap.add_argument("--ours", nargs="+", default=[os.path.join(C.HERE, "runs", f, "weights", "best.pt") for f in ("F1", "F2")])
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(C.HERE, "out", "compare_pretrained.json"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    imgs = [l.strip() for l in open(args.images, encoding="utf-8") if l.strip()]
    if args.limit:
        imgs = imgs[:args.limit]
    print(f"평가 이미지 {len(imgs)}장, 공통 클래스 {COMMON}\n")
    results = {"사전학습 (COCO)": evaluate(args.pretrained, imgs, COCO_TO_COMMON, args)}
    for w in args.ours:
        name = "추가 학습 " + os.path.basename(os.path.dirname(os.path.dirname(w)))
        results[name] = evaluate(w, imgs, OURS_TO_COMMON, args)

    print(f"\n{'모델':18s} {'정밀도':>7s} {'재현율':>7s} {'mAP50':>7s} {'mAP50-95':>9s}  시간")
    for n, r in results.items():
        print(f"{n:18s} {r['P']:7.3f} {r['R']:7.3f} {r['mAP50']:7.3f} {r['mAP50_95']:9.3f}  {r['sec']}초")
    print("\n클래스별 AP50 (정답 박스 수)")
    print(f"{'클래스':22s} " + " ".join(f"{n[:14]:>16s}" for n in results))
    for c in COMMON:
        cells = []
        for r in results.values():
            pc = r["per_class"].get(c)
            cells.append(f"{pc['AP50']:.3f} ({pc['n']})" if pc else "-")
        print(f"{c:22s} " + " ".join(f"{x:>16s}" for x in cells))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"images": len(imgs), "imgsz": args.imgsz, "classes": COMMON, "results": results},
              open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n저장: {args.out}")


if __name__ == "__main__":
    main()
