"""
M3 상황 추출 - YOLO 추가 학습 (train_yolo.py)

사전학습 YOLOv8s(COCO)를 한 겹(F1 또는 F2)의 프레임으로 미세조정한다. 겹마다 따로 실행한다.
GPU 한 장에서 몇 시간 걸리므로 켜 두고 기다린다. 중간에 멈추면 --resume으로 이어서 한다.

사용법 (P-Project 폴더에서, make_yolo_data.py 다음):
    python situation/train_yolo.py --fold F1
    python situation/train_yolo.py --fold F2
    python situation/train_yolo.py --fold F1 --resume
시간이 부족할 때 (설계의 축소안): --imgsz 960 --epochs 10
결과:
    situation/runs/F1/weights/best.pt, situation/runs/F2/weights/best.pt
"""
import argparse, os, sys

import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", choices=["F1", "F2"], required=True)
    ap.add_argument("--data-dir", default=os.path.join(C.HERE, "yolo_data"))
    ap.add_argument("--model", default="yolov8s.pt")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=float, default=0.8, help="정수면 배치 크기, 0~1이면 GPU 메모리 비율로 자동")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--project", default=os.path.join(C.HERE, "runs"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    from ultralytics import YOLO

    project = args.project
    if args.resume:
        YOLO(os.path.join(project, args.fold, "weights", "last.pt")).train(resume=True)
        return
    data = os.path.join(args.data_dir, f"data_{args.fold}.yaml")
    if not os.path.exists(data):
        sys.exit(f"{data}가 없습니다. make_yolo_data.py를 먼저 실행하세요.")
    batch = int(args.batch) if args.batch >= 1 else args.batch
    YOLO(args.model).train(data=data, epochs=args.epochs, imgsz=args.imgsz, batch=batch, workers=args.workers,
                           seed=args.seed, deterministic=False, project=project, name=args.fold, exist_ok=True)


if __name__ == "__main__":
    main()
