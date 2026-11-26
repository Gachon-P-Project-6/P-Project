"""
M3 상황 추출 - 내 차 움직임 (배경 광류, flow.py)

detect.py와 같은 프레임(5fps)을 160x90 흑백으로 줄이고, 이웃한 두 프레임 사이 Farneback 광류를 구한다.
탐지된 물체 박스 안은 빼고(배경만) 프레임 쌍마다 4개 값을 저장한다.
    dx      가로 이동 중앙값 (+ = 화면이 오른쪽으로 흐름 = 내 차가 왼쪽으로 돈다)
    dy      세로 이동 중앙값
    mag     이동 크기 평균 (내 차 속도에 비례)
    expand  오른쪽 절반 dx − 왼쪽 절반 dx (앞으로 나아가면 +)
값의 단위는 160x90 화면의 픽셀/프레임 쌍이다.

사용법 (P-Project 폴더에서, detect.py를 돌린 뒤):
    python situation/flow.py
    python situation/flow.py --det situation/det/test_F1.jsonl      # 테스트 세트 (설정 고정 후)
결과:
    situation/flow.jsonl   영상 1개당 1줄 (이미 처리한 영상은 건너뜀)
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

import common as C

W, H = 160, 90


def flow_frames(v, boxes_by_idx, step):
    """열린 영상 1개 → [[idx, dx, dy, mag, expand], ...]. v는 common.Video와 같은 모양"""
    import cv2
    import numpy as np
    out, prev, prev_i = [], None, None
    sx, sy = W / v.width, H / v.height
    for i, fr in v.frames(step=step):
        g = cv2.cvtColor(cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if prev is not None:
            f = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 3, 9, 3, 5, 1.1, 0)
            mask = np.ones((H, W), bool)
            for x1, y1, x2, y2 in boxes_by_idx.get(i, []) + boxes_by_idx.get(prev_i, []):
                mask[max(0, int(y1 * sy)):int(y2 * sy) + 1, max(0, int(x1 * sx)):int(x2 * sx) + 1] = False
            if mask.sum() < 0.1 * W * H:
                mask[:] = True
            fx, fy = f[..., 0], f[..., 1]
            left, right = mask.copy(), mask.copy()
            left[:, W // 2:] = False
            right[:, :W // 2] = False
            dxl = float(np.median(fx[left])) if left.any() else 0.0
            dxr = float(np.median(fx[right])) if right.any() else 0.0
            out.append([i, round(float(np.median(fx[mask])), 3), round(float(np.median(fy[mask])), 3),
                        round(float(np.hypot(fx, fy)[mask].mean()), 3), round(dxr - dxl, 3)])
        prev, prev_i = g, i
    return out


def boxes_for_flow(det_rec):
    """det.jsonl 한 줄 → {프레임 번호: [점수 0.25 이상 박스]} (광류에서 뺄 물체 영역)"""
    return {fr["idx"]: [b["xyxy"] for b in fr["boxes"] if b["score"] >= 0.25] for fr in det_rec["frames"]}


def flow_one(name, video, boxes_by_idx, step):
    with C.Video(*video) as v:
        return name, flow_frames(v, boxes_by_idx, step)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=C.DATA_ROOT)
    ap.add_argument("--det", nargs="+", default=[os.path.join(C.HERE, "det", f) for f in
                                                  ("train_F1_F2.jsonl", "train_F2_F1.jsonl", "dev_F1.jsonl")])
    ap.add_argument("--out", default=os.path.join(C.HERE, "flow.jsonl"))
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    dets = {}
    for p in args.det:
        with open(p, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                dets[r["video_name"]] = (r["step"], boxes_for_flow(r))
    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            done = {json.loads(l)["video_name"] for l in f if l.strip()}
    vids = C.video_index(args.data)   # 학습·개발(TS_)과 테스트(VS_) 영상
    todo = [v for v in sorted(dets) if v not in done and v in vids]
    print(f"영상 {len(dets)}개 중 {len(todo)}개 처리, 작업 {args.workers}개\n")

    t0 = time.time()
    with open(args.out, "a", encoding="utf-8") as fo, ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(flow_one, v, vids[v], dets[v][1], dets[v][0]) for v in todo]
        for n, fut in enumerate(as_completed(futs)):
            name, rows = fut.result()
            fo.write(json.dumps({"video_name": name, "cols": ["idx", "dx", "dy", "mag", "expand"], "flow": rows}) + "\n")
            fo.flush()
            if (n + 1) % 200 == 0 or n + 1 == len(todo):
                print(f"  {n + 1}/{len(todo)}  {time.time() - t0:.0f}초")
    print(f"결과: {args.out}")


if __name__ == "__main__":
    main()
