"""
영상 1개 → 영상 모델(M2) → 상황 추출(M3) → 최종 결과 JSON (full_pipeline.py, 데모·통합용)

    영상 ─(10초보다 길면 사고 시점 앞뒤 5초만 잘라냄)─┬→ M2 m2_videomae/infer.py: 유형 확률, 시점 헤드
                                                      └→ M3 situation/infer.py: 상황, 촬영 차량(A/B), 충돌 시각
    → 최종: 상위 3개 유형과 기본과실, 내 과실, 판단 상태(정상 / 확신 낮음 / 3인칭), 상황 문장

- 시점(1인칭/3인칭)은 M2 시점 헤드로 정한다 (테스트 98.3%).
- 유형 순위는 M2 확률 그대로다 (M3 결합 가중치 0, situation/README.md C3 절).
- 1위 확률이 LOW_CONF(0.3)보다 낮으면 '확신 낮음'으로 표시하고 상위 3개 유형의 내 과실 범위를 함께 준다.
  개발 세트(M2 시드 2)에서 1위 확률 0.3 미만 영상은 정확도 14.6%, 0.3 이상만 답하면 64.8% (답하는 비율 90.9%).
- 10초보다 긴 영상은 사고 시점(accident_time_s)을 받아 앞뒤 5초만 쓴다 (계획서 예외 처리). 없으면 영상 가운데를 쓴다.

사용법 (P-Project 폴더에서, m2_videomae 폴더와 M2 가중치가 있어야 함):
    python situation/full_pipeline.py --video 사고영상.mp4 --out result.json
    python situation/full_pipeline.py --video 긴영상.mp4 --accident-time 42.5 --out result.json
파이썬에서 (서버 시작 때 한 번 불러오기):
    from full_pipeline import FullPipeline
    pipe = FullPipeline()                       # M2 시드 2 + M3
    res = pipe.run("사고영상.mp4", accident_time_s=None)
"""
import argparse, json, os, sys, tempfile, time

import common as C

LOW_CONF = 0.3       # M2 1위 확률이 이보다 낮으면 '확신 낮음'
CLIP_S = 10.0        # 분석 길이 (사고 시점 앞뒤 5초)
LONG_S = 12.0        # 이보다 긴 영상은 잘라서 분석


def video_info(path):
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"영상을 열 수 없습니다: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()
    return fps, n, (n / fps if fps else 0.0)


def cut_clip(path, start_s, end_s, out_path):
    """[start_s, end_s] 구간을 새 mp4로 저장 (프레임 단위로 그대로 옮김, 15fps 등 원래 fps 유지)"""
    import cv2
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    i0, i1 = int(round(start_s * fps)), int(round(end_s * fps))
    wr = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    i = 0
    while cap.grab():
        if i >= i1:
            break
        if i >= i0:
            ok, fr = cap.retrieve()
            if ok:
                wr.write(fr)
        i += 1
    cap.release()
    wr.release()


class FullPipeline:
    def __init__(self, m2_root=None, m2_seed=2, m2_checkpoint=None, low_conf=LOW_CONF):
        root = os.path.abspath(m2_root or C.PROJECT)
        if root not in sys.path:
            sys.path.insert(0, root)
        from m2_videomae.infer import VideoModel
        from infer import SituationModel
        t0 = time.time()
        self.m2 = VideoModel(name="m2_ep20", seed=m2_seed, checkpoint=m2_checkpoint)
        self.m3 = SituationModel()
        self.low_conf = low_conf
        self.load_s = round(time.time() - t0, 2)

    def run(self, video_path, accident_time_s=None, name=None):
        t0 = time.time()
        name = name or os.path.splitext(os.path.basename(video_path))[0]
        fps, n, dur = video_info(video_path)
        clip = {"duration_s": round(dur, 2), "trimmed": False, "start_s": 0.0, "end_s": round(dur, 2)}
        tmp = None
        path = video_path
        if dur > LONG_S:
            c = accident_time_s if accident_time_s is not None else dur / 2
            s = max(0.0, min(c - CLIP_S / 2, dur - CLIP_S))
            clip.update(trimmed=True, start_s=round(s, 2), end_s=round(s + CLIP_S, 2),
                        center_from="사용자 지정" if accident_time_s is not None else "영상 가운데 (사고 시점 미지정)")
            fd, tmp = tempfile.mkstemp(suffix=".mp4")
            os.close(fd)
            cut_clip(video_path, s, s + CLIP_S, tmp)
            path = tmp
        try:
            m2 = self.m2.run(path)
            t_m2 = time.time()
            m3 = self.m3.run(path, type_probs=m2["type_probs"], viewpoint_probs=m2["head_probs"]["pov"], name=name)
        finally:
            if tmp and os.path.exists(tmp):
                os.remove(tmp)
        t_end = time.time()
        sit, exp = m3["situation"], m3["explain"]
        top1 = exp["top3"][0]["prob"] if exp["top3"] else 0.0
        if sit["viewpoint"] == 3:
            status = "third_person"
            note = "3인칭 영상이라 내 과실은 계산하지 않고 A:B 기본과실만 보여 줍니다."
        elif top1 < self.low_conf:
            status = "low_confidence"
            note = f"모델의 확신이 낮습니다 (1위 유형 {top1:.0%}). 상위 3개 유형을 함께 확인하세요."
        else:
            status = "ok"
            note = ""
        faults = []
        if exp["my_side"]:
            faults = [(t["rate_A"] if exp["my_side"] == "A" else 100 - t["rate_A"]) for t in exp["top3"]]
        return {
            "video_name": name, "clip": clip, "status": status, "note": note,
            "top3": exp["top3"], "my_side": exp["my_side"], "my_side_prob": exp["my_side_prob"],
            "my_fault": exp["my_fault"], "my_fault_range": [min(faults), max(faults)] if faults else None,
            "situation_text": exp["situation"], "collision_time_s": exp["collision_time_s"],
            "situation": sit, "m2": {k: m2[k] for k in ("top3", "head_probs", "model")},
            "timing": {"m2_s": round(t_m2 - t0, 2), "m3_s": round(t_end - t_m2, 2), "total_s": round(t_end - t0, 2),
                       "model_load_s": self.load_s},
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--accident-time", type=float, default=None, help="10초보다 긴 영상의 사고 시점(초)")
    ap.add_argument("--m2-root", default=None, help="m2_videomae 폴더가 있는 저장소 루트 (기본: 이 저장소)")
    ap.add_argument("--m2-seed", type=int, default=2)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    pipe = FullPipeline(m2_root=args.m2_root, m2_seed=args.m2_seed)
    res = pipe.run(args.video, args.accident_time)
    text = json.dumps(res, ensure_ascii=False, indent=1)
    if args.out:
        open(args.out, "w", encoding="utf-8").write(text)
        print(f"저장: {args.out}  (상태 {res['status']}, 처리 {res['timing']['total_s']}초, 모델 불러오기 {pipe.load_s}초)")
    else:
        print(text)


if __name__ == "__main__":
    main()
