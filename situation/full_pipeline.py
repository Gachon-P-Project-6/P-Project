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
- 내 차 A/B (12/7 멘토링 반영): 사용자 답(user_answers, user_side.QUESTIONS)이 있으면 그것으로 정하고(side_source "user"),
  답으로 안 갈리면 M3 판정을 쓴다(side_source "model"). 결과의 side_check에 확인용 보기(유형 설명 A쪽/B쪽)와
  더 물으면 A/B가 갈리는 질문(ask)을 넣는다. 영상을 다시 돌리지 않고 apply_answers(결과, 답)로 다시 계산할 수 있다.
  모의 실험(답이 정확하다고 가정, 테스트 1인칭 522건): 내 과실 평균 오차 20.9%p → 진행+상대 방향 11.7%p (user_side.py --simulate)
- 2안 (멘토링 반영, 동찬님 user_input_simulation 기준): M2 확률을 온도 1.34로 보정(prob_cal)하고, 2~3위 중 보정 확률 0.10 이상이면서
  과실이 1안과 다른 첫 후보를 alternative로 준다. 확신 낮음(1위 < LOW_CONF)이면 2안 없이 과실 범위로 안내한다.
  테스트 645건: 25.6% 영상에 표시, 그 영상에서 1안 또는 2안이 정답 과실인 비율 50.9% → 74.5%.

사용법 (P-Project 폴더에서, m2_videomae 폴더와 M2 가중치가 있어야 함):
    python situation/full_pipeline.py --video 사고영상.mp4 --out result.json
    python situation/full_pipeline.py --video 긴영상.mp4 --accident-time 42.5 --out result.json
파이썬에서 (서버 시작 때 한 번 불러오기):
    from full_pipeline import FullPipeline
    pipe = FullPipeline()                       # M2 시드 2 + M3
    res = pipe.run("사고영상.mp4", accident_time_s=None)
    res = apply_answers(res, {"my_progress": "left", "other_direction": "opposite"})   # 사용자가 답한 뒤 (영상 재분석 없음)
"""
import argparse, json, os, sys, tempfile, time

import common as C
from user_side import QUESTIONS, merge_facts, resolve_side, side_options

LOW_CONF = 0.3       # M2 1위 확률이 이보다 낮으면 '확신 낮음'
CLIP_S = 10.0        # 분석 길이 (사고 시점 앞뒤 5초)
LONG_S = 12.0        # 이보다 긴 영상은 잘라서 분석
M2_TEMPERATURE = 1.34   # M2 시드 2 온도 보정 (동찬님 user_input_simulation.md). 보정 전 0.3 = 보정 후 0.19
ALT_MIN_PROB = 0.10     # 2안을 보여 줄 최소 보정 확률 (같은 문서, 테스트 2위 정답률 0.05 미만 6% / 0.10 이상 17~28%)


def _type_desc():
    import csv
    with open(os.path.join(C.PROJECT, "data_eval", "type_table.csv"), encoding="utf-8-sig", newline="") as f:
        return {int(r["type"]): f"{r['place_text']} · A: {r['a_progress_full']} · B: {r['b_progress_full']}"
                for r in csv.DictReader(f)}


TYPE_DESC = _type_desc()


def add_calibrated(res, type_probs, temperature=M2_TEMPERATURE):
    """M2 전체 유형 확률로 top3에 보정 확률(prob_cal)을 붙인다. type_probs는 M2 infer의 type_probs (전체 유형)."""
    import math
    lp = {int(str(k).replace("type_", "")): math.log(max(float(p), 1e-12)) / temperature for k, p in type_probs.items()}
    m = max(lp.values())
    z = sum(math.exp(v - m) for v in lp.values())
    res = dict(res)
    res["top3"] = [dict(t, prob_cal=round(math.exp(lp[int(t["type"])] - m) / z, 3)) for t in res["top3"]]
    return res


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


def questions_json():
    """화면용 질문 목록 (user_side.QUESTIONS를 JSON 모양으로)"""
    return [{"id": q["id"], "text": q["text"], "options": [{"value": v, "label": l} for v, l in q["options"]]}
            for q in QUESTIONS]


def apply_answers(res, answers):
    """사용자 답으로 내 차 A/B와 내 과실을 다시 계산한다 (3인칭이면 그대로).
    res는 run()의 결과 또는 infer.py explain 형식(top3, my_side, my_side_prob, viewpoint)."""
    res = dict(res)
    model = res.get("model_side") or {"side": res["my_side"], "prob": res["my_side_prob"]}
    res["model_side"] = model
    if res.get("status") == "third_person" or res.get("viewpoint") == 3 or not res["top3"]:
        res["side_source"], res["side_check"] = None, None
        top = res["top3"][0] if res["top3"] else None
        res["alternative"] = next(({"type": t["type"], "prob_cal": t["prob_cal"], "rate_A": t["rate_A"], "my_fault": None,
                                    "desc": TYPE_DESC.get(int(t["type"]))}
                                   for t in res["top3"][1:] if top and top["prob"] >= LOW_CONF and t.get("prob_cal", 0) >= ALT_MIN_PROB
                                   and t["rate_A"] != top["rate_A"]), None)
        return res
    answers = {k: v for k, v in (answers or {}).items() if v}
    key = "situation_text" if "situation_text" in res else "situation"     # run() 결과 / explain 형식
    if "model_facts" not in res:
        res["model_facts"] = res.get(key) or []
    res[key] = merge_facts(res["model_facts"], answers)                     # RAG가 읽는 상황 문장에 사용자 답 반영
    per_type = [resolve_side(t["type"], answers) for t in res["top3"]]
    sides = [r["side"] or model["side"] for r in per_type]
    faults = [(t["rate_A"] if s == "A" else 100 - t["rate_A"]) for t, s in zip(res["top3"], sides) if s]
    top = per_type[0]
    alt = None
    main_fault = faults[0] if faults else res["top3"][0]["rate_A"]
    for t, s in list(zip(res["top3"], sides))[1:]:
        f = (t["rate_A"] if s == "A" else 100 - t["rate_A"]) if s else t["rate_A"]
        if res["top3"][0]["prob"] < LOW_CONF:
            break                                   # 확신 낮음은 2안 대신 상위 3개 과실 범위로 안내
        if t.get("prob_cal", 0) >= ALT_MIN_PROB and f != main_fault:
            alt = {"type": t["type"], "prob_cal": t["prob_cal"], "rate_A": t["rate_A"], "my_fault": f if s else None,
                   "desc": TYPE_DESC.get(int(t["type"]))}
            break
    res.update(my_side=sides[0], my_side_prob=None if top["side"] else model["prob"],
               side_source="user" if top["side"] else "model",
               my_fault=faults[0] if faults else None,
               my_fault_range=[min(faults), max(faults)] if faults else None,
               user_answers=answers, alternative=alt,
               side_check={"options": side_options(res["top3"][0]["type"]), "used": top["used"], "ask": top["ask"]})
    return res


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

    def run(self, video_path, accident_time_s=None, name=None, user_answers=None):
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
        res = add_calibrated({
            "video_name": name, "clip": clip, "status": status, "note": note,
            "top3": exp["top3"], "my_side": exp["my_side"], "my_side_prob": exp["my_side_prob"],
            "my_fault": exp["my_fault"], "my_fault_range": [min(faults), max(faults)] if faults else None,
            "situation_text": exp["situation"], "collision_time_s": exp["collision_time_s"],
            "situation": sit, "m2": {k: m2[k] for k in ("top3", "head_probs", "model")},
            "timing": {"m2_s": round(t_m2 - t0, 2), "m3_s": round(t_end - t_m2, 2), "total_s": round(t_end - t0, 2),
                       "model_load_s": self.load_s},
            "questions": questions_json() if status != "third_person" else [],
        }, m2["type_probs"])
        return apply_answers(res, user_answers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--accident-time", type=float, default=None, help="10초보다 긴 영상의 사고 시점(초)")
    ap.add_argument("--m2-root", default=None, help="m2_videomae 폴더가 있는 저장소 루트 (기본: 이 저장소)")
    ap.add_argument("--m2-seed", type=int, default=2)
    ap.add_argument("--answers", nargs="*", default=[], help="사용자 답, 질문id=값 (예: my_progress=left other_direction=opposite)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    pipe = FullPipeline(m2_root=args.m2_root, m2_seed=args.m2_seed)
    res = pipe.run(args.video, args.accident_time, user_answers=dict(a.split("=", 1) for a in args.answers))
    text = json.dumps(res, ensure_ascii=False, indent=1)
    if args.out:
        open(args.out, "w", encoding="utf-8").write(text)
        print(f"저장: {args.out}  (상태 {res['status']}, 처리 {res['timing']['total_s']}초, 모델 불러오기 {pipe.load_s}초)")
    else:
        print(text)


if __name__ == "__main__":
    main()
