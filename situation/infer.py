"""
M3 상황 추출 - 영상 1개 추론 (infer.py, 데모·서비스용)

배치 스크립트(detect → flow → features → viewpoint → train_attrs → ego_model)와 같은 함수와 저장된 모델로,
영상 파일 하나에서 바로 상황 JSON을 만든다. 라벨은 쓰지 않는다.

    영상 → YOLO 탐지·ByteTrack 추적(runs/F1) → 배경 광류 → 특징 → 상대 차 고르기(models/picker)
         → 시점(models/viewpoint) → 속성 4개(models/attr_*) → 촬영 차량 A/B(models/ego)

영상 모델(M2)의 유형 확률을 함께 주면 설명용 JSON(상위 3개 유형, 내 과실, 상황 문장)도 만든다.
M2의 시점 헤드 확률을 주면 1인칭/3인칭은 그 값으로 정한다 (12/6, M2 시점 헤드가 더 정확: 테스트 98.3%, M3 개발 95.6%).
M2 + M3 결합 가중치는 개발 세트에서 0으로 정했으므로(README C3 절) 유형 순위는 M2 확률 그대로다.

사용법 (P-Project 폴더에서):
    python situation/infer.py --video 사고영상.mp4
    python situation/infer.py --video 사고영상.mp4 --m2-json m2_result.json --out result.json   (권장)
        m2_result.json: m2_videomae/infer.py의 출력 그대로 (type_probs와 head_probs.pov를 씀)
    python situation/infer.py --video 사고영상.mp4 --type-probs m2_probs.json --out result.json
        m2_probs.json: {"22": 0.71, "21": 0.15, ...} 또는 {"type_22": 0.71, ...}
파이썬에서:
    from infer import SituationModel
    m = SituationModel()                       # 모델은 한 번만 불러온다
    res = m.run("사고영상.mp4", type_probs=m2["type_probs"], viewpoint_probs=m2["head_probs"]["pov"])   # M2 없이도 됨
    res["situation"], res["explain"], res["timing"]
"""
import argparse, json, os, sys, time

import numpy as np

import common as C
import detect as D
import features as F
import flow as FL
from train_attrs import ATTRS, has_evidence, soften

SAY = {
    "my_signal": {"green": "내 차 녹색 신호", "green_left": "내 차 좌회전 신호", "red": "내 차 적색 신호", "yellow": "내 차 황색 신호"},
    "my_entry": {"first": "내 차가 먼저 진입", "later": "상대 차가 먼저 진입", "simultaneous": "거의 동시에 진입"},
    "other_direction": {"left": "상대 차는 왼쪽에서", "right": "상대 차는 오른쪽에서", "opposite": "상대 차는 맞은편에서"},
    "my_progress": {"straight": "내 차 직진", "left": "내 차 좌회전", "right": "내 차 우회전", "uturn": "내 차 유턴", "lane_change": "내 차 차로 변경"},
}
FACT_MIN_PROB = 0.6   # 설명 문장으로 쓰는 최소 확률 (c3_rescore.py와 같음)


def load_booster(models_dir, name):
    import lightgbm as lgb
    with open(os.path.join(models_dir, f"{name}.txt"), encoding="utf-8") as f:   # 한글 경로 때문에 문자열로 읽음
        booster = lgb.Booster(model_str=f.read())
    meta_path = os.path.join(models_dir, f"{name}.json")
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
    return booster, meta


class SituationModel:
    def __init__(self, weights=None, models_dir=None, imgsz=1280, conf=0.1):
        from ultralytics import YOLO
        self.models_dir = models_dir or os.path.join(C.HERE, "models")
        self.yolo = YOLO(weights or os.path.join(C.HERE, "runs", "F1", "weights", "best.pt"))
        self.track_cfg = D.tracker_config()
        self.imgsz, self.conf = imgsz, conf
        self.picker, _ = load_booster(self.models_dir, "picker")
        self.viewpoint = load_booster(self.models_dir, "viewpoint")
        self.ego = load_booster(self.models_dir, "ego")
        self.attrs = {a: load_booster(self.models_dir, f"attr_{a}") for a in ATTRS}
        self.rate_A = {int(r["type"]): float(r["rate_A"]) for r in C.read_csv(os.path.join(C.DATA_EVAL, "type_table.csv"))}

    @staticmethod
    def _probs(model, row):
        booster, meta = model
        X = np.array([[float(row[c]) if row.get(c, "") != "" else np.nan for c in meta["features"]]])
        p = booster.predict(X)
        if p.ndim == 1:                      # 이진 분류로 저장된 경우
            p = np.stack([1 - p, p], 1)
        return soften(p, meta.get("temperature", 1.0))[0]

    def run(self, video_path, type_probs=None, name=None, viewpoint_probs=None):
        """viewpoint_probs: M2 시점 헤드 확률 {"1": p, "3": p}. 주면 시점은 이 값으로 정한다"""
        t = {"start": time.time()}
        name = name or os.path.splitext(os.path.basename(video_path))[0]
        with C.VideoFile(video_path) as v:
            body = D.detect_video(self.yolo, self.track_cfg, v, self.imgsz, self.conf)
            t["detect"] = time.time()
            flow = FL.flow_frames(v, FL.boxes_for_flow(body), body["step"])
            t["flow"] = time.time()
        if not body["frames"]:
            raise ValueError("영상에서 프레임을 읽지 못했습니다.")
        det = {"video_name": name, **body}
        situation = self.from_det(det, flow, viewpoint_probs)
        situation.pop("_p_A", None)
        t["features"] = time.time()
        explain = self.explain(situation, type_probs) if type_probs else None
        t["end"] = time.time()
        timing = {"detect_s": round(t["detect"] - t["start"], 2), "flow_s": round(t["flow"] - t["detect"], 2),
                  "features_models_s": round(t["features"] - t["flow"], 2), "total_s": round(t["end"] - t["start"], 2)}
        return {"situation": situation, "explain": explain, "det": det, "timing": timing}

    def from_det(self, det, flow, viewpoint_probs=None):
        """탐지 결과(det.jsonl 한 줄) + 광류 행 → 상황 JSON (predict_split.py가 테스트 세트에 씀).
        viewpoint_probs(M2 시점 헤드 {"1": p, "3": p})를 주면 시점은 그 값으로, 없으면 M3 시점 모델로 정한다"""
        name = det["video_name"]
        d = F.prepare(det, {"flow": flow})
        cp = F.pick_counterpart(d, self.picker)
        raw = F.feature_row(d, cp)
        row = {k: str(F.csv_value(x)) for k, x in raw.items()}      # features.csv와 같은 값 (소수 넷째 자리)

        # 시점: classes ["1", "3"]
        if viewpoint_probs is not None:
            p1 = float(viewpoint_probs.get("1", viewpoint_probs.get(1, 0.0)))
            p3 = float(viewpoint_probs.get("3", viewpoint_probs.get(3, 0.0)))
            pv, vp_src = np.array([p1, p3]) / max(p1 + p3, 1e-9), "M2"
            vp = "1" if pv[0] >= pv[1] else "3"
        else:
            vp_meta = self.viewpoint[1]
            pv, vp_src = self._probs(self.viewpoint, row), "M3"
            vp = vp_meta.get("classes", ["1", "3"])[int(np.argmax(pv))]
        first = vp == "1"

        attributes = {}
        for a, classes in ATTRS.items():
            meta = self.attrs[a][1]
            p = self._probs(self.attrs[a], row)
            ev = first and has_evidence(row, a)
            if ev and "min_confidence" in meta:
                ev = float(p.max()) >= meta["min_confidence"]
            probs = p if ev else np.full(len(classes), 1 / len(classes))
            attributes[a] = {"probs": {c: round(float(x), 3) for c, x in zip(meta.get("classes", classes), probs)},
                             "unknown": not ev}

        pe = self._probs(self.ego, row)                              # classes ["A", "B"]
        p_A = float(pe[0])
        situation = {
            "video_name": name, "viewpoint": int(vp), "viewpoint_prob_first": round(float(pv[0]), 3), "viewpoint_source": vp_src,
            "collision": {"frame": int(raw["coll_report_frame"]), "time_s": float(raw["coll_report_t"]),
                          "confidence": round(min(1.0, float(raw["coll_score"]) / 1.5), 3)},
            "counterpart": ({"track_id": int(cp), "track_ids": [int(x) for x in raw["cp_track_ids"].split("|")],
                             "category": ["vehicle", "two-wheeled-vehicle", "bike"][int(raw["cp_cls"])]}
                            if cp is not None else None),
            "my_side": ({"side": "A" if p_A >= 0.5 else "B", "prob": round(max(p_A, 1 - p_A), 3)} if first else None),
            "attributes": attributes,
            "evidence_frames": [int(raw["coll_report_frame"])],
        }
        situation["_p_A"] = p_A          # predict_split.py가 ego_<split>.csv에 쓰고 지운다
        return situation

    def explain(self, situation, type_probs):
        """M2 유형 확률 + 상황 → 설명용 JSON (c3_rescore.py의 explain 파일과 같은 형식)"""
        P = {}
        for k, x in type_probs.items():
            t = int(str(k).replace("type_", ""))
            if t in self.rate_A:
                P[t] = float(x)
        z = sum(P.values()) or 1.0
        top = sorted(P.items(), key=lambda kv: -kv[1])[:3]
        facts = []
        if situation["viewpoint"] == 1:
            for a in ATTRS:
                r = situation["attributes"][a]
                if not r["unknown"]:
                    c, p = max(r["probs"].items(), key=lambda kv: kv[1])
                    if p >= FACT_MIN_PROB:
                        facts.append({"attr": a, "value": c, "prob": p, "text": SAY[a][c]})
        side = situation["my_side"]
        rA = self.rate_A[top[0][0]] if top else None
        return {"video_name": situation["video_name"], "viewpoint": situation["viewpoint"],
                "top3": [{"type": t, "prob": round(p / z, 3), "rate_A": self.rate_A[t]} for t, p in top],
                "my_side": side["side"] if side else None, "my_side_prob": side["prob"] if side else None,
                "my_fault": ((rA if side["side"] == "A" else 100 - rA) if side and rA is not None else None),
                "collision_time_s": situation["collision"]["time_s"], "situation": facts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--type-probs", default="", help="M2 유형 확률 JSON 파일 (선택)")
    ap.add_argument("--m2-json", default="", help="m2_videomae/infer.py 출력 JSON (type_probs와 시점 헤드를 함께 씀, 선택)")
    ap.add_argument("--out", default="", help="결과 JSON 경로 (없으면 화면에 출력)")
    ap.add_argument("--with-det", action="store_true", help="탐지 결과(프레임별 박스)도 함께 저장 (화면 표시용)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    t0 = time.time()
    m = SituationModel()
    load_s = time.time() - t0
    tp = json.load(open(args.type_probs, encoding="utf-8")) if args.type_probs else None
    vpp = None
    if args.m2_json:
        m2 = json.load(open(args.m2_json, encoding="utf-8"))
        tp = m2.get("type_probs", tp)
        vpp = (m2.get("head_probs") or {}).get("pov")
    res = m.run(args.video, type_probs=tp, viewpoint_probs=vpp)
    res["timing"]["model_load_s"] = round(load_s, 2)
    if not args.with_det:
        res.pop("det")
    text = json.dumps(res, ensure_ascii=False, indent=1)
    if args.out:
        open(args.out, "w", encoding="utf-8").write(text)
        print(f"저장: {args.out}  (처리 {res['timing']['total_s']}초, 모델 불러오기 {load_s:.1f}초)")
    else:
        print(text)


if __name__ == "__main__":
    main()
