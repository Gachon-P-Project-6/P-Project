"""
M3 상황 추출 - 속성 확률 (train_attrs.py)

features.csv의 규칙 특징으로 속성 4개를 LightGBM(깊이 ≤ 4)으로 예측한다. 속성은 '내 차(촬영 차량)' 기준이다.
    my_signal        내 차가 교차로에 들어갈 때 신호   green / green_left / red / yellow (M1 채점 형식과 같음)
    my_entry         진입 순서                       first / later / simultaneous
    other_direction  상대 차가 오는 쪽                left / right / opposite
    my_progress      내 차 진행                       straight / left / right / uturn / lane_change
정답은 유형 속성표(attribute_table.csv)에서 가져오되, 촬영 차량이 A인 영상(party.py)은 A 쪽 값으로 바꾼다.
    신호·진행은 A 쪽 값, 진입 순서는 first↔later, 상대 방향은 left↔right (opposite는 그대로)
--ego-rule B를 주면 예전 가정(1인칭 촬영 차량 = 항상 B)으로 정답을 만든다. 두 가정의 정확도를 비교하는 용도.

학습: 학습 세트 1인칭 영상. 이름 묶음 단위 5겹으로 교차 예측해 온도를 맞추고, 학습 전체로 최종 모델을 만든다.
예측 시점(viewpoint.py, 11/9부터)이 3인칭이면 모든 속성이 'unknown'이다. 비교용으로 --viewpoint label을 주면 라벨 시점을 쓴다.
근거가 없으면 'unknown'(균등 확률): 신호등 3프레임 미만 / (진입 순서) 확신도 문턱 미만 / 상대 트랙 없음 / 광류 없음.
진입 순서는 처음에 '횡단보도 탐지 + 상대 트랙'을 근거로 썼는데, 횡단보도가 없는 영상의 정확도가 오히려 높았다(11/9 진단: 69.4% 대 64.8%).
그래서 확신도 문턱으로 보류를 정한다. 문턱은 학습 교차 예측에서 덮인 정확도가 CONF_GATE 이상이 되는 가장 낮은 값이다.
채점은 'unknown'을 뺀 덮인 정확도와 커버리지를 짝으로 본다.

사용법 (P-Project 폴더에서, features.py를 돌린 뒤):
    python situation/train_attrs.py
    python situation/train_attrs.py --ego-rule B      # 비교용
결과:
    situation/models/attr_*.txt                       속성별 LightGBM 모델과 온도
    situation/out/situation_train.jsonl, situation_dev.jsonl   설계 문서 situation.json 형식 (학습은 교차 예측)
"""
import argparse, collections, csv, json, math, os, sys

import numpy as np

import common as C

ATTRS = {
    "my_signal": ["green", "green_left", "red", "yellow"],
    "my_entry": ["first", "later", "simultaneous"],
    "other_direction": ["left", "right", "opposite"],
    "my_progress": ["straight", "left", "right", "uturn", "lane_change"],
}
SIGNAL = {"green": "green", "green_left": "green_left", "red": "red", "yellow": "yellow"}
FLIP = {"first": "later", "later": "first", "simultaneous": "simultaneous"}
MIRROR = {"left": "right", "right": "left", "opposite": "opposite"}
META = {"video_name", "split", "fold", "pov", "ego", "type", "cp_track", "cp_track_ids", "cp_truth", "cp_truth_iou", "frame_c",
        "coll_report_t", "coll_report_frame"}   # 출력용 충돌 시각은 특징이 아님
NFOLD = 5
CONF_GATE = {"my_entry": 0.72}   # 목표 덮인 정확도 (설계 0.70 + 여유 0.02)


def targets(att, ego):
    """유형 속성표 한 행 + 촬영 차량(A/B) → 내 차 기준 속성 값 (없으면 '')"""
    if ego == "B":
        sig, entry, dirn, prog = att["b_signal"], att["b_entry"], att["a_direction"], att["b_progress"]
    elif ego == "A":
        sig, entry, dirn, prog = (att["a_signal"], FLIP.get(att["b_entry"], ""),
                                  MIRROR.get(att["a_direction"], ""), att["a_progress"])
    else:
        return {a: "" for a in ATTRS}
    return {"my_signal": SIGNAL.get(sig, ""), "my_entry": entry, "other_direction": dirn, "my_progress": prog}


def has_evidence(r, attr):
    f = lambda k: r.get(k, "") != ""
    if attr == "my_signal":
        return f("light_all_n") and float(r["light_all_n"]) >= 3
    if attr == "my_entry":
        return r["has_flow"] == "1"   # 나머지는 확신도 문턱 (CONF_GATE)
    if attr == "other_direction":
        return r["cp_track"] != ""
    return r["has_flow"] == "1"


def fit(X, y, k):
    import lightgbm as lgb
    p = {"objective": "multiclass", "num_class": k, "max_depth": 4, "num_leaves": 15, "learning_rate": 0.05,
         "min_data_in_leaf": 15, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
         "lambda_l2": 1.0, "verbose": -1, "seed": 0}
    return lgb.train(p, lgb.Dataset(X, y), num_boost_round=300)


def soften(p, T):
    z = np.log(np.clip(p, 1e-9, 1)) / T
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def best_temperature(p, y):
    grid = np.arange(0.5, 3.01, 0.05)
    nll = [-np.log(soften(p, T)[np.arange(len(y)), y] + 1e-12).mean() for T in grid]
    return float(grid[int(np.argmin(nll))])


def report(name, y, pred, classes):
    if not len(y):
        return "  -"
    acc = float((y == pred).mean())
    rec = [float((pred[y == c] == c).mean()) for c in range(len(classes)) if (y == c).any()]
    return f"정확도 {acc:.1%}  균형 정확도 {np.mean(rec):.1%}  (n={len(y)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=os.path.join(C.HERE, "features.csv"))
    ap.add_argument("--attr-table", default=os.path.join(C.HERE, "attribute_table.csv"))
    ap.add_argument("--ego-rule", choices=["party", "B"], default="party")
    ap.add_argument("--viewpoint", default=os.path.join(C.HERE, "out", "viewpoint.csv"),
                    help="viewpoint.py 결과. 'label'이면 라벨 시점을 씀 (설계 A7 오라클 비교용)")
    ap.add_argument("--out", default=os.path.join(C.HERE, "out"))
    ap.add_argument("--models", default=os.path.join(C.HERE, "models"))
    args = ap.parse_args()

    rows = C.read_csv(args.features)
    att = {r["type"]: r for r in C.read_csv(args.attr_table)}
    feat_cols = [c for c in rows[0] if c not in META]
    X_all = np.array([[float(r[c]) if r[c] != "" else np.nan for c in feat_cols] for r in rows])
    for r in rows:
        ego = r["ego"] if args.ego_rule == "party" else ("B" if r["pov"] == "1" else "")
        r["_t"] = targets(att.get(r["type"], {}), ego) if r["type"] in att and r["pov"] == "1" else {a: "" for a in ATTRS}
        r["_k"] = C.group_fold(r["video_name"], NFOLD)
    is_train = np.array([r["split"] == "train" for r in rows])
    is_dev = np.array([r["split"] == "dev" for r in rows])
    # 속성을 낼지는 예측 시점으로 정한다 (설계: 시점 라벨은 입력이 아님). 학습 정답은 라벨 1인칭 영상에서만 만든다.
    vp = ({r["video_name"]: r["pov"] for r in rows} if args.viewpoint == "label"
          else {r["video_name"]: r["pred"] for r in C.read_csv(args.viewpoint)})
    for r in rows:
        r["_vp"] = vp.get(r["video_name"], "")
    print(f"영상 {len(rows)}개, 특징 {len(feat_cols)}개, 정답 가정: {'party.py (촬영 차량 A/B)' if args.ego_rule == 'party' else '촬영 차량 = 항상 B'}, "
          f"시점: {'라벨 (오라클)' if args.viewpoint == 'label' else '예측 (viewpoint.py)'}\n")

    os.makedirs(args.models, exist_ok=True)
    probs = {a: np.full((len(rows), len(cl)), 1 / len(cl)) for a, cl in ATTRS.items()}
    unknown = {a: np.ones(len(rows), bool) for a in ATTRS}
    summary = []
    for a, classes in ATTRS.items():
        y_all = np.array([classes.index(r["_t"][a]) if r["_t"][a] in classes else -1 for r in rows])
        ev = np.array([r["_vp"] == "1" and has_evidence(r, a) for r in rows])
        lab = (y_all >= 0) & is_train
        # 교차 예측 (학습 세트)
        oof = np.full((len(rows), len(classes)), np.nan)
        for k in range(NFOLD):
            in_k = np.array([r["_k"] == k for r in rows])
            m = fit(X_all[lab & ~in_k], y_all[lab & ~in_k], len(classes))
            sel = is_train & in_k
            oof[sel] = m.predict(X_all[sel])
        T = best_temperature(oof[lab], y_all[lab])
        final = fit(X_all[lab], y_all[lab], len(classes))
        with open(os.path.join(args.models, f"attr_{a}.txt"), "w", encoding="utf-8") as f:   # save_model은 한글 경로에 못 씀
            f.write(final.model_to_string())
        with open(os.path.join(args.models, f"attr_{a}.json"), "w", encoding="utf-8") as f:
            json.dump({"classes": classes, "temperature": T, "features": feat_cols, "ego_rule": args.ego_rule}, f, ensure_ascii=False)

        p = np.where(is_train[:, None], oof, final.predict(X_all))
        p = soften(np.nan_to_num(p, nan=1 / len(classes)), T)
        if a in CONF_GATE:
            cf, ok = p.max(1), lab & ev
            right = p.argmax(1) == y_all
            q = next((q for q in np.arange(0.35, 0.951, 0.01)
                      if (ok & (cf >= q)).sum() >= 30 and right[ok & (cf >= q)].mean() >= CONF_GATE[a]), 0.95)
            ev = ev & (cf >= q)
            gate_msg = f"  (확신도 문턱 {q:.2f}: 학습 교차 예측 덮인 정확도 {CONF_GATE[a]:.0%} 이상이 되는 가장 낮은 값)"
            with open(os.path.join(args.models, f"attr_{a}.json"), "w", encoding="utf-8") as f:   # 추론 때 같은 문턱을 쓰도록 저장
                json.dump({"classes": classes, "temperature": T, "features": feat_cols, "ego_rule": args.ego_rule,
                           "min_confidence": round(float(q), 2)}, f, ensure_ascii=False)
        probs[a] = np.where(ev[:, None], p, 1 / len(classes))
        unknown[a] = ~ev

        print(f"[{a}]  클래스 {classes}  온도 {T:.2f}")
        if a in CONF_GATE:
            print(gate_msg)
        for sname, msk in (("학습(교차)", is_train), ("개발", is_dev)):
            scored = msk & (y_all >= 0)
            cov = (scored & ev).sum() / max(1, scored.sum())
            yy, pp = y_all[scored & ev], probs[a][scored & ev].argmax(1)
            print(f"  {sname:8s} 커버리지 {cov:.1%}  {report(sname, yy, pp, classes)}")
            if sname == "개발":
                maj = np.bincount(y_all[lab], minlength=len(classes)).argmax()
                print(f"  {'':8s} 다수 클래스({classes[maj]}) 기준선 {float((yy == maj).mean()) if len(yy) else 0:.1%}")
                cm = np.zeros((len(classes), len(classes)), int)
                for t_, q in zip(yy, pp):
                    cm[t_, q] += 1
                print("  개발 혼동 행렬 (행 = 정답, 열 = 예측):  " + " ".join(f"{c[:6]:>6s}" for c in classes))
                for i, c in enumerate(classes):
                    print(f"  {'':38s}{c[:12]:>12s} " + " ".join(f"{x:6d}" for x in cm[i]))
                summary.append((a, cov, float((yy == pp).mean()) if len(yy) else 0.0))
        tr_acc = float((y_all[lab & ev] == probs[a][lab & ev].argmax(1)).mean()) if (lab & ev).any() else 0
        dv = summary[-1][2]
        if abs(tr_acc - dv) > 0.05:
            print(f"  ※ 학습 교차 예측과 개발 정확도 차이 {abs(tr_acc - dv) * 100:.1f}%p (5%p 초과, 설계 '품질 이동 점검' 대상)")
        print()

    # situation.json (영상 1개당 1줄)
    os.makedirs(args.out, exist_ok=True)
    for sname in ("train", "dev"):
        path = os.path.join(args.out, f"situation_{sname}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                if r["split"] != sname:
                    continue
                first = r["_vp"] == "1"
                rec = {"video_name": r["video_name"], "viewpoint": int(r["_vp"]) if r["_vp"] else None,
                       "collision": {"frame": int(r.get("coll_report_frame") or r["frame_c"]),
                                     "time_s": float(r.get("coll_report_t") or r["t_c"]),
                                     "confidence": round(min(1.0, float(r["coll_score"]) / 1.5), 3)},
                       "counterpart": ({"track_id": int(r["cp_track"]),
                                        "track_ids": [int(x) for x in r["cp_track_ids"].split("|")] if r.get("cp_track_ids") else [int(r["cp_track"])],
                                        "category": ["vehicle", "two-wheeled-vehicle", "bike"][int(float(r["cp_cls"]))]}
                                       if r["cp_track"] != "" else None),
                       "attributes": {a: {"probs": {c: round(float(x), 3) for c, x in zip(cl, probs[a][i])},
                                          "unknown": bool(unknown[a][i] or not first)} for a, cl in ATTRS.items()},
                       "evidence_frames": [int(r.get("coll_report_frame") or r["frame_c"])]}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"저장: {path}")

    print("\n[요약: 개발 세트, 1인칭]")
    for a, cov, acc in summary:
        print(f"  {a:16s} 커버리지 {cov:.1%}  덮인 정확도 {acc:.1%}")


if __name__ == "__main__":
    main()
