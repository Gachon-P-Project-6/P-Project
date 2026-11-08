"""
M3 상황 추출 - 촬영 차량(A/B) 판별 (ego_model.py)

1인칭 영상의 촬영 차량이 사고 당사자 A인지 B인지를 features.csv의 규칙 특징으로 예측한다.
정답은 party.py가 프레임 라벨로 정한 값(features.csv의 ego 열)이고, 실제 영상에는 라벨이 없어서 이 모델로 대신한다.
재순위(c3_rescore.py)는 A/B 두 경우 중 큰 쪽 대신 이 확률로 두 경우를 섞는다.

학습: 학습 세트 1인칭 중 ego가 A/B인 영상. 이름 묶음 단위 5겹 교차 예측으로 온도를 맞추고, 학습 전체로 최종 모델을 만든다.
학습 세트 출력은 교차 예측 값이라 재순위의 μ 선택에 그대로 쓴다.

사용법 (P-Project 폴더에서, features.py를 돌린 뒤):
    python situation/ego_model.py
결과:
    situation/models/ego.txt, ego.json        LightGBM 모델과 온도
    situation/out/ego_{train,dev}.csv          video_name, p_A (학습·개발 전체, 정답은 1인칭만)
    situation/out/ego_type_prior.csv           유형별 촬영 차량 A/B 수와 p_A (학습 세트)
"""
import argparse, csv, json, os

import numpy as np

import common as C
from train_attrs import META, NFOLD, best_temperature, fit, soften

CLASSES = ["A", "B"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=os.path.join(C.HERE, "features.csv"))
    ap.add_argument("--out", default=os.path.join(C.HERE, "out"))
    ap.add_argument("--models", default=os.path.join(C.HERE, "models"))
    args = ap.parse_args()

    # 학습은 라벨 1인칭(ego A/B)만, 출력은 학습·개발 전체 (실제 영상에서는 예측 시점이 1인칭이면 이 확률을 씀)
    rows = [r for r in C.read_csv(args.features) if r["split"] in ("train", "dev")]
    feat_cols = [c for c in rows[0] if c not in META]
    X = np.array([[float(r[c]) if r[c] != "" else np.nan for c in feat_cols] for r in rows])
    y = np.array([CLASSES.index(r["ego"]) if r["ego"] in CLASSES else -1 for r in rows])
    k = np.array([C.group_fold(r["video_name"], NFOLD) for r in rows])
    is_train = np.array([r["split"] == "train" for r in rows])
    lab = is_train & (y >= 0)

    oof = np.full((len(rows), 2), np.nan)
    for f in range(NFOLD):
        m = fit(X[lab & (k != f)], y[lab & (k != f)], 2)
        sel = is_train & (k == f)
        oof[sel] = m.predict(X[sel])
    T = best_temperature(oof[lab], y[lab])
    final = fit(X[lab], y[lab], 2)
    os.makedirs(args.models, exist_ok=True)
    with open(os.path.join(args.models, "ego.txt"), "w", encoding="utf-8") as f:   # save_model은 한글 경로에 못 씀
        f.write(final.model_to_string())
    with open(os.path.join(args.models, "ego.json"), "w", encoding="utf-8") as f:
        json.dump({"classes": CLASSES, "temperature": T, "features": feat_cols}, f, ensure_ascii=False)

    p = soften(np.where(is_train[:, None], oof, final.predict(X)), T)

    def auc(score, t):
        pos, neg = score[t == 0], score[t == 1]
        if not len(pos) or not len(neg):
            return float("nan")
        order = np.argsort(np.concatenate([pos, neg]))
        rank = np.empty(len(order)); rank[order] = np.arange(1, len(order) + 1)
        return float((rank[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))

    print(f"영상 {len(rows)}개 (정답 있는 1인칭 {int((y >= 0).sum())}개), 특징 {len(feat_cols)}개, 온도 {T:.2f}")
    for name, msk in (("학습(교차)", lab), ("개발", ~is_train & (y >= 0))):
        yy, pp = y[msk], p[msk]
        acc = float((pp.argmax(1) == yy).mean())
        base = max(float((yy == 0).mean()), float((yy == 1).mean()))
        conf = pp.max(1)
        hi = conf >= 0.8
        print(f"  {name:8s} n={msk.sum()}  정확도 {acc:.1%}  (다수 클래스 {base:.1%})  AUC {auc(pp[:, 0], yy):.3f}  "
              f"확신 0.8 이상 {hi.mean():.1%}에서 정확도 {float((pp[hi].argmax(1) == yy[hi]).mean()) if hi.any() else 0:.1%}")

    imp = sorted(zip(final.feature_importance("gain"), feat_cols), reverse=True)[:8]
    print("  중요 특징: " + ", ".join(f"{c}" for _, c in imp))

    os.makedirs(args.out, exist_ok=True)
    for s in ("train", "dev"):
        path = os.path.join(args.out, f"ego_{s}.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["video_name", "p_A"])
            for i, r in enumerate(rows):
                if r["split"] == s:
                    w.writerow([r["video_name"], round(float(p[i, 0]), 4)])
        print(f"저장: {os.path.relpath(path, C.PROJECT)}")

    # 유형별 촬영 차량 비율 p(e | t) (학습 세트). 재순위에서 분류기 확률과 함께 쓴다 (c3_rescore.py 결합 방식)
    import collections
    cnt = collections.defaultdict(collections.Counter)
    for r in rows:
        if r["split"] == "train" and r["ego"] in CLASSES and r["type"]:
            cnt[int(r["type"])][r["ego"]] += 1
    path = os.path.join(args.out, "ego_type_prior.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["type", "n_A", "n_B", "p_A"])   # p_A는 라플라스 1을 더한 값
        for t in sorted(cnt):
            a, b = cnt[t]["A"], cnt[t]["B"]
            w.writerow([t, a, b, round((a + 1) / (a + b + 2), 4)])
    print(f"저장: {os.path.relpath(path, C.PROJECT)}  (유형 {len(cnt)}개)")


if __name__ == "__main__":
    main()
