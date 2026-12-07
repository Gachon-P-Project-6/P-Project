"""
M3 상황 추출 - 시점(1인칭/3인칭) 판별 (viewpoint.py)

설계 원칙상 시점 라벨은 입력으로 쓰지 않는다. 그래서 M3가 속성을 낼지(1인칭) 말지(3인칭)를 이 모델의 예측으로 정한다.
설계에서 시점은 M2(VideoMAE) 헤드의 하나이기도 하다. 이 모델은 M2 헤드가 나오기 전 M3 단독 실행용이고, 나오면 비교하거나 합친다.

3인칭 영상은 대부분 다른 차의 블랙박스라(학습 527개 중 504개) 카메라가 움직인다. 그래서 광류 크기만으로는 안 갈리고,
충돌 순간 흔들림, 충돌 뒤 급정거 여부, 화면에서 가장 큰 차의 크기 같은 features.py의 특징을 함께 쓴다.

학습: 학습 세트 전체(1인칭 + 3인칭). 이름 묶음 단위 5겹 교차 예측으로 온도를 맞추고, 학습 전체로 최종 모델을 만든다.
학습 세트 출력은 교차 예측 값이다.

사용법 (P-Project 폴더에서, features.py를 돌린 뒤, train_attrs.py 전에):
    python situation/viewpoint.py
결과:
    situation/models/viewpoint.txt, viewpoint.json   LightGBM 모델과 온도
    situation/out/viewpoint.csv                      video_name, split, p_first (1인칭일 확률), pred (1 / 3)
"""
import argparse, csv, json, os

import numpy as np

import common as C
from train_attrs import META, NFOLD, best_temperature, fit, soften

CLASSES = ["1", "3"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=os.path.join(C.HERE, "features.csv"))
    ap.add_argument("--out", default=os.path.join(C.HERE, "out"))
    ap.add_argument("--models", default=os.path.join(C.HERE, "models"))
    args = ap.parse_args()

    rows = C.read_csv(args.features)
    feat_cols = [c for c in rows[0] if c not in META]
    X = np.array([[float(r[c]) if r[c] != "" else np.nan for c in feat_cols] for r in rows])
    y = np.array([CLASSES.index(r["pov"]) if r["pov"] in CLASSES else -1 for r in rows])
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
    with open(os.path.join(args.models, "viewpoint.txt"), "w", encoding="utf-8") as f:   # save_model은 한글 경로에 못 씀
        f.write(final.model_to_string())
    with open(os.path.join(args.models, "viewpoint.json"), "w", encoding="utf-8") as f:
        json.dump({"classes": CLASSES, "temperature": T, "features": feat_cols}, f, ensure_ascii=False)

    p = soften(np.where(is_train[:, None], oof, final.predict(X)), T)
    pred = p.argmax(1)
    print(f"영상 {len(rows)}개, 특징 {len(feat_cols)}개, 온도 {T:.2f}")
    for name, msk in (("학습(교차)", is_train & (y >= 0)), ("개발", np.array([r["split"] == "dev" for r in rows]) & (y >= 0))):
        yy, pp = y[msk], pred[msk]
        print(f"  {name:8s} n={msk.sum()} (3인칭 {int((yy == 1).sum())})  정확도 {(yy == pp).mean():.1%}  "
              f"(최빈값 {(yy == 0).mean():.1%}, 설계 목표 97%)  1인칭 재현율 {(pp[yy == 0] == 0).mean():.1%}  3인칭 재현율 {(pp[yy == 1] == 1).mean():.1%}")
    imp = final.feature_importance("gain")
    print("  중요 특징:", ", ".join(feat_cols[i] for i in np.argsort(-imp)[:8]))

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "viewpoint.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video_name", "split", "p_first", "pred"])
        for r, q, c in zip(rows, p[:, 0], pred):
            w.writerow([r["video_name"], r["split"], round(float(q), 4), CLASSES[c]])
    print(f"저장: {path}")


if __name__ == "__main__":
    main()
