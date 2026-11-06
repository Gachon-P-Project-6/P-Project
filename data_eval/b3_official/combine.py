"""
B3 공식 방식 재현 - 4개 요소 예측을 조합해 사고 유형 만들기 (combine.py)

공식 방식처럼 요소마다 가장 확률이 높은 값을 고른 뒤, 그 조합(장소, 특징, A, B)을
학습 데이터의 '조합 → 유형' 표에서 찾는다.
  - 1위: 각 요소의 1위 값 조합. 학습 데이터에 없는 조합이면 유형 = -1(존재하지 않는 조합)로 둔다.
         → 공식 방식의 약점(없는 조합 출력)이 '존재하지 않는 출력 비율'로 측정된다.
  - 2·3위: 학습 데이터에 있는 조합 전체를 '요소 확률의 곱'으로 점수 매겨 정렬하고,
           1위와 다른 유형을 차례로 채운다.
  - 신뢰도(top1_prob): 4개 요소 1위 확률의 곱
  - 과실비율: 1위 유형의 기본과실. 1위가 없는 조합이면 '학습 데이터에 있는 조합 중 확률이 가장 높은 조합'의
              유형으로 대신 계산한다 (MAE 계산용, README에 명시).

torch 없이 numpy만으로 돈다.

사용법:
    python b3_official/combine.py --split dev --seed 1
    → predictions/b3_dev_seed1.csv  (evaluate.py로 채점)
"""
import argparse, collections, csv, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ELEMENTS, ROOT, load_split, read_csv  # noqa: E402

ORDER = ["place", "feature", "a", "b"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--runs", default=os.path.join(ROOT, "runs", "b3"))
    ap.add_argument("--labels", default=os.path.join(ROOT, "labels.csv"))
    ap.add_argument("--splits", default=os.path.join(ROOT, "splits", "v2"))
    ap.add_argument("--type-table", default=os.path.join(ROOT, "type_table.csv"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    train_rows = load_split("train", args.labels, args.splits)
    combo2type = collections.defaultdict(collections.Counter)
    for r in train_rows:
        combo2type[tuple(int(r[ELEMENTS[e]]) for e in ORDER)][int(r["type"])] += 1
    combo2type = {c: cnt.most_common(1)[0][0] for c, cnt in combo2type.items()}
    rate = {int(r["type"]): int(r["rate_A"]) for r in read_csv(args.type_table)}

    data = {}
    for e in ORDER:
        path = os.path.join(args.runs, f"{e}_seed{args.seed}", f"probs_{args.split}.npz")
        if not os.path.exists(path):
            sys.exit(f"없음: {path}  (train_element.py --element {e} --seed {args.seed} 를 먼저 실행)")
        z = np.load(path, allow_pickle=False)
        data[e] = (list(z["names"]), z["probs"], [int(c) for c in z["classes"]])
    names = data["place"][0]
    for e in ORDER[1:]:
        if data[e][0] != names:
            sys.exit(f"{e}의 영상 순서가 place와 다릅니다.")

    pos = {e: {c: j for j, c in enumerate(data[e][2])} for e in ORDER}

    def score_combo(combo, i):
        sc = 1.0
        for e, v in zip(ORDER, combo):
            j = pos[e].get(v)
            sc *= float(data[e][1][i][j]) if j is not None else 0.0
        return sc

    out = args.out or os.path.join(ROOT, "predictions", f"b3_{args.split}_seed{args.seed}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    n_invalid = 0
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["video_name", "top1_type", "top1_prob", "top2_type", "top2_prob", "top3_type", "top3_prob",
                    "pred_rate_A", "pred_place", "pred_feature", "pred_a", "pred_b"])
        for i, name in enumerate(names):
            # 1위: 요소마다 1위 값을 그대로 조합 (공식 방식)
            best_combo, best_p = [], 1.0
            for e in ORDER:
                p, cls = data[e][1][i], data[e][2]
                j = int(np.argmax(p))
                best_combo.append(cls[j])
                best_p *= float(p[j])
            best_combo = tuple(best_combo)
            t1 = combo2type.get(best_combo, -1)
            if t1 == -1:
                n_invalid += 1
            # 학습 데이터에 있는 조합 전체에 점수(요소 확률의 곱)를 매겨 정렬
            valid = sorted(((t, score_combo(c, i)) for c, t in combo2type.items()), key=lambda x: -x[1])
            others = []
            for t, p in valid:
                if t != t1 and t not in [o[0] for o in others]:
                    others.append((t, p))
                if len(others) == 2:
                    break
            others += [("", "")] * (2 - len(others))
            fallback_type = t1 if t1 != -1 else (valid[0][0] if valid else None)
            pr = rate.get(fallback_type, "") if fallback_type is not None else ""
            w.writerow([name, t1, round(best_p, 6), others[0][0], others[0][1] if others[0][1] == "" else round(others[0][1], 6),
                        others[1][0], others[1][1] if others[1][1] == "" else round(others[1][1], 6), pr, *best_combo])
    print(f"저장: {out}  ({len(names)}건, 존재하지 않는 조합 {n_invalid}건)")


if __name__ == "__main__":
    main()
