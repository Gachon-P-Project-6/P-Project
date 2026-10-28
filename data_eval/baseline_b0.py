"""
M1 데이터·평가 - B0 베이스라인 (baseline_b0.py)

영상을 보지 않고 찍는 '하한선' 예측을 만든다 (계획서 6.1 B0).
    b0_type    : 학습 데이터에서 가장 흔한 유형 1~3위를 모든 영상에 출력 (확률 = 학습 빈도)
                 과실비율은 1위 유형의 기본과실
    b0_const30 : 유형은 위와 같고, 과실비율만 모든 영상에 30으로 출력

사용법:
    python baseline_b0.py --split dev --outdir predictions
    → predictions/b0_type_dev.csv, predictions/b0_const30_dev.csv
"""
import argparse, collections, csv, os

HERE = os.path.dirname(os.path.abspath(__file__))


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--labels", default=os.path.join(HERE, "labels.csv"))
    ap.add_argument("--splits", default=os.path.join(HERE, "splits", "v1"))
    ap.add_argument("--outdir", default=os.path.join(HERE, "predictions"))
    args = ap.parse_args()

    labels = {r["video_name"]: r for r in read_csv(args.labels)}
    train = [labels[r["video_name"]] for r in read_csv(os.path.join(args.splits, "train.csv"))]
    names = [r["video_name"] for r in read_csv(os.path.join(args.splits, f"{args.split}.csv"))]

    cnt = collections.Counter(int(r["type"]) for r in train)
    (t1, c1), (t2, c2), (t3, c3) = cnt.most_common(3)
    n = len(train)
    os.makedirs(args.outdir, exist_ok=True)
    cols = ["video_name", "top1_type", "top1_prob", "top2_type", "top2_prob", "top3_type", "top3_prob", "pred_rate_A"]
    for tag, rate in [("b0_type", ""), ("b0_const30", 30)]:
        path = os.path.join(args.outdir, f"{tag}_{args.split}.csv")
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for v in names:
                w.writerow([v, t1, round(c1 / n, 4), t2, round(c2 / n, 4), t3, round(c3 / n, 4), rate])
        print(f"저장: {path}  (1~3위 유형 {t1}, {t2}, {t3})")


if __name__ == "__main__":
    main()
