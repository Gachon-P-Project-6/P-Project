"""
M3 상황 추출 - YOLO 2겹 교차 학습용 F1/F2 나누기 (make_folds.py)

학습 세트(splits/v1/train.csv) 영상을 반씩 F1, F2로 나눈다.
F1 모델은 F2 영상을, F2 모델은 F1 영상을 탐지해서 모든 특징이 '그 영상을 본 적 없는 YOLO'에서 나오게 한다.
개발·테스트 영상은 F1 모델로 탐지하므로 여기서 나누지 않는다.

- 이름 끝 두 토큰이 같은 영상(근접 중복 의심)은 같은 쪽에 둔다. 한쪽 모델이 거의 같은 영상을 보고 학습하면 교차 적합의 의미가 없어진다.
- 장소 4종 × 시점(1/3인칭)별로 두 쪽의 영상 수가 비슷하도록 묶음을 하나씩 배정한다.

사용법 (P-Project 폴더에서):
    python situation/make_folds.py
결과:
    situation/folds_v1.csv   video_name, fold (영상 ID만 담음)
"""
import argparse, collections, csv, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data_eval")


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def name_group(video_name):
    return "_".join(video_name.split("_")[-2:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=os.path.join(DATA, "labels.csv"))
    ap.add_argument("--train", default=os.path.join(DATA, "splits", "v1", "train.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "folds_v1.csv"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    info = {r["video_name"]: r for r in read_csv(args.labels)}
    train = [r["video_name"] for r in read_csv(args.train)]

    groups = collections.defaultdict(list)
    for v in train:
        groups[name_group(v)].append(v)
    keys = sorted(groups)
    random.Random(args.seed).shuffle(keys)
    keys.sort(key=lambda k: -len(groups[k]))   # 큰 묶음부터 배정 (같은 크기 안에서는 섞인 순서)

    stratum = lambda v: (info[v]["place_name"], info[v]["pov"])
    count = {"F1": collections.Counter(), "F2": collections.Counter()}
    total = collections.Counter()
    fold_of = {}
    for k in keys:
        need = collections.Counter(stratum(v) for v in groups[k])
        # 이 묶음을 넣었을 때 층별 차이가 더 작아지는 쪽, 같으면 전체 수가 적은 쪽
        def cost(f):
            o = "F2" if f == "F1" else "F1"
            return (sum(abs(count[f][s] + n - count[o][s]) for s, n in need.items()), total[f])
        f = min(("F1", "F2"), key=cost)
        for v in groups[k]:
            fold_of[v] = f
        count[f].update(need)
        total[f] += len(groups[k])

    with open(args.out, "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["video_name", "fold"])
        for v in train:
            w.writerow([v, fold_of[v]])

    print(f"저장: {args.out}")
    print(f"F1 {total['F1']}  F2 {total['F2']}  (이름 묶음 {len(keys)}개, 2개 이상인 묶음 {sum(1 for k in keys if len(groups[k]) > 1)}개)")
    print("장소·시점별 (F1 / F2):")
    for s in sorted(set(count["F1"]) | set(count["F2"])):
        print(f"  {s[0]:16s} {s[1]}인칭  {count['F1'][s]:4d} / {count['F2'][s]:4d}")
    tc = {f: collections.Counter(info[v]["type"] for v in train if fold_of[v] == f) for f in ("F1", "F2")}
    only = {f: sorted((set(tc[f]) - set(tc["F2" if f == "F1" else "F1"])), key=int) for f in ("F1", "F2")}
    print(f"유형 수: F1 {len(tc['F1'])}  F2 {len(tc['F2'])}  (한쪽에만 있는 유형 F1 {len(only['F1'])}개, F2 {len(only['F2'])}개)")


if __name__ == "__main__":
    main()
