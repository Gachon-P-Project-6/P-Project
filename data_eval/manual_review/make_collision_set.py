"""
M1 데이터·평가 - 충돌 시점 수작업 정답용 영상 고르기 (make_collision_set.py)

M3(상황 추출)의 충돌 시점 추정을 평가하려면 '실제로 부딪힌 순간'의 정답이 필요하다.
AI Hub 라벨에는 충돌 프레임이 없으므로, 개발 세트(v2) 1인칭 영상 60개에 사람이 충돌 시각을 표시한다.

고르는 방법: 개발 세트 1인칭 영상(388개)에서 교차로 종류 비율대로 60개 (seed 11)
결과: manual_review/collision_list.csv  (no, video_name, file, place_name)
테스트 세트용(최종 확인, M3에 공유하지 않음): --set test → manual_review/collision_list_test.csv (파일 이름 t01_...)

다음 단계:
    1) python manual_review/export_review_videos.py --data "<원천데이터>\\01.데이터" \\
           --list manual_review/collision_list.csv --out manual_review/collision_videos
    2) manual_review/collision_tool.html 을 브라우저(크롬·엣지)로 열고 collision_videos 영상 60개를 불러와 표시
    3) 내려받은 collision_labels.csv 를 manual_review 폴더에 두고
       python manual_review/evaluate_collision.py --pred <M3 situation_dev.jsonl 또는 csv>
"""
import argparse, collections, csv, os, random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def read_csv(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--split", default="v2")
    ap.add_argument("--set", default="dev", choices=["dev", "test"],
                    help="dev: M3 설정 고르기용(공유함) / test: 최종 확인용(M3에 공유하지 않음)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    prefix = "c" if args.set == "dev" else "t"
    if not args.out:
        args.out = os.path.join(HERE, "collision_list.csv" if args.set == "dev" else "collision_list_test.csv")

    lab = {r["video_name"]: r for r in read_csv(os.path.join(ROOT, "labels.csv"))}
    dev = [r["video_name"] for r in read_csv(os.path.join(ROOT, "splits", args.split, f"{args.set}.csv"))]
    pool = [v for v in dev if lab[v]["pov"] == "1"]
    by_place = collections.defaultdict(list)
    for v in sorted(pool):
        by_place[lab[v]["place_name"]].append(v)

    rng = random.Random(args.seed)
    # 교차로 종류 비율대로 몫을 나누고(최소 3개), 남는 자리는 큰 종류부터 채운다
    quota = {p: max(3, round(args.n * len(vs) / len(pool))) for p, vs in by_place.items()}
    while sum(quota.values()) > args.n:
        quota[max(quota, key=quota.get)] -= 1
    while sum(quota.values()) < args.n:
        quota[max(by_place, key=lambda p: len(by_place[p]) - quota[p])] += 1
    pick = []
    for p, vs in by_place.items():
        pick += rng.sample(vs, quota[p])
    rng.shuffle(pick)

    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["no", "video_name", "file", "place_name"])
        for i, v in enumerate(pick, 1):
            w.writerow([i, v, f"{prefix}{i:02d}_{v}.mp4", lab[v]["place_name"]])
    print(f"{args.set} 1인칭 {len(pool)}개 중 {len(pick)}개 → {args.out}")
    print("교차로별:", {p: quota[p] for p in by_place})


if __name__ == "__main__":
    main()
