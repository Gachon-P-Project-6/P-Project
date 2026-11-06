"""
M1 데이터·평가 - 중복 영상 찾기 (dedup_check.py)

계획서의 '중복 의심 22건'을 확인한다. 뽑아 둔 프레임(frames/)을 비교해서
같은 장면이 다른 이름으로 두 번 이상 들어간 영상을 찾는다.

방법: 영상마다 프레임 4장(00, 05, 10, 15)을 16x16 흑백으로 줄여 밝기 패턴(해시)을 만들고,
      4장 모두 거의 같으면(다른 칸 수 합계가 --max-diff 이하) 중복으로 본다.
      해상도나 압축만 다른 같은 영상도 잡힌다.

사용법 (data_eval 폴더에서, 노트북 CPU로 몇 분):
    python dedup_check.py
    python dedup_check.py --max-diff 20      # 더 느슨하게

결과:
    results/duplicates.csv   중복 묶음 (group, video_name, split, type, rate_A)
    화면에 요약: 묶음 수, 중복 영상 수, 세트를 넘나드는 중복(학습-테스트 등) 수
"""
import argparse, collections, csv, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FRAMES = (0, 5, 10, 15)
SIZE = 16


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def frame_hash(path):
    from PIL import Image
    im = Image.open(path).convert("L").resize((SIZE, SIZE), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32)
    return (a > np.median(a)).flatten()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default=os.path.join(HERE, "frames"))
    ap.add_argument("--labels", default=os.path.join(HERE, "labels.csv"))
    ap.add_argument("--splits", default=os.path.join(HERE, "splits", "v2"))
    ap.add_argument("--max-diff", type=int, default=12, help="프레임 4장의 다른 칸 수 합계 기준 (총 1024칸)")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "duplicates.csv"))
    args = ap.parse_args()

    labels = {r["video_name"]: r for r in read_csv(args.labels)}
    split_of = {}
    for s in ("train", "dev", "test", "excluded"):
        p = os.path.join(args.splits, f"{s}.csv")
        if os.path.exists(p):
            for r in read_csv(p):
                split_of[r["video_name"]] = s

    names, hashes, missing = [], [], 0
    for i, n in enumerate(sorted(labels)):
        vdir = os.path.join(args.frames, n)
        try:
            h = np.concatenate([frame_hash(os.path.join(vdir, f"{k:02d}.jpg")) for k in FRAMES])
        except (FileNotFoundError, OSError):
            missing += 1
            continue
        names.append(n)
        hashes.append(h)
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(labels)}")
    if not hashes:
        sys.exit(f"프레임을 찾지 못했습니다: {args.frames}")
    H = np.stack(hashes).astype(np.uint8)
    print(f"영상 {len(names)}개 비교 (프레임 없음 {missing}개)")

    # 묶기: 서로 다른 칸 수 <= max_diff 이면 같은 묶음 (union-find)
    parent = list(range(len(names)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    P = np.packbits(H, axis=1)                                   # (N, 128) 바이트로 묶어서 빠르게 비교
    pop = np.array([bin(v).count("1") for v in range(256)], dtype=np.uint16)
    for i in range(len(names)):
        d = pop[np.bitwise_xor(P[i + 1:], P[i])].sum(axis=1)
        for j in np.nonzero(d <= args.max_diff)[0]:
            a, b = find(i), find(i + 1 + int(j))
            if a != b:
                parent[b] = a

    groups = collections.defaultdict(list)
    for i, n in enumerate(names):
        groups[find(i)].append(n)
    dup = [sorted(g) for g in groups.values() if len(g) > 1]
    dup.sort()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cross, label_diff = 0, 0
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["group", "video_name", "split", "type", "rate_A"])
        for gi, g in enumerate(dup):
            for n in g:
                w.writerow([gi, n, split_of.get(n, ""), labels[n]["type"], labels[n]["rate_A"]])
            if len({split_of.get(n, "") for n in g}) > 1:
                cross += 1
            if len({labels[n]["type"] for n in g}) > 1:
                label_diff += 1
    extra = sum(len(g) - 1 for g in dup)
    print(f"\n중복 묶음 {len(dup)}개, 묶음에 든 영상 {sum(len(g) for g in dup)}개 (한 개씩 남기면 {extra}개가 중복)")
    print(f"  세트를 넘나드는 묶음(예: 학습-테스트) {cross}개  ← 있으면 테스트 점수가 부풀 수 있음")
    print(f"  같은 장면인데 유형 라벨이 다른 묶음 {label_diff}개")
    print(f"결과: {args.out}  (계획서: 중복 의심 22건)")


if __name__ == "__main__":
    main()
