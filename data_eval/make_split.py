"""
M1 데이터·평가 - 데이터 분할 (make_split.py)

labels.csv를 읽어 학습 / 개발 / 테스트 분할 파일(영상 ID 목록)을 만든다.

분할 원칙 (계획서 4.3 '전처리와 데이터 나누기'):
  1. 테스트 = AI Hub 검증(Validation) 세트 645건 전부. 그대로 고정하고 모델 선택에 쓰지 않는다.
  2. AI Hub 학습(Training) 세트에서 라벨 검사에 걸린 영상(rate_mismatch)을 제외한다.
  3. 남은 학습 영상을 사고 유형별 층화 분할로 학습 / 개발(약 450건)로 나눈다.
     - 유형별로 같은 비율을 개발 세트에 배정한다.
     - 학습 영상이 10건 미만인 유형은 개발 세트에 넣지 않는다(학습 데이터 확보 우선).
  4. CCTV 영상(36건)은 제외하지 않고 flags로 남겨 부분집합 분석에 쓴다.

  5. (v2) 중복 영상(dedup_check.py 결과)을 처리한다. --dup를 주면:
     - 테스트 영상과 같은 장면인 학습 쪽 사본은 학습·개발에서 뺀다 (테스트 누수 방지).
     - 학습 쪽에서 같은 장면이 여러 개면 1개만 남긴다. 같은 장면인데 사고 유형 라벨이 서로 다르면
       어느 쪽이 맞는지 알 수 없으므로 그 묶음은 통째로 뺀다.
     - 개발 세트는 묶음 단위로 뽑으므로 학습과 개발 사이에도 같은 장면이 없다.
     - 테스트(AI Hub 검증 세트)는 바꾸지 않는다.

사용법:
    python make_split.py --labels labels.csv --out splits/v1 --seed 42 --dev-size 450
    python make_split.py --labels labels.csv --out splits/v2 --seed 42 --dev-size 450 --dup results/duplicates.csv

결과(영상 ID만 담긴 CSV이므로 GitHub에 올려도 된다):
    splits/v1/train.csv, dev.csv, test.csv, excluded.csv, split_info.txt
"""
import argparse, collections, csv, os, random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="labels.csv")
    ap.add_argument("--out", default=os.path.join("splits", "v1"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dev-size", type=int, default=450)
    ap.add_argument("--min-type-for-dev", type=int, default=10)
    ap.add_argument("--dup", default="", help="dedup_check.py 결과 (results/duplicates.csv). 주면 v2 규칙 적용")
    args = ap.parse_args()
    version = os.path.basename(os.path.normpath(args.out))

    with open(args.labels, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    test = [r for r in rows if r["split_source"] == "test"]
    pool = [r for r in rows if r["split_source"] == "train"]
    reason = {}
    for r in pool:
        if "rate_mismatch" in r["flags"] or "unknown_type" in r["flags"]:
            reason[r["video_name"]] = r["flags"]

    dup_note = []
    if args.dup:
        with open(args.dup, encoding="utf-8-sig") as f:
            groups = collections.defaultdict(list)
            for d in csv.DictReader(f):
                groups[d["group"]].append(d["video_name"])
        by_name = {r["video_name"]: r for r in rows}
        test_names = {r["video_name"] for r in test}
        n_test_copy = n_conflict = n_extra = 0
        for g in groups.values():
            g = [n for n in g if n in by_name]
            tr = sorted(n for n in g if n not in test_names and n not in reason)
            if not tr:
                continue
            if any(n in test_names for n in g):
                for n in tr:
                    reason[n] = "dup_of_test"
                n_test_copy += len(tr)
            elif len({by_name[n]["type"] for n in tr}) > 1:
                for n in tr:
                    reason[n] = "dup_label_conflict"
                n_conflict += len(tr)
            else:
                for n in tr[1:]:                       # 같은 장면은 이름순 첫 번째만 남김
                    reason[n] = "dup_extra_copy"
                n_extra += len(tr) - 1
        test_dup = sum(1 for g in groups.values() if sum(n in test_names for n in g) > 1)
        dup_note = [f"중복 처리(--dup): 테스트 사본 제외 {n_test_copy}, 라벨 충돌 묶음 제외 {n_conflict}, "
                    f"같은 장면 추가 사본 제외 {n_extra}  (테스트 안의 중복 묶음 {test_dup}개는 그대로 둠)"]

    excluded = [r for r in pool if r["video_name"] in reason]
    for r in excluded:
        r["exclude_reason"] = reason[r["video_name"]]
    pool = [r for r in pool if r["video_name"] not in reason]

    by_type = collections.defaultdict(list)
    for r in pool:
        by_type[r["type"]].append(r)

    eligible = {t: v for t, v in by_type.items() if len(v) >= args.min_type_for_dev}
    n_eligible = sum(len(v) for v in eligible.values())
    ratio = args.dev_size / n_eligible

    # 유형별 배정 수: 비율대로 내림 후, 남는 수는 소수점이 큰 유형부터 1개씩
    quota = {t: int(len(v) * ratio) for t, v in eligible.items()}
    remain = args.dev_size - sum(quota.values())
    frac = sorted(eligible, key=lambda t: (-(len(eligible[t]) * ratio - quota[t]), int(t)))
    for t in frac[:max(remain, 0)]:
        quota[t] += 1

    rng = random.Random(args.seed)
    train, dev = [], []
    for t in sorted(by_type, key=int):
        vids = sorted(by_type[t], key=lambda r: r["video_name"])
        rng.shuffle(vids)
        k = quota.get(t, 0)
        dev += vids[:k]
        train += vids[k:]

    os.makedirs(args.out, exist_ok=True)

    def write(name, rs, extra=()):
        with open(os.path.join(args.out, name), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["video_name", "aihub_split"] + list(extra))
            for r in sorted(rs, key=lambda r: r["video_name"]):
                w.writerow([r["video_name"], r["aihub_split"]] + [r[e] for e in extra])

    write("train.csv", train)
    write("dev.csv", dev)
    write("test.csv", test)
    write("excluded.csv", excluded, extra=("exclude_reason",))

    # 확인
    names = [r["video_name"] for r in train + dev + test]
    assert len(names) == len(set(names)), "분할 사이에 중복 영상이 있습니다"
    tr_types = {r["type"] for r in train}
    lines = [
        f"split {version} / seed={args.seed} / dev-size={args.dev_size} / min-type-for-dev={args.min_type_for_dev}",
        f"train {len(train)}  dev {len(dev)}  test {len(test)}  excluded(학습에서 제외) {len(excluded)}",
        f"유형 수: train {len(tr_types)}  dev {len({r['type'] for r in dev})}  test {len({r['type'] for r in test})}",
        f"dev에만 있고 train에 없는 유형: {sorted({r['type'] for r in dev} - tr_types)}",
        f"test 유형 중 train에 없는 유형: {sorted({r['type'] for r in test} - tr_types)}",
        "장소별 (train/dev/test): " + str({p: (sum(r['place_name'] == p for r in train),
                                            sum(r['place_name'] == p for r in dev),
                                            sum(r['place_name'] == p for r in test))
                                        for p in sorted({r['place_name'] for r in rows})}),
        f"1인칭 비율: train {sum(r['pov']=='1' for r in train)/len(train):.3f}  dev {sum(r['pov']=='1' for r in dev)/len(dev):.3f}  test {sum(r['pov']=='1' for r in test)/len(test):.3f}",
        f"CCTV: train {sum('cctv' in r['flags'] for r in train)}  dev {sum('cctv' in r['flags'] for r in dev)}  test {sum('cctv' in r['flags'] for r in test)}",
        f"test 중 과실비율 불일치(rate_mismatch, 제외하지 않음): {sum('rate_mismatch' in r['flags'] for r in test)}",
    ] + dup_note
    with open(os.path.join(args.out, "split_info.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
