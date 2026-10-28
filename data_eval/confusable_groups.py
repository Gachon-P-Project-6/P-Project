"""
M1 데이터·평가 - 헷갈리는 유형 묶음 만들기 (confusable_groups.py)

장소·장소 특징이 같고, 두 차량의 진행 방향 설명에서 신호 색([녹색신호] 등)과
진입 순서((선진입)/(후진입))만 다른 유형들을 하나의 묶음으로 만든다.
이 묶음은 '신호·진입 순서 단서가 없으면 구분하기 어려운 유형'으로, 부분집합 분석에 쓴다.

※ 계획서의 239건(37%)·88.4%와는 정의가 조금 다를 수 있다(이 정의로는 약 41.7%, 상한 86.5%).
   팀에서 정의를 확정하면 normalize() 규칙만 고치면 된다.

사용법:
    python confusable_groups.py --labels labels.csv --type-table type_table.csv --out confusable_groups.csv
"""
import argparse, collections, csv, re


def normalize(text):
    s = re.sub(r"\[[^\]]*신호[^\]]*\]", "", text)   # [녹색신호], [녹색 좌회전 신호], [무신호] 등
    s = re.sub(r"\((선|후)진입\)", "", s)            # (선진입), (후진입)
    s = s.replace("충돌", "").replace(",", "")
    return re.sub(r"\s+", "", s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="labels.csv")
    ap.add_argument("--type-table", default="type_table.csv")
    ap.add_argument("--out", default="confusable_groups.csv")
    args = ap.parse_args()

    with open(args.type_table, encoding="utf-8-sig") as f:
        tt = {int(r["type"]): r for r in csv.DictReader(f)}
    with open(args.labels, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    # 유형별 대표 (장소, 장소특징) 코드: 라벨에서 가장 많이 나온 값
    pf = collections.defaultdict(collections.Counter)
    for r in rows:
        pf[int(r["type"])][(r["place"], r["feature"])] += 1

    def key(t):
        p = pf[t].most_common(1)[0][0]
        return (p, normalize(tt[t]["a_progress_text"]), normalize(tt[t]["b_progress_text"]))

    groups = collections.defaultdict(set)
    for t in pf:
        groups[key(t)].add(t)
    multi = sorted((sorted(v) for v in groups.values() if len(v) > 1), key=lambda v: v[0])

    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["group_id", "type", "a_progress_text", "b_progress_text"])
        for gi, g in enumerate(multi):
            for t in g:
                w.writerow([gi, t, tt[t]["a_progress_text"], tt[t]["b_progress_text"]])
    n_types = sum(len(g) for g in multi)
    print(f"헷갈리는 유형 묶음 {len(multi)}개, 포함 유형 {n_types}개 → {args.out}")


if __name__ == "__main__":
    main()
