"""
M1 데이터·평가 - 헷갈리는 유형 묶음 만들기 (confusable_groups.py)

장소·장소 특징이 같고, 두 차량의 진행 방향 설명에서 신호 색([녹색신호] 등)과
진입 순서((선진입)/(후진입))만 다른 유형들을 하나의 묶음으로 만든다.
이 묶음은 '신호·진입 순서 단서가 없으면 구분하기 어려운 유형'으로, 부분집합 분석에 쓴다.

정의 (v2):
  - 진행 방향 설명은 type_table.csv의 a_progress_full / b_progress_full(PDF에서 줄바꿈으로 잘린 칸을 복원한 전체 문장)을 쓴다.
    v1은 잘린 a_progress_text를 써서 서로 다른 유형이 같은 묶음으로 잘못 합쳐졌다(41.7%).
  - 결과: 묶음 13개 안팎, 테스트 645건 중 246건(38.1%).
  - 상한: 묶음 안에서는 유형을 구분하지 못한다고 보고, 묶음마다 가장 많은 유형 하나만 맞힌다고 할 때의 정확도.
    테스트 기준으로 고르면 88.1%(이론적 상한), 학습 세트 최빈값으로 고르면 87.1%(현실적 상한).
  - 계획서 239건(37%)·88.4%와의 작은 차이는 집계 시점의 라벨 정리(불일치 영상 제외 등) 차이로 본다.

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
        return (p, normalize(tt[t]["a_progress_full"]), normalize(tt[t]["b_progress_full"]))

    groups = collections.defaultdict(set)
    for t in pf:
        groups[key(t)].add(t)
    multi = sorted((sorted(v) for v in groups.values() if len(v) > 1), key=lambda v: v[0])

    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["group_id", "type", "a_progress_text", "b_progress_text"])
        for gi, g in enumerate(multi):
            for t in g:
                w.writerow([gi, t, tt[t]["a_progress_full"], tt[t]["b_progress_full"]])
    n_types = sum(len(g) for g in multi)
    print(f"헷갈리는 유형 묶음 {len(multi)}개, 포함 유형 {n_types}개 → {args.out}")

    # 테스트 세트 비율과 상한 (splits 폴더가 있을 때)
    import os
    sp = os.path.join(os.path.dirname(os.path.abspath(args.labels)), "splits", "v2")
    if os.path.exists(os.path.join(sp, "test.csv")):
        def names(n):
            with open(os.path.join(sp, f"{n}.csv"), encoding="utf-8-sig") as f:
                return {r["video_name"] for r in csv.DictReader(f)}
        test, train = names("test"), names("train")
        by = {r["video_name"]: int(r["type"]) for r in rows}
        tr = [by[n] for n in test if n in by]
        trc = collections.Counter(by[n] for n in train if n in by)
        tec = collections.Counter(tr)
        conf = {t for g in multi for t in g}
        k = sum(t in conf for t in tr)
        best = {t: max(g, key=lambda x: trc[x]) for g in multi for t in g}
        real = sum(best.get(t, t) == t for t in tr)
        oracle = len(tr) - sum(sum(tec[t] for t in g) - max(tec[t] for t in g) for g in multi)
        print(f"테스트 {len(tr)}건 중 헷갈리는 유형 {k}건({k/len(tr):.1%}), "
              f"상한 {oracle/len(tr):.1%} (학습 최빈값 기준 {real/len(tr):.1%})")


if __name__ == "__main__":
    main()
