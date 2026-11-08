"""
M3 상황 추출 - 속성표 만들기와 그룹 대칭 검사 (attributes.py)

유형마다 M3가 예측할 속성 4개의 정답 값을 정한다. 1인칭 영상은 촬영 차량 = B(내 차), 상대 차 = A.
    b_signal     내 차가 교차로에 들어갈 때 신호   green / green_left / red / yellow
    b_entry      진입 순서                       first(내 차 먼저) / later(상대 먼저) / simultaneous(동시)
    a_direction  상대 차가 오는 쪽 (도표 표기)      left / right / opposite
    b_progress   내 차 진행                       straight / left / right / uturn / lane_change
값이 비어 있으면 그 유형에는 해당 속성이 없다(재순위 점수에 넣지 않음).
a_signal, a_progress는 A 쪽 값이다. 1인칭이라도 촬영 차량이 A인 영상이 있어서(party.py), 그때는 A 쪽 값을 내 차 값으로 쓴다.

진입 순서는 (선진입)/(후진입) 표기만 쓰면 짝 유형(21, 27, 31, 37, 40)에 정답이 없어서,
같은 묶음 안에서 표기가 없는 유형을 '동시진입'(simultaneous)으로 둔다 (인정기준의 동시진입 도표).

헷갈리는 유형 묶음(GROUPS)은 계획서 정의를 그대로 쓴다:
    유형 설명문에서 [..] 표기와 (선/후/동시)진입 표기만 다른 유형끼리 묶음. 14묶음, 테스트 239건, 단서 없을 때 상한 88.4%.
그룹 대칭 검사: 같은 묶음의 유형은 값이 있는 속성의 종류가 같아야 한다. 아니면 재순위에서 속성 개수만큼 유불리가 생긴다.

사용법 (P-Project 폴더에서):
    python situation/attributes.py
결과:
    situation/attribute_table.csv   유형별 속성 (유형표에서 나온 표라 GitHub에 올려도 됨)
    화면 출력                        대칭 검사, 묶음별 구분 가능 여부, 세트별 1인칭 정답 수 (집계만)
"""
import argparse, collections, csv, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data_eval")

ATTRS = ["b_signal", "b_entry", "a_direction", "b_progress"]

GROUPS = [[21, 22, 23], [27, 28, 29], [31, 33, 34], [37, 38, 39], [40, 41],
          [60, 63, 65], [61, 62], [66, 67, 68], [69, 70], [71, 72, 75],
          [80, 81, 82], [83, 84], [86, 87, 88], [112, 113]]


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def direction(text, b_text=""):
    s = text.replace(" ", "")
    if "마주보며" in s or "맞은편" in b_text:
        return "opposite"
    if re.search(r"오른쪽|우측도로", s):
        return "right"
    if re.search(r"왼쪽|좌측도로", s):
        return "left"
    return ""


def progress(text):
    s = re.sub(r"\[[^\]]*\]|\([^)]*\)|《[^》]*》", "", text).replace(" ", "")
    if "유턴" in s:
        return "uturn"
    if "좌회" in s:          # 원문에 '좌회진' 오타가 있음
        return "left"
    if "우회전" in s:
        return "right"
    if "진로변경" in s or "차로변경" in s:
        return "lane_change"
    if "직진" in s:
        return "straight"
    return ""


def build_table(types):
    group_of = {t: gi for gi, g in enumerate(GROUPS) for t in g}
    entry_groups = {group_of[t] for t, r in types.items() if r["first_entry"] and t in group_of}
    table = {}
    for t, r in types.items():
        if r["first_entry"]:
            entry = {"B": "first", "A": "later"}[r["first_entry"]]
        elif group_of.get(t) in entry_groups:
            entry = "simultaneous"
        else:
            entry = ""
        table[t] = {"type": t, "group": group_of.get(t, ""),
                    "b_signal": r["B_signal_entry"],
                    "b_entry": entry,
                    "a_direction": direction(r["a_progress_full"], r["b_progress_full"]),
                    "b_progress": progress(r["b_progress_full"]),
                    "a_signal": "" if r["A_signal_entry"] == "no_signal" else r["A_signal_entry"],
                    "a_progress": progress(r["a_progress_full"]),
                    "a_progress_full": r["a_progress_full"], "b_progress_full": r["b_progress_full"]}
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--types", default=os.path.join(DATA, "situation_types.csv"))
    ap.add_argument("--labels", default=os.path.join(DATA, "labels.csv"))
    ap.add_argument("--splits", default=os.path.join(DATA, "splits", "v2"))
    ap.add_argument("--out", default=os.path.join(HERE, "attribute_table.csv"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    types = {int(r["type"]): r for r in read_csv(args.types)}
    table = build_table(types)

    cols = ["type", "group"] + ATTRS + ["a_signal", "a_progress", "a_progress_full", "b_progress_full"]
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for t in sorted(table):
            w.writerow(table[t])
    print(f"저장: {args.out} (유형 {len(table)}개)\n")

    # 1. 그룹 대칭 검사
    print("[그룹 대칭 검사]")
    bad = 0
    for gi, g in enumerate(GROUPS):
        sets = {t: tuple(a for a in ATTRS if table[t][a]) for t in g if t in table}
        if len(set(sets.values())) > 1:
            bad += 1
            print(f"  묶음 {gi} {g}: 속성 종류가 다름 {sets}")
    print(f"  {'통과' if bad == 0 else f'실패 {bad}묶음'}\n")

    # 2. 묶음 안에서 속성 값으로 유형을 구분할 수 있는가 (1인칭 기준)
    labels = read_csv(args.labels)
    split_of = {}
    for s in ("train", "dev", "test"):
        for r in read_csv(os.path.join(args.splits, f"{s}.csv")):
            split_of[r["video_name"]] = s
    test_cnt = collections.Counter(int(r["type"]) for r in labels if split_of.get(r["video_name"]) == "test")
    print("[묶음별 구분 가능 여부] 같은 묶음에서 속성 값이 모두 다르면 M3 단서로 구분 가능")
    for gi, g in enumerate(GROUPS):
        vecs = {t: tuple(table[t][a] for a in ATTRS) for t in g}
        ok = len(set(vecs.values())) == len(g)
        diff = [a for a in ATTRS if len({table[t][a] for t in g}) > 1]
        n = sum(test_cnt[t] for t in g)
        print(f"  묶음 {gi:2d} {str(g):14s} 테스트 {n:3d}건  {'구분 가능' if ok else '구분 불가'}  (다른 속성: {', '.join(diff) or '없음'})")
    print()

    # 3. 세트별 1인칭 정답 수 (집계만 출력)
    print("[세트별 1인칭 정답 수]")
    for s in ("train", "dev", "test"):
        rs = [r for r in labels if split_of.get(r["video_name"]) == s and r["pov"] == "1" and int(r["type"]) in table]
        parts = []
        for a in ATTRS:
            c = collections.Counter(table[int(r["type"])][a] for r in rs if table[int(r["type"])][a])
            parts.append(f"{a} {sum(c.values())} {dict(c.most_common())}")
        print(f"  {s} 1인칭 {len(rs)}건")
        for p in parts:
            print(f"    {p}")


if __name__ == "__main__":
    main()
