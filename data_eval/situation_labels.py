"""
M1 데이터·평가 - 신호 색·진입 순서 정답 자동 생성 (situation_labels.py)

계획서 6.1 '정답이 없는 부분: 신호·진입 순서의 정답은 유형 설명문에서 자동으로 만든다'에 해당한다.
사고 유형표(type_table.csv)의 A·B 진행 설명에서
    - 신호 표시: [녹색신호], [적색신호], [황색신호], [녹색 좌회전 신호], [무신호] …
    - 진입 순서: (선진입), (후진입)
를 읽어 영상마다 정답을 만든다. 상황 추출(M3)의 신호 색·진입 순서 결과를 채점할 때 쓴다.

1인칭 영상의 '내 차'(촬영 차량)를 A·B 중 어느 쪽으로 볼지 (--me-rule):
    frame     (기본): 프레임 라벨에서 화면에 박스가 없는 쪽을 촬영 차량으로 본다 (ego_side.py → ego_sides.csv,
                      M3 situation/party.py와 같은 규칙). 정할 수 없는 영상(약 5%)만 low_fault로 채운다.
    low_fault       : 과실이 더 적은 쪽을 촬영 차량으로 본다 (rate_A < 50 → A, 그 외 → B).
    spec            : 데이터 설명서대로 항상 B ('1인칭의 경우 본인을 사고객체 B로 간주').
  수작업 검토(영상 160개)와 비교한 일치율: spec 신호 60% / 진입 순서 64%, low_fault 81% / 82%,
  frame(+low_fault) 84% / 97%. 설명서와 달리 촬영 차량이 A인 영상이 절반이 넘는다.
  영상마다 고른 쪽은 me_side 열에 남긴다.

신호 값:
    green       녹색 (직진·좌회전 동시 녹색 포함)
    green_left  녹색 좌회전 신호
    yellow      황색
    red         적색
    no_signal   [무신호] (그 차량 쪽에는 신호등이 없음)
    (빈 칸)     설명에 신호 표시가 없음 → 신호 정답 없음, 채점에서 제외
  *_entry: 교차로에 들어갈 때 신호 (설명의 첫 번째 신호)
  *_collision: 충돌할 때 신호 (예: '[녹색신호], 직진, [적색신호] 충돌'이면 entry=green, collision=red)

사용법:
    python situation_labels.py
결과:
    situation_types.csv   유형별 신호·진입 순서 (사람이 검토하기 쉬운 표)
    situation_labels.csv  영상별 정답 (labels.csv와 같이 GitHub에 올리지 않음)
"""
import argparse, collections, csv, os, re

HERE = os.path.dirname(os.path.abspath(__file__))


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def norm_signal(tag):
    t = tag.replace(" ", "")
    if "무신호" in t:
        return "no_signal"
    if "좌회전" in t and "녹색" in t and "직진" not in t:
        return "green_left"
    if "녹색" in t:
        return "green"
    if "황색" in t:
        return "yellow"
    if "적색" in t:
        return "red"
    return ""


def parse_signals(text):
    """설명에서 신호 표시를 순서대로 뽑는다. [우측도로] 같은 신호 아닌 대괄호는 무시"""
    tags = [norm_signal(x) for x in re.findall(r"\[([^\]]*)\]", text) if "신호" in x]
    tags = [t for t in tags if t]
    if not tags:
        return "", ""
    return tags[0], tags[-1]


def parse_entry(a_text, b_text):
    if "(선진입)" in a_text or "(후진입)" in b_text:
        return "A"
    if "(선진입)" in b_text or "(후진입)" in a_text:
        return "B"
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=os.path.join(HERE, "labels.csv"))
    ap.add_argument("--type-table", default=os.path.join(HERE, "type_table.csv"))
    ap.add_argument("--splits", default=os.path.join(HERE, "splits", "v2"))
    ap.add_argument("--out-types", default=os.path.join(HERE, "situation_types.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "situation_labels.csv"))
    ap.add_argument("--me-rule", default="frame", choices=["frame", "low_fault", "spec"])
    ap.add_argument("--ego", default=os.path.join(HERE, "ego_sides.csv"), help="ego_side.py 결과")
    args = ap.parse_args()

    ego_of = {}
    if args.me_rule == "frame":
        if not os.path.exists(args.ego):
            raise SystemExit(f"{args.ego}가 없습니다. 먼저 python ego_side.py --data <01.데이터 폴더> 를 실행하세요.")
        ego_of = {r["video_name"]: r["ego"] for r in read_csv(args.ego)}
    tt = {int(r["type"]): r for r in read_csv(args.type_table)}
    labels = read_csv(args.labels)
    split_of = {}
    for s in ("train", "dev", "test", "excluded"):
        p = os.path.join(args.splits, f"{s}.csv")
        if os.path.exists(p):
            for r in read_csv(p):
                split_of[r["video_name"]] = s

    used = sorted({int(r["type"]) for r in labels})
    info = {}
    for t in used:
        a, b = tt[t]["a_progress_full"], tt[t]["b_progress_full"]
        ae, ac = parse_signals(a)
        be, bc = parse_signals(b)
        info[t] = {"type": t, "a_progress_full": a, "b_progress_full": b, "A_signal_entry": ae,
                   "A_signal_collision": ac, "B_signal_entry": be, "B_signal_collision": bc,
                   "first_entry": parse_entry(a, b)}
    tcols = ["type", "a_progress_full", "b_progress_full", "A_signal_entry", "A_signal_collision",
             "B_signal_entry", "B_signal_collision", "first_entry"]
    with open(args.out_types, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=tcols)
        w.writeheader()
        for t in used:
            w.writerow(info[t])

    vcols = ["video_name", "split", "pov", "type", "place_name", "A_signal_entry", "B_signal_entry",
             "A_signal_collision", "B_signal_collision", "first_entry", "my_signal_entry", "other_signal_entry",
             "my_signal_collision", "first_entry_me", "me_side"]
    out_rows = []
    for r in labels:
        t = int(r["type"])
        i = info[t]
        row = {"video_name": r["video_name"], "split": split_of.get(r["video_name"], ""), "pov": r["pov"],
               "type": t, "place_name": r["place_name"], **{k: i[k] for k in tcols[3:]}}
        if r["pov"] == "1":
            if args.me_rule == "spec":
                me = "B"
            elif args.me_rule == "frame" and ego_of.get(r["video_name"]) in ("A", "B"):
                me = ego_of[r["video_name"]]
            else:
                me = "A" if float(r["rate_A"] or 50) < 50 else "B"
            other = "B" if me == "A" else "A"
            row["me_side"] = me
            row["my_signal_entry"] = i[f"{me}_signal_entry"]
            row["other_signal_entry"] = i[f"{other}_signal_entry"]
            row["my_signal_collision"] = i[f"{me}_signal_collision"]
            row["first_entry_me"] = ("me" if i["first_entry"] == me else "other") if i["first_entry"] else ""
        else:
            row.update(my_signal_entry="", other_signal_entry="", my_signal_collision="", first_entry_me="", me_side="")
        out_rows.append(row)
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=vcols)
        w.writeheader()
        w.writerows(out_rows)

    # 요약
    print(f"유형 {len(used)}개 중 신호 정답이 있는 유형 {sum(1 for i in info.values() if i['A_signal_entry'] or i['B_signal_entry'])}개, "
          f"진입 순서 정답이 있는 유형 {sum(1 for i in info.values() if i['first_entry'])}개")
    print("\n세트별 정답 수 (1인칭 영상 기준: 내 차 신호 / 진입 순서)")
    for s in ("train", "dev", "test"):
        rs = [r for r in out_rows if r["split"] == s and r["pov"] == "1"]
        sig = collections.Counter(r["my_signal_entry"] for r in rs if r["my_signal_entry"])
        ent = collections.Counter(r["first_entry_me"] for r in rs if r["first_entry_me"])
        print(f"  {s:<5} 1인칭 {len(rs)}건 | 내 차 신호 {sum(sig.values())}건 {dict(sig)} | 진입 순서 {sum(ent.values())}건 {dict(ent)}")
    print(f"\n저장: {args.out_types}\n      {args.out}")


if __name__ == "__main__":
    main()
