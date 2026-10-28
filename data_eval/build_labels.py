"""
M1 데이터·평가 - 라벨 표 만들기 (build_labels.py)

AI Hub '교통사고 영상 데이터'의 영상 라벨 JSON(TL_/VL_ zip)을 읽어
영상 1개 = 1행인 라벨 표(labels.csv)를 만들고, 라벨 검사 결과와 기본 통계를 출력한다.

- zip을 풀지 않고 바로 읽는다. 파이썬 표준 라이브러리만 사용한다.
- JSON 형식 3종을 하나로 맞춘다.
    (1) accident_negligence_rate 하나          (2) accident_negligence_rateA / rateB
    (3) 유형 키가 traffic_accident_type 대신 accident_type
- type_table.csv(데이터 설명서 '대표도면' 표에서 추출)와 대조해 과실비율 불일치를 표시한다.

사용법 (이 파일이 있는 폴더에서):
    python build_labels.py --data "C:\\Users\\...\\095.교통사고 영상 데이터\\01.데이터"
옵션:
    --places 사거리교차로(신호등있음) 사거리교차로(신호등없음) T자형교차로 회전교차로   (기본값: 계획서 범위)
    --object 차대차   (기본값)
    --out labels.csv

주의: labels.csv는 AI Hub 데이터에서 나온 파일이므로 GitHub에 올리지 않는다(.gitignore).
"""
import argparse, collections, csv, io, json, os, sys, zipfile

DEFAULT_PLACES = ["사거리교차로(신호등있음)", "사거리교차로(신호등없음)", "T자형교차로", "회전교차로"]


def load_type_table(path):
    table = {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            table[int(r["type"])] = (int(r["rate_A"]), int(r["rate_B"]))
    return table


def find_zips(data_root, obj, places):
    """1.Training/.../TL_차대차_영상_XXX.zip, 2.Validation/.../VL_..._영상_XXX.zip 찾기"""
    found = []
    for dirpath, _, files in os.walk(data_root):
        for fn in files:
            if not fn.endswith(".zip"):
                continue
            name = fn[:-4]
            parts = name.split("_")
            if len(parts) < 4 or parts[0] not in ("TL", "VL") or parts[2] != "영상":
                continue
            place = "_".join(parts[3:])
            if parts[1] == obj and place in places:
                found.append((parts[0], place, os.path.join(dirpath, fn)))
    return sorted(found)


def normalize(d):
    """JSON 형식 3종을 하나로 맞춘다."""
    v = d["video"]
    rate_a = v.get("accident_negligence_rateA", v.get("accident_negligence_rate"))
    rate_b = v.get("accident_negligence_rateB")
    if "accident_negligence_rateA" in v:
        schema = "rateAB"
    else:
        schema = "rate_single"
    type_key = "traffic_accident_type" if "traffic_accident_type" in v else "accident_type"
    if type_key == "accident_type":
        schema += "+accident_type"
    return {
        "video_name": v["video_name"],
        "video_date": v.get("video_date", ""),
        "filming_way": v["filming_way"],
        "pov": v["video_point_of_view"],
        "rate_A": rate_a,
        "rate_B_label": "" if rate_b is None else rate_b,
        "type": v[type_key],
        "object": v["accident_object"],
        "place": v["accident_place"],
        "feature": v["accident_place_feature"],
        "a_progress": v["vehicle_a_progress_info"],
        "b_progress": v["vehicle_b_progress_info"],
        "schema": schema,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="'01.데이터' 폴더 경로")
    ap.add_argument("--object", default="차대차")
    ap.add_argument("--places", nargs="+", default=DEFAULT_PLACES)
    ap.add_argument("--type-table", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "type_table.csv"))
    ap.add_argument("--out", default="labels.csv")
    args = ap.parse_args()

    table = load_type_table(args.type_table)
    zips = find_zips(args.data, args.object, args.places)
    if not zips:
        sys.exit("zip 파일을 찾지 못했습니다. --data 경로를 확인하세요.")

    rows = []
    for prefix, place_name, path in zips:
        split = "train" if prefix == "TL" else "test"  # AI Hub 검증 세트 = 본 과제의 테스트
        n = 0
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                if info.is_dir() or not info.filename.lower().endswith(".json"):
                    continue
                d = json.load(io.TextIOWrapper(z.open(info), encoding="utf-8"))
                r = normalize(d)
                r["aihub_split"] = "Training" if prefix == "TL" else "Validation"
                r["split_source"] = split
                r["place_name"] = place_name
                rows.append(r)
                n += 1
        print(f"{os.path.basename(path)}: {n}건")

    # 라벨 검사
    for r in rows:
        std = table.get(r["type"])
        r["table_rate_A"] = "" if std is None else std[0]
        flags = []
        if std is None:
            flags.append("unknown_type")
        elif r["rate_A"] != std[0]:
            flags.append("rate_mismatch")
        if r["rate_B_label"] != "" and r["rate_A"] + r["rate_B_label"] != 100:
            flags.append("A+B!=100")
        if r["filming_way"] != "bb":
            flags.append("cctv")
        r["flags"] = ";".join(flags)

    cols = ["video_name", "aihub_split", "split_source", "place_name", "filming_way", "pov", "type",
            "rate_A", "rate_B_label", "table_rate_A", "object", "place", "feature", "a_progress", "b_progress",
            "video_date", "schema", "flags"]
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in sorted(rows, key=lambda x: (x["aihub_split"], x["place_name"], x["video_name"])):
            w.writerow({k: r[k] for k in cols})

    # 요약 통계 (계획서 숫자 재현)
    tr = [r for r in rows if r["split_source"] == "train"]
    te = [r for r in rows if r["split_source"] == "test"]
    print("\n=== 요약 ===")
    print(f"전체 {len(rows)}건 (학습 {len(tr)} / 테스트 {len(te)})")
    print("장소별:", dict(collections.Counter((r['split_source'], r['place_name']) for r in rows)))
    print("JSON 형식:", dict(collections.Counter(r['schema'] for r in rows)))
    print("촬영 방법:", dict(collections.Counter(r['filming_way'] for r in rows)),
          "/ 시점:", dict(collections.Counter(r['pov'] for r in rows)))
    ok = sum(1 for r in rows if "rate_mismatch" not in r["flags"] and "unknown_type" not in r["flags"])
    print(f"과실비율 = 유형표 기본과실: {ok}/{len(rows)} = {100*ok/len(rows):.2f}%")
    clean_tr = [r for r in tr if "rate_mismatch" not in r["flags"]]
    combo = lambda r: (r["place"], r["feature"], r["a_progress"], r["b_progress"])
    c2t = collections.defaultdict(collections.Counter)
    for r in tr:
        c2t[combo(r)][r["type"]] += 1
    det = sum(c.most_common(1)[0][1] for c in c2t.values())
    print(f"4개 요소 조합으로 유형 결정(학습): {100*det/len(tr):.2f}%")
    print(f"유형 수(학습): {len({r['type'] for r in tr})}개, 불일치 제외 후 {len({r['type'] for r in clean_tr})}개")
    print(f"조합 수(학습): {len({combo(r) for r in tr})}개, 불일치 제외 후 {len({combo(r) for r in clean_tr})}개")
    cnt = collections.Counter(r["type"] for r in tr)
    top_type, _ = cnt.most_common(1)[0]
    print(f"B0 최빈 유형({top_type}) 테스트 정확도: {100*sum(r['type']==top_type for r in te)/len(te):.2f}%")
    print(f"B0 상수 30% 테스트 MAE: {sum(abs(r['rate_A']-30) for r in te)/len(te):.2f}%p, "
          f"정확 일치: {100*sum(r['rate_A']==30 for r in te)/len(te):.2f}%")
    rare = sum(1 for r in te if cnt[r["type"]] < 30)
    print(f"희소 유형(학습 30건 미만) 테스트 비율: {rare}건 = {100*rare/len(te):.1f}%")
    print(f"테스트 5건 이상 유형 수: {sum(1 for v in collections.Counter(r['type'] for r in te).values() if v >= 5)}개")
    print("\n플래그:", dict(collections.Counter(f for r in rows for f in r["flags"].split(';') if f)))
    print(f"\n저장: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
