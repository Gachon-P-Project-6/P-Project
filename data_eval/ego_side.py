"""
M1 데이터·평가 - 1인칭 영상의 촬영 차량(내 차)이 A인지 B인지 프레임 라벨로 정하기 (ego_side.py)

AI Hub 이미지 라벨(TL_/VL_ 차대차_이미지_*.zip)의 프레임별 객체에는 isObjectA / isObjectB 표시가 있다.
1인칭 영상에서는 촬영 차량이 화면에 보이지 않으므로
    A 박스만 있음 → 내 차 = B
    B 박스만 있음 → 내 차 = A
    둘 다 있음 / 둘 다 없음 → 정할 수 없음 (빈칸)
M3(situation/party.py)와 같은 규칙이다. 팀 전체가 같은 '내 차' 기준을 쓰도록 M1 정답도 이 규칙을 따른다.

사용법 (data_eval 폴더에서, 몇 분):
    python ego_side.py --data "<원천데이터 폴더>\\095.교통사고 영상 데이터\\01.데이터"
결과:
    ego_sides.csv   video_name, n_A, n_B, ego   (AI Hub 라벨에서 나온 파일이라 GitHub에 올리지 않음)
그다음:
    python situation_labels.py      ('내 차' = 프레임 라벨 기준, 정할 수 없는 영상만 과실 적은 쪽)
"""
import argparse, collections, csv, json, os, sys, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
PLACES = ("사거리교차로(신호등없음)", "사거리교차로(신호등있음)", "회전교차로", "T자형교차로")


def find_zips(root):
    out = []
    for dirpath, _, files in os.walk(root):
        for fn in files:
            if fn.endswith(".zip") and fn[:3] in ("TL_", "VL_") and "_차대차_이미지_" in fn \
                    and any(p in fn for p in PLACES):
                out.append(os.path.join(dirpath, fn))
    return sorted(out)


def count_boxes(zip_path, names):
    cnt = collections.defaultdict(lambda: [0, 0])
    with zipfile.ZipFile(zip_path) as z:
        for m in z.namelist():
            if not m.endswith(".json"):
                continue
            v = m.replace("\\", "/").split("/")[0]
            if v not in names:
                continue
            try:
                d = json.loads(z.read(m).decode("utf-8-sig"))
            except Exception:
                continue
            for o in d.get("objects") or []:
                if len(o.get("bbox") or []) != 4:
                    continue
                if o.get("isObjectA"):
                    cnt[v][0] += 1
                if o.get("isObjectB"):
                    cnt[v][1] += 1
            cnt[v]  # 박스가 없어도 영상은 기록
    return dict(cnt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="AI Hub '01.데이터' 폴더 (라벨링데이터 zip이 들어 있는 곳)")
    ap.add_argument("--labels", default=os.path.join(HERE, "labels.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "ego_sides.csv"))
    args = ap.parse_args()

    with open(args.labels, encoding="utf-8-sig") as f:
        labels = {r["video_name"]: r for r in csv.DictReader(f)}
    zips = find_zips(args.data)
    if not zips:
        sys.exit("TL_/VL_ 차대차_이미지 라벨 zip을 찾지 못했습니다. --data 경로를 확인하세요.")
    counts = {}
    for zp in zips:
        part = count_boxes(zp, set(labels))
        print(f"  {os.path.basename(zp)}: 영상 {len(part)}개")
        for v, c in part.items():
            a = counts.setdefault(v, [0, 0])
            a[0] += c[0]
            a[1] += c[1]

    stat = collections.Counter()
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["video_name", "n_A", "n_B", "ego"])
        for v in sorted(labels):
            na, nb = counts.get(v, [0, 0])
            ego = ""
            if labels[v]["pov"] == "1":
                ego = "B" if na and not nb else "A" if nb and not na else ""
                stat[ego or "판정 불가"] += 1
            w.writerow([v, na, nb, ego])
    print(f"\n라벨 zip {len(zips)}개, 프레임 라벨 있는 영상 {len(counts)}개 / 전체 {len(labels)}개")
    print("1인칭 영상의 내 차:", dict(stat))
    print(f"결과: {args.out}")


if __name__ == "__main__":
    main()
