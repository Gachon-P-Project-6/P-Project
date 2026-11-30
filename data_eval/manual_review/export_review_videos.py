"""
M1 데이터·평가 - 검토할 영상 꺼내기 (export_review_videos.py)

review_list.csv의 영상 160개를 원천데이터 zip에서 꺼내 review_videos 폴더에 저장한다.
충돌 시점용: --list manual_review/collision_list.csv --out manual_review/collision_videos
파일 이름 앞에 시트 번호를 붙여서(001_, 002_ …) 평가자가 순서대로 볼 수 있게 한다.
이 폴더(약 1.2GB)를 두 평가자에게 공유 드라이브로 전달한다. (GitHub에 올리지 않음)

사용법 (m1_데이터평가 폴더에서):
    python manual_review/export_review_videos.py --data "<원천데이터 폴더>\\095.교통사고 영상 데이터\\01.데이터"
"""
import argparse, csv, os, shutil, sys, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="원천데이터 zip이 있는 '01.데이터' 폴더")
    ap.add_argument("--list", default=os.path.join(HERE, "review_list.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "review_videos"))
    args = ap.parse_args()

    with open(args.list, encoding="utf-8-sig", newline="") as f:
        want = {r["video_name"]: r["file"] for r in csv.DictReader(f)}
    os.makedirs(args.out, exist_ok=True)

    found = 0
    for dirpath, _, files in os.walk(args.data):
        for fn in files:
            if not (fn.endswith(".zip") and fn[:3] in ("TS_", "VS_") and "_영상_" in fn):
                continue
            with zipfile.ZipFile(os.path.join(dirpath, fn)) as z:
                for m in z.namelist():
                    name = os.path.splitext(os.path.basename(m))[0]
                    if name in want:
                        dst = os.path.join(args.out, want[name])
                        if not os.path.exists(dst):
                            with z.open(m) as src, open(dst, "wb") as out:
                                shutil.copyfileobj(src, out)
                        found += 1
            print(f"{fn}: 누적 {found}/{len(want)}")
    missing = len(want) - found
    print(f"\n완료: {found}개 저장 → {args.out}" + (f"  (못 찾은 영상 {missing}개)" if missing else ""))
    if missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
