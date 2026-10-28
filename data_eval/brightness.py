"""
M1 데이터·평가 - 야간 영상 표시 (brightness.py)

라벨에 날씨·주야 정보가 없어서(계획서 6.1) 프레임 밝기로 야간 영상을 자동 분류한다.
영상마다 16장의 밝기(0~255)를 재서 frames/brightness.csv에 저장하고 is_night(1/0)를 표시한다.
evaluate.py가 이 파일을 읽어 '야간/주간' 부분집합 점수를 낸다.

핵심: 화면 녹화 프로그램 등으로 생긴 '검은 테두리'를 먼저 잘라내고, 실제 화면 부분만 잰다.
      (테두리를 자르지 않으면 낮 영상이 어둡게 재져서 야간으로 잘못 판정된다)

재는 값 (16장 평균, 테두리 제외):
    c_top   화면 위쪽 1/3(하늘·건물)의 평균 밝기
    c_p75   화면 밝기 상위 25% 지점 (전조등 빛이 일부 있어도 크게 흔들리지 않음)
    crop    잘라낸 테두리 비율 (참고용)

판정 (기본값):  c_top < 50  이거나  (c_top < 70 이고 c_p75 < 70)  이면 야간
    낮밤이 헷갈리는 영상 97개를 사람이 직접 보고 정한 기준 (틀린 것 3개: 흐린 낮 2개, 비 오는 밤 1개)

사용법 (m1_데이터평가 폴더에서):
    python brightness.py                         # 밝기 재기 + 판정 + 확인용 그림
    python brightness.py --top-dark 45           # 기준만 바꿔 다시 판정 (밝기는 다시 재지 않음)
    python brightness.py --remeasure             # 밝기를 처음부터 다시 잼

결과:
    frames/brightness.csv        영상별 밝기 값과 is_night
    frames/brightness_check.jpg  야간 판정 중 가장 밝은 12개 + 주간 판정 중 가장 어두운 12개
"""
import argparse, csv, os
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = ["video_name", "c_top", "c_p75", "c_mean", "crop", "is_night"]


def imread(path, flags=None):
    """한글이 들어간 경로도 읽히게 (윈도우의 cv2.imread는 한글 경로를 못 읽음)"""
    import cv2
    import numpy as np
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR if flags is None else flags)


def imwrite(path, img, params=()):
    """한글이 들어간 경로에도 저장되게"""
    import cv2
    ok, buf = cv2.imencode(os.path.splitext(path)[1], img, list(params))
    if ok:
        buf.tofile(path)
    return ok


def content_box(g):
    """가장자리의 '고르게 검은' 줄(테두리)을 잘라낸 화면 영역 (위, 아래, 왼쪽, 오른쪽)"""
    h, w = g.shape
    blk_r = (g.mean(1) < 14) & (g.std(1) < 10)
    blk_c = (g.mean(0) < 14) & (g.std(0) < 10)
    t, b, l, r = 0, h, 0, w
    while t < h and blk_r[t]:
        t += 1
    while b > t and blk_r[b - 1]:
        b -= 1
    while l < w and blk_c[l]:
        l += 1
    while r > l and blk_c[r - 1]:
        r -= 1
    if (b - t) < h * 0.2 or (r - l) < w * 0.2:  # 거의 전부 검으면(아주 어두운 밤) 자르지 않음
        return 0, h, 0, w
    return t, b, l, r


def measure(vdir):
    import cv2
    import numpy as np
    tops, p75s, means, crops = [], [], [], []
    for k in range(16):
        g = imread(os.path.join(vdir, f"{k:02d}.jpg"), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        t, b, l, r = content_box(g)
        c = g[t:b, l:r]
        tops.append(float(c[: max(1, c.shape[0] // 3)].mean()))
        p75s.append(float(np.percentile(c, 75)))
        means.append(float(c.mean()))
        crops.append(1 - c.size / g.size)
    if not tops:
        return None
    avg = lambda v: round(sum(v) / len(v), 3)
    return avg(tops), avg(p75s), avg(means), avg(crops)


def judge(r, a):
    return int(r["c_top"] < a.top_dark or (r["c_top"] < a.top_dim and r["c_p75"] < a.p75_dim))


def check_image(rows, frames, path):
    import cv2
    import numpy as np
    rows = sorted(rows, key=lambda r: r["c_top"])
    night = [r for r in rows if r["is_night"]][-12:]
    day = [r for r in rows if not r["is_night"]][:12]
    tiles = []
    for r in night + day:
        im = imread(os.path.join(frames, r["video_name"], "08.jpg"))
        if im is None:
            continue
        im = cv2.resize(im, (320, 180))
        tag = f"{'NIGHT' if r['is_night'] else 'day'} top={r['c_top']:.0f} p75={r['c_p75']:.0f}"
        cv2.rectangle(im, (0, 0), (320, 22), (0, 0, 0), -1)
        cv2.putText(im, tag, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 200, 255) if r["is_night"] else (255, 255, 255), 1)
        tiles.append(im)
    if not tiles:
        return
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
    imwrite(path, grid, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default=os.path.join(HERE, "frames"))
    ap.add_argument("--top-dark", type=float, default=50.0, help="c_top이 이보다 작으면 야간")
    ap.add_argument("--top-dim", type=float, default=70.0, help="c_top이 이보다 작고")
    ap.add_argument("--p75-dim", type=float, default=70.0, help="c_p75도 이보다 작으면 야간")
    ap.add_argument("--remeasure", action="store_true", help="저장된 값을 무시하고 다시 잼")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = ap.parse_args()

    out = os.path.join(args.frames, "brightness.csv")
    rows = []
    if os.path.exists(out) and not args.remeasure:
        with open(out, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames and "c_top" in reader.fieldnames:  # 이전 방식(top_y) 파일이면 다시 잰다
                rows = [dict(r, **{k: float(r[k]) for k in ("c_top", "c_p75", "c_mean", "crop")}) for r in reader]
        if rows:
            print(f"저장된 밝기 {len(rows)}개를 씁니다. (다시 재려면 --remeasure)")
    if not rows:
        names = sorted(d for d in os.listdir(args.frames) if os.path.isdir(os.path.join(args.frames, d)))
        print(f"영상 {len(names)}개 밝기 재는 중... (검은 테두리 제외)")
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, (n, m) in enumerate(zip(names, ex.map(measure, [os.path.join(args.frames, n) for n in names],
                                                          chunksize=32)), 1):
                if m:
                    rows.append({"video_name": n, "c_top": m[0], "c_p75": m[1], "c_mean": m[2], "crop": m[3]})
                if i % 1000 == 0:
                    print(f"  {i}/{len(names)}")
    if not rows:
        raise SystemExit(f"프레임을 하나도 읽지 못했습니다. --frames 경로를 확인하세요: {args.frames}")

    for r in rows:
        r["is_night"] = judge(r, args)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows({k: r[k] for k in COLS} for r in rows)

    n_night = sum(r["is_night"] for r in rows)
    n_crop = sum(1 for r in rows if r["crop"] > 0.05)
    print(f"\n기준 c_top < {args.top_dark:g} 또는 (c_top < {args.top_dim:g} 그리고 c_p75 < {args.p75_dim:g})")
    print(f"야간 {n_night}개 / 전체 {len(rows)}개 ({100 * n_night / len(rows):.1f}%)")
    print(f"검은 테두리를 잘라낸 영상 {n_crop}개")
    check_image(rows, args.frames, os.path.join(args.frames, "brightness_check.jpg"))
    print(f"저장: {out}\n확인용 그림: {os.path.join(args.frames, 'brightness_check.jpg')}"
          "  (위 2줄=야간 판정 중 가장 밝은 것, 아래 2줄=주간 판정 중 가장 어두운 것)")


if __name__ == "__main__":
    main()
