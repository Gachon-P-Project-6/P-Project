"""
M1 데이터·평가 - 영상 점검 + 프레임 추출 (extract_frames.py)

원천데이터 zip(TS_/VS_)을 풀지 않고 영상을 하나씩 꺼내서
  1) 영상 점검: 열리는지, fps, 프레임 수, 길이, 해상도, labels.csv와 짝이 맞는지
  2) 프레임 추출: 영상마다 16장을 고른 간격으로 뽑아 JPG로 저장
  3) 프레임 번호 대응표: 뽑은 프레임이 몇 초인지, AI Hub 이미지(15fps) 몇 번에 해당하는지
를 한 번에 한다.

필요한 것:  pip install opencv-python numpy

사용법 (m1_데이터평가 폴더에서):
    python extract_frames.py --data "<원천데이터 폴더>\\095.교통사고 영상 데이터\\01.데이터" --labels labels.csv --out frames

    먼저 시험:  --limit 20   (zip마다 20개만)
    작업 수:    --workers 6  (기본: CPU 코어 수 - 2)

결과:
    frames/<video_name>/00.jpg ~ 15.jpg  (세로 224px, 가로는 원본 비율 유지)
    frames/video_info.csv    영상별 점검 결과
    frames/frame_index.csv   프레임 번호 대응표
    frames/missing.csv       라벨은 있는데 영상이 없는 것 / 영상은 있는데 라벨이 없는 것

이미 뽑은 영상은 건너뛰므로 중간에 멈춰도 다시 실행하면 이어서 한다.
프레임은 AI Hub 데이터에서 나온 것이므로 GitHub에 올리지 않는다(팀 공유 드라이브 사용).
"""
import argparse, csv, os, sys, tempfile, zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

N_FRAMES = 16
HEIGHT = 224
AIHUB_IMAGE_FPS = 15


def find_zips(root):
    out = []
    for dirpath, _, files in os.walk(root):
        for fn in files:
            if fn.endswith(".zip") and (fn.startswith("TS_") or fn.startswith("VS_")) and "_영상_" in fn:
                out.append(os.path.join(dirpath, fn))
    return sorted(out)


def process_one(zip_path, member, out_dir):
    import cv2
    import numpy as np

    name = os.path.splitext(os.path.basename(member))[0]
    vdir = os.path.join(out_dir, name)
    info = {"video_name": name, "zip": os.path.basename(zip_path), "status": "", "fps": "", "n_frames": "",
            "duration_sec": "", "width": "", "height": "", "size_mb": ""}
    index_rows = []

    tmp = None
    try:
        with zipfile.ZipFile(zip_path) as z:
            zi = z.getinfo(member)
            info["size_mb"] = round(zi.file_size / 1e6, 2)
            fd, tmp = tempfile.mkstemp(suffix=".mp4")
            with os.fdopen(fd, "wb") as f, z.open(member) as src:
                while True:
                    buf = src.read(1 << 20)
                    if not buf:
                        break
                    f.write(buf)

        cap = cv2.VideoCapture(tmp)
        if not cap.isOpened():
            info["status"] = "cannot_open"
            return info, index_rows
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        info.update(fps=round(fps, 3), n_frames=n, width=w, height=h,
                    duration_sec=round(n / fps, 3) if fps > 0 else "")

        # 1차: 실제 프레임 수 세기 (영상 정보의 프레임 수가 틀린 경우 대비, 메모리에 쌓지 않음)
        n_real = 0
        while cap.grab():
            n_real += 1
        cap.release()
        if n_real == 0:
            info["status"] = "no_frames"
            return info, index_rows
        if n_real != n:
            info["n_frames"] = n_real
            if fps > 0:
                info["duration_sec"] = round(n_real / fps, 3)

        # 16개 구간의 가운데 프레임 번호
        idx = [min(n_real - 1, int((k + 0.5) * n_real / N_FRAMES)) for k in range(N_FRAMES)]
        want = set(idx)

        # 2차: 필요한 프레임만 꺼내기
        frames = {}
        cap = cv2.VideoCapture(tmp)
        i = 0
        while cap.grab():
            if i in want:
                ok, fr = cap.retrieve()
                if ok:
                    frames[i] = fr
            i += 1
            if i > max(idx):
                break
        cap.release()
        if len(frames) != len(want):
            info["status"] = "frame_read_error"
            return info, index_rows

        os.makedirs(vdir, exist_ok=True)
        for k, i in enumerate(idx):
            fr = frames[i]
            hh, ww = fr.shape[:2]
            new_w = int(round(ww * HEIGHT / hh))
            fr = cv2.resize(fr, (new_w, HEIGHT), interpolation=cv2.INTER_AREA)
            # 한글 경로에도 저장되게 imencode + tofile 사용 (윈도우 cv2.imwrite는 한글 경로 실패)
            ok_enc, buf = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok_enc:
                info["status"] = "jpg_write_error"
                return info, index_rows
            buf.tofile(os.path.join(vdir, f"{k:02d}.jpg"))
            t = i / fps if fps > 0 else ""
            index_rows.append({"video_name": name, "k": k, "src_frame": i,
                               "time_sec": round(t, 3) if t != "" else "",
                               "aihub_image_idx": int(round(t * AIHUB_IMAGE_FPS)) if t != "" else ""})
        dur = info["duration_sec"]
        info["status"] = "ok" if dur == "" or 8 <= dur <= 12 else "ok_unusual_length"
        return info, index_rows
    except Exception as e:  # 깨진 zip 항목 등
        info["status"] = f"error:{type(e).__name__}"
        return info, index_rows
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="원천데이터 zip이 들어 있는 '01.데이터' 폴더")
    ap.add_argument("--labels", default="labels.csv")
    ap.add_argument("--out", default="frames")
    ap.add_argument("--limit", type=int, default=0, help="zip마다 처음 N개만 (시험용)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = ap.parse_args()

    with open(args.labels, encoding="utf-8-sig") as f:
        label_names = {r["video_name"] for r in csv.DictReader(f)}

    zips = find_zips(args.data)
    if not zips:
        sys.exit("TS_/VS_ 영상 zip을 찾지 못했습니다. --data 경로를 확인하세요.")
    os.makedirs(args.out, exist_ok=True)

    jobs, video_names = [], set()
    for zp in zips:
        with zipfile.ZipFile(zp) as z:
            members = [m for m in z.namelist() if m.lower().endswith(".mp4")]
        print(f"{os.path.basename(zp)}: 영상 {len(members)}개")
        video_names |= {os.path.splitext(os.path.basename(m))[0] for m in members}
        if args.limit:
            members = members[:args.limit]
        for m in members:
            name = os.path.splitext(os.path.basename(m))[0]
            done = os.path.exists(os.path.join(args.out, name, f"{N_FRAMES - 1:02d}.jpg"))
            jobs.append((zp, m, done))

    # 라벨-영상 짝 맞추기
    # 엑셀에서 한글이 깨지지 않도록 새 파일은 utf-8-sig(BOM 포함)로 만든다
    with open(os.path.join(args.out, "missing.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["video_name", "problem"])
        for n in sorted(label_names - video_names):
            w.writerow([n, "label_without_video"])
        for n in sorted(video_names - label_names):
            w.writerow([n, "video_without_label"])
    print(f"\n라벨 {len(label_names)}개 / 영상 {len(video_names)}개 / "
          f"라벨만 있음 {len(label_names - video_names)} / 영상만 있음 {len(video_names - label_names)}")

    todo = [(zp, m) for zp, m, done in jobs if not done]
    print(f"처리할 영상 {len(todo)}개 (이미 끝난 {len(jobs) - len(todo)}개 건너뜀), 작업 {args.workers}개\n")

    info_path = os.path.join(args.out, "video_info.csv")
    idx_path = os.path.join(args.out, "frame_index.csv")
    info_cols = ["video_name", "zip", "status", "fps", "n_frames", "duration_sec", "width", "height", "size_mb"]
    idx_cols = ["video_name", "k", "src_frame", "time_sec", "aihub_image_idx"]
    new_info = not os.path.exists(info_path)
    new_idx = not os.path.exists(idx_path)
    enc_i = "utf-8-sig" if new_info else "utf-8"
    enc_x = "utf-8-sig" if new_idx else "utf-8"
    with open(info_path, "a", newline="", encoding=enc_i) as fi, open(idx_path, "a", newline="", encoding=enc_x) as fx:
        wi, wx = csv.DictWriter(fi, info_cols), csv.DictWriter(fx, idx_cols)
        if new_info:
            wi.writeheader()
        if new_idx:
            wx.writeheader()
        done = 0
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(process_one, zp, m, args.out) for zp, m in todo]
            for fut in as_completed(futs):
                info, rows = fut.result()
                wi.writerow(info)
                wx.writerows(rows)
                done += 1
                if done % 100 == 0 or done == len(todo):
                    fi.flush(); fx.flush()
                    print(f"  {done}/{len(todo)}")

    # 요약
    with open(info_path, encoding="utf-8-sig") as f:
        infos = list(csv.DictReader(f))
    from collections import Counter
    print("\n=== 점검 요약 ===")
    print("상태:", dict(Counter(r["status"] for r in infos)))
    print("해상도:", dict(Counter(f"{r['width']}x{r['height']}" for r in infos).most_common(5)))
    print("fps:", dict(Counter(r["fps"] for r in infos).most_common(5)))
    durs = [float(r["duration_sec"]) for r in infos if r["duration_sec"]]
    if durs:
        print(f"길이: 최소 {min(durs):.1f}초 / 평균 {sum(durs)/len(durs):.1f}초 / 최대 {max(durs):.1f}초")
    print(f"\n결과: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
