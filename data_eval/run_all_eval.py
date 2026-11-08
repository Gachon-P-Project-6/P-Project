"""
M1 데이터·평가 - 한 번에 채점 (run_all_eval.py)

predictions 폴더에 예측 파일을 넣고 이것 하나만 실행하면
  1) 형식 검사   : 파일마다 열·영상 수·유형 번호가 맞는지 (틀리면 무엇이 틀렸는지 알려 줌)
  2) 파일별 채점 : evaluate.py와 같은 기준 → results/<파일이름>_metrics.json 등
  3) 종합표      : summarize.py → results/summary_<split>.md (보고서용 표 4개)
  4) 통계 검정   : stats.py → results/stats_<split>_report.md (신뢰구간, 유의성)
                  test는 라벨 불일치 영상을 뺀 clean 기준도 같이 계산
까지 차례로 한다.

사용법 (data_eval 폴더에서):
    python run_all_eval.py --split dev                       # 기준 방법: proposed (없으면 자동 선택)
    python run_all_eval.py --split dev --reference b3        # 기준 방법을 직접 지정
    python run_all_eval.py --split test                      # 모델 확정 후 최종 평가
    python run_all_eval.py --split dev --check-only          # 형식 검사만 (팀원이 올리기 전에 확인용)

예측 파일 이름: predictions/<방법이름>_<split>_seed<번호>.csv  (형식은 PREDICTION_FORMAT.md)
"""
import argparse, csv, glob, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
FNAME = re.compile(r"^(?P<method>.+?)_(?P<split>dev|test)(?:_seed(?P<seed>\d+))?\.csv$")


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_file(path, names, valid_types):
    """형식 문제 목록을 돌려준다. 빈 목록이면 통과."""
    problems = []
    try:
        rows = read_csv(path)
    except Exception as e:
        return [f"파일을 읽을 수 없음 ({type(e).__name__}: {e}). UTF-8 CSV인지 확인"]
    if not rows:
        return ["내용이 비어 있음"]
    cols = set(rows[0].keys())
    if "video_name" not in cols:
        return [f"video_name 열이 없음 (있는 열: {sorted(cols)})"]
    has_type = "top1_type" in cols
    if not has_type and "pred_rate_A" not in cols:
        problems.append("top1_type 또는 pred_rate_A 열 중 하나는 있어야 함")
    if has_type and "top1_prob" not in cols:
        problems.append("top1_prob 열이 없음 (1위 유형의 확률)")

    seen = [r["video_name"] for r in rows]
    dup = len(seen) - len(set(seen))
    if dup:
        problems.append(f"같은 영상이 두 번 이상 나옴: {dup}건")
    missing = names - set(seen)
    extra = set(seen) - names
    if missing:
        problems.append(f"이 세트 영상 중 빠진 것 {len(missing)}건 (예: {sorted(missing)[:3]})")
    if extra:
        problems.append(f"이 세트에 없는 영상 {len(extra)}건 (다른 세트 파일이 섞였는지 확인, 예: {sorted(extra)[:3]})")

    bad_type, bad_prob = 0, 0
    top1 = []
    for r in rows:
        v = (r.get("top1_type") or "").strip()
        if v.lstrip("-").isdigit():
            top1.append(int(v))
        for k in ("top1_type", "top2_type", "top3_type"):
            v = (r.get(k) or "").strip()
            if v and v != "-1":
                try:
                    if int(float(v)) not in valid_types:
                        bad_type += 1
                except ValueError:
                    bad_type += 1
        for k in ("top1_prob", "top2_prob", "top3_prob"):
            v = (r.get(k) or "").strip()
            if v:
                try:
                    if not 0 <= float(v) <= 1:
                        bad_prob += 1
                except ValueError:
                    bad_prob += 1
    if bad_type:
        hint = " 값이 모두 0~96 사이라서, 모델의 칸 번호를 그대로 쓴 것 같아요." if top1 and max(top1) <= 96 else ""
        problems.append(f"모델이 낼 수 없는 유형 번호(label_space.json에 없음) {bad_type}개.{hint} "
                        "모델의 칸 번호(0~96)를 그대로 쓰지 말고 AI Hub 유형 번호로 바꿔야 함 "
                        "(dataset.write_predictions()를 쓰면 자동으로 바뀜)")
    if bad_prob:
        problems.append(f"확률이 0~1 밖이거나 숫자가 아닌 값 {bad_prob}개 (softmax 전 값을 넣었는지 확인)")
    return problems


def run(cmd):
    print("\n$ " + " ".join(os.path.basename(c) if c.endswith(".py") else c for c in cmd[1:]))
    r = subprocess.run(cmd, cwd=HERE)
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--reference", default="proposed", help="통계 검정의 기준 방법 (없으면 자동 선택)")
    ap.add_argument("--pred-dir", default=os.path.join(HERE, "predictions"))
    ap.add_argument("--outdir", default=os.path.join(HERE, "results"))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    names = {r["video_name"] for r in read_csv(os.path.join(HERE, "splits", "v2", f"{args.split}.csv"))}
    # 모델이 낼 수 있는 유형 = label_space.json의 학습 유형 (97개)
    import json
    with open(os.path.join(HERE, "label_space.json"), encoding="utf-8") as f:
        valid_types = set(json.load(f)["types"])

    files = {}
    for path in sorted(glob.glob(os.path.join(args.pred_dir, "*.csv"))):
        m = FNAME.match(os.path.basename(path))
        if not m:
            print(f"[건너뜀] {os.path.basename(path)}: 이름 규칙(<방법>_<dev|test>_seed<번호>.csv)과 다름")
        elif m["split"] == args.split:
            files[path] = m["method"]
    if not files:
        sys.exit(f"{args.pred_dir}에 {args.split} 예측 파일이 없습니다.")

    # 1) 형식 검사
    print(f"=== 1. 형식 검사 ({args.split} {len(names)}건 기준) ===")
    ok_files, bad = [], 0
    for path, method in files.items():
        probs = check_file(path, names, valid_types)
        if probs:
            bad += 1
            print(f"[문제] {os.path.basename(path)}")
            for p in probs:
                print(f"       - {p}")
        else:
            ok_files.append(path)
            print(f"[통과] {os.path.basename(path)}")
    if bad:
        print(f"\n{bad}개 파일에 문제가 있어 채점에서 뺍니다. 고친 뒤 다시 실행하세요.")
    if args.check_only or not ok_files:
        return
    if bad:
        # 문제 있는 파일은 summarize/stats가 읽지 않도록 임시 폴더에 통과한 파일만 모아서 쓴다
        import shutil, tempfile
        tmp = tempfile.mkdtemp(prefix="pred_ok_")
        for p in ok_files:
            shutil.copy2(p, tmp)
        pred_dir = tmp
        import atexit
        atexit.register(shutil.rmtree, tmp, True)
    else:
        pred_dir = args.pred_dir
    methods = sorted({files[p] for p in ok_files})

    py = sys.executable
    os.makedirs(args.outdir, exist_ok=True)

    # 2) 파일별 채점
    print("\n=== 2. 파일별 채점 ===")
    for p in ok_files:
        out = os.path.join(args.outdir, os.path.splitext(os.path.basename(p))[0])
        subprocess.run([py, os.path.join(HERE, "evaluate.py"), "--pred", p, "--split", args.split, "--out", out],
                       cwd=HERE, stdout=subprocess.DEVNULL)
        print(f"  {os.path.basename(p)} → results/{os.path.basename(out)}_metrics.json")

    # 3) 종합표
    ref = args.reference if args.reference in methods else None
    if ref is None:
        typed = [m for m in methods if not m.startswith("b0")]
        ref = (typed or methods)[0]
        print(f"\n기준 방법 '{args.reference}' 파일이 없어 '{ref}'를 기준으로 합니다.")
    print("\n=== 3. 종합표 ===")
    run([py, os.path.join(HERE, "summarize.py"), "--split", args.split, "--reference", ref,
         "--pred-dir", pred_dir, "--outdir", args.outdir])

    # 4) 통계 검정
    print("\n=== 4. 통계 검정 ===")
    if len(methods) < 2:
        print("방법이 1개뿐이라 비교 검정은 건너뜁니다 (신뢰구간은 종합표 대신 stats 결과에서 확인).")
    base = [py, os.path.join(HERE, "stats.py"), "--split", args.split, "--reference", ref,
            "--pred-dir", pred_dir, "--outdir", args.outdir, "--boot", str(args.boot)]
    run(base)
    if args.split == "test":
        run(base + ["--clean"])

    print("\n=== 끝 ===")
    print(f"보고서용 표: results/summary_{args.split}.md, results/stats_{args.split}_report.md"
          + (f", results/stats_{args.split}_clean_report.md" if args.split == "test" else ""))


if __name__ == "__main__":
    main()
