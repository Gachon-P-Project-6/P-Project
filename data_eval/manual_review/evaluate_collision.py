"""
M1 데이터·평가 - 충돌 시점 채점 (evaluate_collision.py)

사람이 표시한 충돌 시각(collision_labels.csv, collision_tool.html로 만든 파일)과
M3 추정 충돌 시각을 비교한다. 설계 지표: 정답 ±0.5초 안에 든 비율, 기준선은 클립 중앙.

예측 입력은 둘 중 하나:
    M3 상세 출력  situation_dev.jsonl   (각 줄의 collision.time_s 사용)
    CSV           video_name, collision_s

사용법 (data_eval 폴더에서):
    python manual_review/evaluate_collision.py --pred <situation_dev.jsonl 또는 csv>
결과: 화면 출력 + manual_review/collision_report.md
"""
import argparse, csv, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def read_csv(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_pred(path):
    out = {}
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                c = r.get("collision") or {}
                if c.get("time_s") is not None:
                    out[r["video_name"]] = float(c["time_s"])
    else:
        for r in read_csv(path):
            if r.get("collision_s") not in ("", None):
                out[r["video_name"]] = float(r["collision_s"])
    return out


def summarize(err, rng, boot):
    err = np.asarray(err, dtype=float)
    hit5, hit10 = (err <= 0.5), (err <= 1.0)
    idx = rng.integers(0, len(err), (boot, len(err)))
    ci = lambda x: tuple(np.percentile(x[idx].mean(1), [2.5, 97.5]))
    return {"n": len(err), "hit05": hit5.mean(), "hit05_ci": ci(hit5.astype(float)),
            "hit10": hit10.mean(), "mae": err.mean(), "median": float(np.median(err))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--labels", default=os.path.join(HERE, "collision_labels.csv"))
    ap.add_argument("--name", default="M3")
    ap.add_argument("--report", default="", help="결과 파일 (기본: 정답 파일 이름에 맞춰 collision_report[_test].md)")
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()

    gold = [r for r in read_csv(args.labels) if r["certainty"] != "충돌 안 보임" and r["collision_s"] != ""]
    n_all = len(read_csv(args.labels))
    pred = load_pred(args.pred)
    dur = {}
    vi = os.path.join(ROOT, "frames", "video_info.csv")
    if os.path.exists(vi):
        dur = {r["video_name"]: float(r["duration_sec"] or 10) for r in read_csv(vi)}

    rows, missing = [], []
    for r in gold:
        v, g = r["video_name"], float(r["collision_s"])
        center = dur.get(v, 10.0) / 2
        if v not in pred:
            missing.append(v)
            continue
        rows.append((v, g, pred[v], center, r["certainty"]))
    if not rows:
        sys.exit("비교할 영상이 없습니다. 예측 파일이 개발 세트 결과인지 확인하세요.")

    rng = np.random.default_rng(0)
    lines = [f"# 충돌 시점 평가 (사람 표시 {n_all}건 중 충돌이 보인 {len(gold)}건, 예측 있음 {len(rows)}건)", ""]
    lines += ["| 방법 | 영상 수 | ±0.5초 안 | 95% 신뢰구간 | ±1초 안 | 평균 오차(초) | 중앙값 오차(초) |", "|---|---|---|---|---|---|---|"]
    for subset, cond in (("전체", lambda c: True), ("'확실'만", lambda c: c == "확실")):
        sel = [x for x in rows if cond(x[4])]
        if not sel:
            continue
        for name, k in ((args.name, 2), ("기준선: 클립 중앙", 3)):
            s = summarize([abs(x[k] - x[1]) for x in sel], rng, args.boot)
            lines.append(f"| {name} ({subset}) | {s['n']} | {100 * s['hit05']:.1f}% | "
                         f"{100 * s['hit05_ci'][0]:.1f}~{100 * s['hit05_ci'][1]:.1f}% | {100 * s['hit10']:.1f}% | "
                         f"{s['mae']:.2f} | {s['median']:.2f} |")
    # 짝비교: ±0.5초 적중 차이
    a = np.array([abs(x[2] - x[1]) <= 0.5 for x in rows], dtype=float)
    b = np.array([abs(x[3] - x[1]) <= 0.5 for x in rows], dtype=float)
    idx = rng.integers(0, len(rows), (args.boot, len(rows)))
    d = (a[idx] - b[idx]).mean(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    verdict = f"{args.name}가 유의하게 우수" if lo > 0 else f"{args.name}가 유의하게 열등" if hi < 0 else "판단 불가"
    lines += ["", f"±0.5초 적중 차이 ({args.name} − 클립 중앙): {100 * (a.mean() - b.mean()):+.1f}%p "
              f"(95% 신뢰구간 {100 * lo:+.1f}~{100 * hi:+.1f}%p, p={max(p, 1 / args.boot):.4f}) → {verdict}"]
    if missing:
        lines.append(f"\n예측이 없는 영상 {len(missing)}건 (예: {missing[:3]}) — 3인칭으로 판정됐거나 충돌을 못 찾은 영상")
    text = "\n".join(lines)
    print(text)
    rep = args.report or os.path.join(HERE, "collision_report_test.md" if "test" in os.path.basename(args.labels) else "collision_report.md")
    with open(rep, "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
