"""
M1 데이터·평가 - 통계 검정과 시드 종합 (stats.py)

계획서 6.1 '성능 검증 방법'의 다음 항목을 계산한다.
  - 반복 실험: 방법마다 시드 3개 결과의 평균과 최소~최대
  - 95% 신뢰구간: 영상을 다시 뽑는 부트스트랩(기본 10,000번)
  - 짝비교 검정: 같은 영상에서 두 방법의 점수 차이를 비교 (부트스트랩 + McNemar 정확 검정)
  - 여러 방법 동시 비교 보정: Holm 방법
  - 판정: 보정 후 p < 0.05이고 신뢰구간이 0을 포함하지 않으면 '유의하게 우수/열등',
          아니면 '판단 불가'(차이가 너무 작거나 표본이 부족함)

예측 파일 이름 규칙 (predictions 폴더):
    <방법이름>_<split>_seed<번호>.csv   예: proposed_dev_seed1.csv, b3_dev_seed2.csv
    <방법이름>_<split>.csv              시드가 없는 방법 (예: b0_type_dev.csv)

사용법:
    python stats.py --split dev --reference proposed
    python stats.py --split dev --reference proposed --methods proposed b3 b4 b1 b0_type
    python stats.py --split test --reference proposed --clean     # 라벨 불일치 5건 뺀 640건 기준

결과:
    results/stats_<split>[_clean]_methods.csv       방법별 지표 (시드 평균, 최소~최대, 95% 신뢰구간)
    results/stats_<split>[_clean]_comparisons.csv   기준 방법 vs 다른 방법 짝비교
    results/stats_<split>[_clean]_report.md         보고서에 붙여 넣을 표
"""
import argparse, collections, csv, glob, math, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FNAME = re.compile(r"^(?P<method>.+?)_(?P<split>dev|test)(?:_seed(?P<seed>\d+))?\.csv$")

# 지표: (이름, 높을수록 좋은가)
METRICS = {"top1": ("유형 Top-1", True), "top3": ("유형 Top-3", True), "mae": ("과실 MAE(%p)", False)}


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def to_int(x):
    return None if x is None or str(x).strip() == "" else int(float(x))


def to_float(x):
    return None if x is None or str(x).strip() == "" else float(x)


def per_video(pred_path, names, labels, table):
    """영상별 점수 벡터: top1 정답(0/1), top3 정답(0/1), 과실 절대오차. 없는 지표는 None"""
    preds = {r["video_name"]: r for r in read_csv(pred_path)}
    miss = [n for n in names if n not in preds]
    if miss:
        sys.exit(f"{os.path.basename(pred_path)}: 영상 {len(miss)}개 누락 (예: {miss[:2]})")
    top1, top3, mae = [], [], []
    for n in names:
        p, t = preds[n], int(labels[n]["type"])
        tops = [to_int(p.get(k)) for k in ("top1_type", "top2_type", "top3_type")]
        top1.append(None if tops[0] is None else float(tops[0] == t))
        top3.append(None if None in tops else float(t in tops))
        r = to_float(p.get("pred_rate_A"))
        if r is None and tops[0] is not None:
            r = table.get(tops[0])
        mae.append(None if r is None else abs(r - int(labels[n]["rate_A"])))
    vec = lambda v: None if any(x is None for x in v) else np.array(v, dtype=float)
    return {"top1": vec(top1), "top3": vec(top3), "mae": vec(mae)}


def bootstrap_idx(n, b, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(b, n))


def ci(values, idx):
    boots = values[idx].mean(axis=1)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def mcnemar_exact(a, b):
    """a, b: 0/1 정답 벡터. 한쪽만 맞힌 영상 수로 이항 정확 검정 (양측)"""
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    n = n10 + n01
    if n == 0:
        return 1.0, n10, n01
    k = min(n10, n01)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return min(1.0, p), n10, n01


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    m = len(pvals)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--reference", required=True, help="기준 방법 이름 (보통 제안 방법)")
    ap.add_argument("--methods", nargs="*", default=None, help="비교할 방법 이름들 (기본: 폴더의 전부)")
    ap.add_argument("--pred-dir", default=os.path.join(HERE, "predictions"))
    ap.add_argument("--labels", default=os.path.join(HERE, "labels.csv"))
    ap.add_argument("--splits", default=os.path.join(HERE, "splits", "v2"))
    ap.add_argument("--type-table", default=os.path.join(HERE, "type_table.csv"))
    ap.add_argument("--clean", action="store_true", help="라벨 불일치(rate_mismatch) 영상 제외")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0, help="부트스트랩 난수 시드")
    ap.add_argument("--outdir", default=os.path.join(HERE, "results"))
    args = ap.parse_args()

    labels = {r["video_name"]: r for r in read_csv(args.labels)}
    table = {int(r["type"]): int(r["rate_A"]) for r in read_csv(args.type_table)}
    names = [r["video_name"] for r in read_csv(os.path.join(args.splits, f"{args.split}.csv"))]
    if args.clean:
        names = [n for n in names if "rate_mismatch" not in labels[n]["flags"]]
    n = len(names)

    # 예측 파일 모으기: method -> {seed: path}
    files = collections.defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(args.pred_dir, f"*_{args.split}*.csv"))):
        m = FNAME.match(os.path.basename(path))
        if m and m["split"] == args.split:
            files[m["method"]][int(m["seed"]) if m["seed"] else 0] = path
    if args.methods:
        files = {k: v for k, v in files.items() if k in args.methods}
    if args.reference not in files:
        sys.exit(f"기준 방법 '{args.reference}'의 예측 파일이 없습니다. 있는 방법: {sorted(files)}")

    # 방법별 · 시드별 영상 점수
    scores = {m: {s: per_video(p, names, labels, table) for s, p in sd.items()} for m, sd in files.items()}
    idx = bootstrap_idx(n, args.boot, args.seed)
    tag = f"{args.split}{'_clean' if args.clean else ''}"
    os.makedirs(args.outdir, exist_ok=True)

    # 1) 방법별 요약
    method_rows = []
    seed_avg = {}  # method -> metric -> 시드 평균 영상 점수 벡터 (짝비교에 사용)
    for m, sd in scores.items():
        row = {"method": m, "n_seeds": len(sd), "seeds": ",".join(str(s) for s in sorted(sd))}
        seed_avg[m] = {}
        for k in METRICS:
            vecs = [v[k] for v in sd.values()]
            if any(v is None for v in vecs):
                continue
            per_seed = [float(v.mean()) for v in vecs]
            avg_vec = np.mean(vecs, axis=0)
            seed_avg[m][k] = avg_vec
            lo, hi = ci(avg_vec, idx)
            row.update({f"{k}_mean": np.mean(per_seed), f"{k}_min": min(per_seed), f"{k}_max": max(per_seed),
                        f"{k}_ci_low": lo, f"{k}_ci_high": hi})
        method_rows.append(row)

    # 2) 기준 방법 vs 다른 방법 짝비교
    comps = []
    ref = args.reference
    for m in scores:
        if m == ref:
            continue
        for k, (label, higher) in METRICS.items():
            if k not in seed_avg[ref] or k not in seed_avg[m]:
                continue
            d = seed_avg[ref][k] - seed_avg[m][k]          # 영상별 차이 (기준 - 비교)
            boots = d[idx].mean(axis=1)
            obs = float(d.mean())
            lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
            # 부트스트랩 양측 p값: 차이가 0 반대쪽으로 넘어간 비율
            p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
            p = max(p, 1 / args.boot)
            row = {"metric": label, "reference": ref, "other": m, "diff": obs, "ci_low": lo, "ci_high": hi,
                   "p_boot": p, "higher_is_better": higher}
            if k in ("top1", "top3"):
                # 시드끼리 짝지어 McNemar (같은 시드가 없으면 첫 시드끼리)
                common = sorted(set(scores[ref]) & set(scores[m])) or [sorted(scores[ref])[0]]
                ps = []
                for s in common:
                    a = scores[ref][s if s in scores[ref] else sorted(scores[ref])[0]][k]
                    b = scores[m][s if s in scores[m] else sorted(scores[m])[0]][k]
                    ps.append(mcnemar_exact(a, b)[0])
                row["p_mcnemar_per_seed"] = ";".join(f"{x:.4g}" for x in ps)
            comps.append(row)

    # Holm 보정: 지표별로 (같은 지표에서 여러 방법을 동시에 비교하므로)
    for label in {c["metric"] for c in comps}:
        group = [c for c in comps if c["metric"] == label]
        for c, adj in zip(group, holm([c["p_boot"] for c in group])):
            c["p_holm"] = adj
            better = c["diff"] > 0 if c["higher_is_better"] else c["diff"] < 0
            sig = adj < args.alpha and not (c["ci_low"] <= 0 <= c["ci_high"])
            c["verdict"] = (f"{args.reference}가 유의하게 우수" if better else f"{args.reference}가 유의하게 열등") if sig else "판단 불가"

    # 저장
    mcols = ["method", "n_seeds", "seeds"] + [f"{k}_{s}" for k in METRICS for s in ("mean", "min", "max", "ci_low", "ci_high")]
    with open(os.path.join(args.outdir, f"stats_{tag}_methods.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=mcols)
        w.writeheader()
        for r in method_rows:
            w.writerow({c: r.get(c, "") for c in mcols})
    ccols = ["metric", "reference", "other", "diff", "ci_low", "ci_high", "p_boot", "p_holm", "p_mcnemar_per_seed", "verdict"]
    with open(os.path.join(args.outdir, f"stats_{tag}_comparisons.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=ccols)
        w.writeheader()
        for r in comps:
            w.writerow({c: r.get(c, "") for c in ccols})

    # 화면 출력 + 보고서용 마크다운
    def pct(x):
        return f"{100 * x:.1f}%"

    def fmt(k, x):
        return pct(x) if k in ("top1", "top3") else f"{x:.2f}"

    lines = [f"## {args.split} {n}건{' (라벨 불일치 제외)' if args.clean else ''} / 부트스트랩 {args.boot}회", "",
             "### 방법별 결과 (시드 평균, [최소~최대], 95% 신뢰구간)", "",
             "| 방법 | 시드 | " + " | ".join(METRICS[k][0] for k in METRICS) + " |",
             "|---|---|" + "---|" * len(METRICS)]
    for r in sorted(method_rows, key=lambda r: -r.get("top1_mean", -1)):
        cells = []
        for k in METRICS:
            if f"{k}_mean" not in r:
                cells.append("-")
                continue
            rng = "" if r["n_seeds"] == 1 else f" [{fmt(k, r[f'{k}_min'])}~{fmt(k, r[f'{k}_max'])}]"
            cells.append(f"{fmt(k, r[f'{k}_mean'])}{rng} ({fmt(k, r[f'{k}_ci_low'])}~{fmt(k, r[f'{k}_ci_high'])})")
        lines.append(f"| {r['method']} | {r['n_seeds']} | " + " | ".join(cells) + " |")
    lines += ["", f"### 짝비교: {ref} vs 다른 방법 (차이 = {ref} - 다른 방법, Holm 보정)", "",
              "| 지표 | 비교 대상 | 차이 | 95% 신뢰구간 | 보정 p | 판정 |", "|---|---|---|---|---|---|"]
    for c in sorted(comps, key=lambda c: (c["metric"], c["other"])):
        k = next(k for k, v in METRICS.items() if v[0] == c["metric"])
        s = (lambda x: f"{100 * x:+.1f}%p") if k in ("top1", "top3") else (lambda x: f"{x:+.2f}%p")
        lines.append(f"| {c['metric']} | {c['other']} | {s(c['diff'])} | {s(c['ci_low'])} ~ {s(c['ci_high'])} | "
                     f"{c['p_holm']:.4f} | {c['verdict']} |")
    text = "\n".join(lines)
    with open(os.path.join(args.outdir, f"stats_{tag}_report.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    print(f"\n저장: {os.path.join(args.outdir, f'stats_{tag}_*.csv / _report.md')}")


if __name__ == "__main__":
    main()
