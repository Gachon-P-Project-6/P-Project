"""
M1 데이터·평가 - 결과 종합표 (summarize.py)

predictions 폴더의 모든 예측 파일을 evaluate.py와 같은 기준으로 채점해 표 하나로 모은다.
최종보고서 6장과 노션 결과표에 그대로 쓴다.

만드는 표:
  1. 주요 지표표: 방법별 Top-1, Top-3, Macro-F1, 과실 정확 일치, 과실 MAE, 존재하지 않는 출력, ECE,
                 신뢰도 상위 50% Top-1  (시드 평균, 시드가 여러 개면 [최소~최대])
  2. 부분집합표: 방법별 헷갈리는 유형 / 희소 유형 / 1·3인칭 / 교차로 종류별 Top-1
  3. 구성요소 제거 실험(ablation)표: 제안 방법 대비 각 구성요소를 뺀 결과의 차이
  4. 목표 달성표: 제안 방법이 계획서 6.1 목표치를 넘었는지

예측 파일 이름 규칙 (stats.py와 같음):
    <방법>_<split>_seed<번호>.csv  또는  <방법>_<split>.csv
    구성요소 제거 실험은 'proposed_no_<구성요소>' 로 이름을 붙인다.
      예: proposed_no_combo (조합 제한 제거), proposed_no_typehead (유형 헤드 제거),
          proposed_no_cue (신호·진입 순서 보정 제거), proposed_no_calib (신뢰도 보정 제거)

사용법:
    python summarize.py --split dev
    python summarize.py --split test --reference proposed

결과:
    results/summary_<split>.md        보고서용 표 4개
    results/summary_<split>_long.csv  방법 x 시드 x 부분집합 x 지표 전체 (엑셀 피벗용)
"""
import argparse, collections, csv, glob, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import HERE, evaluate_predictions  # noqa: E402

FNAME = re.compile(r"^(?P<method>.+?)_(?P<split>dev|test)(?:_seed(?P<seed>\d+))?\.csv$")

# 표에 보일 이름과 순서 (계획서 6.1)
METHOD_INFO = collections.OrderedDict([
    ("b0_type", "B0 최빈 유형"),
    ("b0_const30", "B0 과실 30% 고정"),
    ("b1", "B1 과실 직접 회귀"),
    ("b2", "B2 ResNet-18+TSN"),
    ("b3", "B3 공식 방식 재현"),
    ("b4", "B4 유형 직접 분류"),
    ("b5", "B5 범용 VLM"),
    ("proposed", "제안 방법"),
])
ABLATION_INFO = {
    "combo": "조합 제한", "typehead": "유형 헤드", "cue": "신호·진입 순서 보정",
    "calib": "신뢰도 보정", "rag": "RAG",
}
# (키, 표 이름, 퍼센트 표시, 높을수록 좋은가)
MAIN_METRICS = [
    ("top1_acc", "Top-1", True, True), ("top3_acc", "Top-3", True, True), ("macro_f1", "Macro-F1", True, True),
    ("rate_exact", "과실 정확 일치", True, True), ("rate_mae", "과실 MAE(%p)", False, False),
    ("invalid_output_rate", "없는 출력", True, False), ("ece", "ECE", True, False),
    ("top1_acc_at_50pct_coverage", "상위50% Top-1", True, True),
]
SUBSETS = ["헷갈리는 유형", "헷갈리지 않는 유형", "희소 유형(학습<30)", "1인칭", "3인칭",
           "장소:사거리교차로(신호등있음)", "장소:사거리교차로(신호등없음)", "장소:T자형교차로", "장소:회전교차로",
           "야간", "주간", "저해상도(세로<720)", "clean(라벨 불일치 제외)"]
# 계획서 6.1 목표치: (키, 설명, 비교, 기준값)
TARGETS = [
    ("top1_acc", "유형 Top-1 50% 이상", ">=", 0.50), ("top3_acc", "유형 Top-3 60% 이상", ">=", 0.60),
    ("rate_exact", "과실 정확 일치 55% 이상", ">=", 0.55), ("rate_mae", "과실 MAE 15%p 이하", "<=", 15.0),
    ("invalid_output_rate", "존재하지 않는 조합 0%", "<=", 0.0), ("ece", "ECE 10%p 이하", "<=", 0.10),
]


def display_name(m):
    if m in METHOD_INFO:
        return METHOD_INFO[m]
    if m.startswith("proposed_no_"):
        part = m[len("proposed_no_"):]
        return f"제안 − {ABLATION_INFO.get(part, part)}"
    return m


def sort_key(m):
    keys = list(METHOD_INFO)
    if m in keys:
        return (0, keys.index(m), m)
    if m.startswith("proposed_no_"):
        return (1, 0, m)
    return (2, 0, m)


def agg(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return {"mean": sum(vals) / len(vals), "min": min(vals), "max": max(vals), "n": len(vals)}


def fmt(a, pct, show_range=True):
    if a is None:
        return "-"
    f = (lambda x: f"{100 * x:.1f}%") if pct else (lambda x: f"{x:.2f}")
    s = f(a["mean"])
    if show_range and a["n"] > 1:
        s += f" [{f(a['min'])}~{f(a['max'])}]"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--reference", default="proposed")
    ap.add_argument("--pred-dir", default=os.path.join(HERE, "predictions"))
    ap.add_argument("--outdir", default=os.path.join(HERE, "results"))
    ap.add_argument("--labels", default=None)
    ap.add_argument("--splits", default=None)
    args = ap.parse_args()

    files = collections.defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(args.pred_dir, f"*_{args.split}*.csv"))):
        m = FNAME.match(os.path.basename(path))
        if m and m["split"] == args.split:
            files[m["method"]][int(m["seed"]) if m["seed"] else 0] = path
    if not files:
        sys.exit(f"{args.pred_dir}에 {args.split} 예측 파일이 없습니다.")

    # 채점
    results = {}  # method -> seed -> {"overall":..., "subsets":...}
    for m in sorted(files, key=sort_key):
        results[m] = {}
        for s, path in sorted(files[m].items()):
            r = evaluate_predictions(path, args.split, args.labels, args.splits, quiet=True)
            results[m][s] = {"overall": r["overall"], "subsets": r["subsets"]}
        print(f"채점: {display_name(m)} (시드 {len(files[m])}개)")
    n_eval = next(iter(next(iter(results.values())).values()))["overall"]["n"]

    # 긴 형식 CSV
    os.makedirs(args.outdir, exist_ok=True)
    long_path = os.path.join(args.outdir, f"summary_{args.split}_long.csv")
    with open(long_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["method", "method_name", "seed", "subset", "metric", "value"])
        for m, sd in results.items():
            for s, r in sd.items():
                for sub, vals in r["subsets"].items():
                    for k, v in vals.items():
                        if isinstance(v, (int, float)):
                            w.writerow([m, display_name(m), s, sub, k, v])

    overall = {m: {k: agg([r["overall"].get(k) for r in sd.values()]) for k, *_ in MAIN_METRICS}
               for m, sd in results.items()}
    lines = [f"# 결과 종합 ({args.split} {n_eval}건)", "",
             "시드가 여러 개인 방법은 '평균 [최소~최대]'. 지표 정의는 README의 평가 절 참고.", ""]

    # 1. 주요 지표표
    main_methods = [m for m in results if not m.startswith("proposed_no_")]
    lines += ["## 1. 주요 지표", "", "| 방법 | 시드 | " + " | ".join(x[1] for x in MAIN_METRICS) + " |",
              "|---|---|" + "---|" * len(MAIN_METRICS)]
    for m in main_methods:
        cells = [fmt(overall[m][k], pct) for k, _, pct, _ in MAIN_METRICS]
        name = f"**{display_name(m)}**" if m == args.reference else display_name(m)
        lines.append(f"| {name} | {len(results[m])} | " + " | ".join(cells) + " |")

    # 2. 부분집합표 (Top-1)
    lines += ["", "## 2. 부분집합별 Top-1", "", "| 방법 | " + " | ".join(SUBSETS) + " |",
              "|---|" + "---|" * len(SUBSETS)]
    for m in main_methods:
        cells = []
        for sub in SUBSETS:
            a = agg([r["subsets"].get(sub, {}).get("top1_acc") for r in results[m].values()])
            cells.append(fmt(a, True, show_range=False))
        lines.append(f"| {display_name(m)} | " + " | ".join(cells) + " |")
    any_r = next(iter(next(iter(results.values())).values()))["subsets"]
    lines.append("| (건수) | " + " | ".join(str(any_r.get(s, {}).get("n", 0)) for s in SUBSETS) + " |")

    # 3. 구성요소 제거 실험표
    abl = [m for m in results if m.startswith("proposed_no_")]
    if args.reference in results and abl:
        keys = [("top1_acc", "Top-1", True), ("top3_acc", "Top-3", True), ("rate_mae", "과실 MAE(%p)", False),
                ("invalid_output_rate", "없는 출력", True), ("ece", "ECE", True)]
        lines += ["", "## 3. 구성요소 제거 실험 (괄호: 제안 방법 대비 차이)", "",
                  "| 구성 | " + " | ".join(k[1] for k in keys) + " |", "|---|" + "---|" * len(keys)]
        ref = overall[args.reference]
        lines.append(f"| {display_name(args.reference)} (전체) | " +
                     " | ".join(fmt(ref[k], p, False) for k, _, p in keys) + " |")
        for m in abl:
            cells = []
            for k, _, p in keys:
                a, b = overall[m].get(k), ref.get(k)
                if a is None or b is None:
                    cells.append("-")
                    continue
                d = a["mean"] - b["mean"]
                cells.append(f"{fmt(a, p, False)} ({100 * d:+.1f}%p)" if p else f"{fmt(a, p, False)} ({d:+.2f})")
            lines.append(f"| {display_name(m)} | " + " | ".join(cells) + " |")

    # 4. 목표 달성표
    if args.reference in results:
        lines += ["", f"## 4. 계획서 목표 달성 ({display_name(args.reference)})", "",
                  "| 목표 | 결과 | 달성 |", "|---|---|---|"]
        for k, desc, op, th in TARGETS:
            a = overall[args.reference].get(k)
            if a is None:
                lines.append(f"| {desc} | - | 측정 안 됨 |")
                continue
            ok = a["mean"] >= th if op == ">=" else a["mean"] <= th
            pct = k != "rate_mae"
            lines.append(f"| {desc} | {fmt(a, pct)} | {'달성' if ok else '미달'} |")
        if "b3" in results and overall["b3"].get("top1_acc") and overall[args.reference].get("top1_acc"):
            d = overall[args.reference]["top1_acc"]["mean"] - overall["b3"]["top1_acc"]["mean"]
            lines.append(f"| 공식 방식(B3)보다 Top-1 높음 | {100 * d:+.1f}%p | 유의성은 stats.py 결과 참고 |")

    text = "\n".join(lines)
    md_path = os.path.join(args.outdir, f"summary_{args.split}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n" + text)
    print(f"\n저장: {md_path}\n      {long_path}")


if __name__ == "__main__":
    main()
