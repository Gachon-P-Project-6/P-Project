"""
M1 데이터·평가 - 공통 평가 스크립트 (evaluate.py)

PREDICTION_FORMAT.md 형식의 예측 파일을 받아 계획서 6.1의 지표를 계산한다.
모든 방법을 같은 코드로 채점하기 위한 것이다.

사용법:
    python evaluate.py --pred predictions/b0_dev.csv --split dev
    python evaluate.py --pred predictions/proposed_test_seed1.csv --split test --out results/proposed_test_seed1

계산하는 지표:
    유형    Top-1, Top-3, Macro-F1(평가 세트에 5건 이상인 유형), 존재하지 않는 유형/조합 출력 비율
    과실    정확 일치율, MAE(%p)
    신뢰도  ECE(15구간), 신뢰도 상위 50%만 답했을 때의 Top-1
    부분집합  1/3인칭, 교차로 종류, 헷갈리는 유형, 희소 유형, CCTV, 라벨 불일치 제외(clean), 길이 특이 영상,
             야간(frames/brightness.csv가 있을 때), 저해상도(세로 720px 미만)

결과 파일(--out 지정 시):
    <out>_metrics.json   전체 지표
    <out>_subsets.csv    부분집합별 지표
    <out>_per_type.csv   유형별 정밀도·재현율·F1
    <out>_confusions.csv 가장 많이 헷갈린 유형 쌍
"""
import argparse, collections, csv, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def to_int(x):
    return None if x is None or str(x).strip() == "" else int(float(x))


def to_float(x):
    return None if x is None or str(x).strip() == "" else float(x)


def ece_score(confs, correct, n_bins=15):
    if not confs:
        return None
    bins = [[] for _ in range(n_bins)]
    for c, ok in zip(confs, correct):
        b = min(n_bins - 1, int(c * n_bins))
        bins[b].append((c, ok))
    total = len(confs)
    e = 0.0
    for b in bins:
        if b:
            acc = sum(ok for _, ok in b) / len(b)
            conf = sum(c for c, _ in b) / len(b)
            e += len(b) / total * abs(acc - conf)
    return e


def compute(items, train_types, train_combos, min_support=5):
    """items: list of dict(true_type, true_rate, top=[t1,t2,t3], prob, pred_rate, combo)"""
    n = len(items)
    out = {"n": n}
    if n == 0:
        return out
    has_type = all(it["top"][0] is not None for it in items)
    if has_type:
        top1 = [it["top"][0] == it["true_type"] for it in items]
        out["top1_acc"] = sum(top1) / n
        if all(len([t for t in it["top"] if t is not None]) >= 3 for it in items):
            out["top3_acc"] = sum(it["true_type"] in it["top"][:3] for it in items) / n
        # Macro-F1: 평가 세트에 min_support건 이상 있는 유형
        support = collections.Counter(it["true_type"] for it in items)
        classes = sorted(t for t, c in support.items() if c >= min_support)
        f1s = []
        for c in classes:
            tp = sum(1 for it in items if it["top"][0] == c and it["true_type"] == c)
            fp = sum(1 for it in items if it["top"][0] == c and it["true_type"] != c)
            fn = sum(1 for it in items if it["top"][0] != c and it["true_type"] == c)
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            f1s.append(2 * p * r / (p + r) if p + r else 0.0)
        out["macro_f1"] = sum(f1s) / len(f1s) if f1s else None
        out["macro_f1_n_types"] = len(classes)
        # 존재하지 않는 출력
        if all(it["combo"] is not None for it in items):
            out["invalid_output_rate"] = sum(it["combo"] not in train_combos for it in items) / n
            out["invalid_output_basis"] = "4개 요소 조합이 학습 데이터에 없음"
        else:
            out["invalid_output_rate"] = sum(it["top"][0] not in train_types for it in items) / n
            out["invalid_output_basis"] = "유형 번호가 학습 데이터에 없음"
        confs = [it["prob"] for it in items if it["prob"] is not None]
        if len(confs) == n:
            out["ece"] = ece_score(confs, top1)
            order = sorted(range(n), key=lambda i: -items[i]["prob"])
            half = order[: max(1, n // 2)]
            out["top1_acc_at_50pct_coverage"] = sum(top1[i] for i in half) / len(half)
    rates = [(it["pred_rate"], it["true_rate"]) for it in items if it["pred_rate"] is not None]
    if len(rates) == n:
        out["rate_exact"] = sum(p == t for p, t in rates) / n
        out["rate_mae"] = sum(abs(p - t) for p, t in rates) / n
    return out


def evaluate_predictions(pred_path, split, labels_path=None, splits_dir=None, type_table_path=None,
                         confusable_path=None, video_info_path=None, rare_threshold=30, quiet=False):
    """예측 파일 하나를 채점해 {overall, subsets, items, train_count}를 돌려준다 (다른 코드에서 불러 쓰기용)"""
    labels_path = labels_path or os.path.join(HERE, "labels.csv")
    splits_dir = splits_dir or os.path.join(HERE, "splits", "v2")
    type_table_path = type_table_path or os.path.join(HERE, "type_table.csv")
    confusable_path = confusable_path or os.path.join(HERE, "confusable_groups.csv")
    video_info_path = video_info_path or os.path.join(HERE, "frames", "video_info.csv")
    labels = {r["video_name"]: r for r in read_csv(labels_path)}
    table = {int(r["type"]): int(r["rate_A"]) for r in read_csv(type_table_path)}
    train_names = [r["video_name"] for r in read_csv(os.path.join(splits_dir, "train.csv"))]
    eval_names = [r["video_name"] for r in read_csv(os.path.join(splits_dir, f"{split}.csv"))]

    train_rows = [labels[n] for n in train_names]
    # '존재하지 않는 출력'은 모델이 낼 수 있는 출력 목록(label_space.json, v1 학습 세트 기준 97유형·115조합)으로 판단한다.
    # 분할 v2는 중복을 빼서 학습 세트의 유형·조합이 조금 줄었지만, 번호표와 출력 목록은 v1 기준으로 고정이다.
    ls_path = os.path.join(HERE, "label_space.json")
    if os.path.exists(ls_path):
        with open(ls_path, encoding="utf-8") as f:
            ls = json.load(f)
        train_types = {int(t) for t in ls["types"]}
        train_combos = {tuple(int(x) for x in c) for c in ls["combos"]}
    else:
        train_types = {int(r["type"]) for r in train_rows}
        train_combos = {(int(r["place"]), int(r["feature"]), int(r["a_progress"]), int(r["b_progress"])) for r in train_rows}
    train_count = collections.Counter(int(r["type"]) for r in train_rows)

    confusable = set()
    if os.path.exists(confusable_path):
        confusable = {int(r["type"]) for r in read_csv(confusable_path)}
    unusual, lowres = set(), set()
    if os.path.exists(video_info_path):
        vi = read_csv(video_info_path)
        unusual = {r["video_name"] for r in vi if r["status"] != "ok"}
        lowres = {r["video_name"] for r in vi if r["height"] and int(r["height"]) < 720}
    night = None
    brightness_path = os.path.join(os.path.dirname(video_info_path), "brightness.csv")
    if os.path.exists(brightness_path):
        night = {r["video_name"] for r in read_csv(brightness_path) if r["is_night"] == "1"}

    preds = {r["video_name"]: r for r in read_csv(pred_path)}
    missing = [n for n in eval_names if n not in preds]
    if missing:
        raise SystemExit(f"{os.path.basename(pred_path)}: 예측 파일에 {split} 영상 {len(missing)}개가 없습니다. 예: {missing[:3]}")
    extra = set(preds) - set(eval_names)
    if extra:
        if not quiet:
            print(f"[주의] {split}에 없는 영상 {len(extra)}개는 무시합니다.")

    items = []
    for n in eval_names:
        lab, p = labels[n], preds[n]
        top = [to_int(p.get("top1_type")), to_int(p.get("top2_type")), to_int(p.get("top3_type"))]
        pred_rate = to_float(p.get("pred_rate_A"))
        if pred_rate is None and top[0] is not None:
            pred_rate = table.get(top[0])
        combo = None
        if all(p.get(k, "") != "" for k in ("pred_place", "pred_feature", "pred_a", "pred_b")):
            combo = tuple(to_int(p[k]) for k in ("pred_place", "pred_feature", "pred_a", "pred_b"))
        t = int(lab["type"])
        items.append({
            "video_name": n, "true_type": t, "true_rate": int(lab["rate_A"]), "top": top,
            "prob": to_float(p.get("top1_prob")), "pred_rate": pred_rate, "combo": combo,
            "pov": lab["pov"], "place_name": lab["place_name"], "flags": lab["flags"],
            "confusable": t in confusable, "rare": train_count[t] < rare_threshold,
            "unusual_length": n in unusual, "lowres": n in lowres,
            "night": None if night is None else n in night,
        })

    overall = compute(items, train_types, train_combos)
    subsets = {
        "전체": items,
        "clean(라벨 불일치 제외)": [i for i in items if "rate_mismatch" not in i["flags"]],
        "1인칭": [i for i in items if i["pov"] == "1"],
        "3인칭": [i for i in items if i["pov"] == "3"],
        "헷갈리는 유형": [i for i in items if i["confusable"]],
        "헷갈리지 않는 유형": [i for i in items if not i["confusable"]],
        f"희소 유형(학습<{rare_threshold})": [i for i in items if i["rare"]],
        "CCTV": [i for i in items if "cctv" in i["flags"]],
        "길이 특이": [i for i in items if i["unusual_length"]],
        "저해상도(세로<720)": [i for i in items if i["lowres"]],
    }
    if items and items[0]["night"] is not None:
        subsets["야간"] = [i for i in items if i["night"]]
        subsets["주간"] = [i for i in items if not i["night"]]
    for place in sorted({i["place_name"] for i in items}):
        subsets[f"장소:{place}"] = [i for i in items if i["place_name"] == place]
    sub_results = {k: compute(v, train_types, train_combos) for k, v in subsets.items()}

    return {"overall": overall, "subsets": sub_results, "items": items, "train_count": train_count}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--split", required=True, choices=["dev", "test", "train"])
    ap.add_argument("--labels", default=os.path.join(HERE, "labels.csv"))
    ap.add_argument("--splits", default=os.path.join(HERE, "splits", "v2"))
    ap.add_argument("--type-table", default=os.path.join(HERE, "type_table.csv"))
    ap.add_argument("--confusable", default=os.path.join(HERE, "confusable_groups.csv"))
    ap.add_argument("--video-info", default=os.path.join(HERE, "frames", "video_info.csv"))
    ap.add_argument("--rare-threshold", type=int, default=30)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    res = evaluate_predictions(args.pred, args.split, args.labels, args.splits, args.type_table,
                               args.confusable, args.video_info, args.rare_threshold)
    overall, sub_results, items, train_count = res["overall"], res["subsets"], res["items"], res["train_count"]

    # 출력
    def fmt(v, pct=True):
        if v is None:
            return "-"
        return f"{100*v:.1f}%" if pct else f"{v:.2f}"
    print(f"\n=== {os.path.basename(args.pred)} / {args.split} {overall['n']}건 ===")
    for k, label, pct in [("top1_acc", "유형 Top-1", True), ("top3_acc", "유형 Top-3", True),
                          ("macro_f1", "Macro-F1", True), ("rate_exact", "과실 정확 일치", True),
                          ("rate_mae", "과실 MAE(%p)", False), ("invalid_output_rate", "존재하지 않는 출력", True),
                          ("ece", "ECE", True), ("top1_acc_at_50pct_coverage", "신뢰도 상위 50% Top-1", True)]:
        if k in overall:
            print(f"  {label:<22} {fmt(overall[k], pct)}")
    if "macro_f1_n_types" in overall:
        print(f"  (Macro-F1 대상 유형 {overall['macro_f1_n_types']}개)")
    print("\n  부분집합                     건수   Top-1   과실MAE")
    for k, r in sub_results.items():
        if r["n"]:
            print(f"  {k:<26} {r['n']:>5}  {fmt(r.get('top1_acc')):>6}  {fmt(r.get('rate_mae'), False):>6}")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out + "_metrics.json", "w", encoding="utf-8") as f:
            json.dump({"pred": args.pred, "split": args.split, "overall": overall, "subsets": sub_results},
                      f, ensure_ascii=False, indent=2)
        with open(args.out + "_subsets.csv", "w", newline="", encoding="utf-8-sig") as f:
            keys = ["n", "top1_acc", "top3_acc", "macro_f1", "rate_exact", "rate_mae", "invalid_output_rate", "ece"]
            w = csv.writer(f)
            w.writerow(["subset"] + keys)
            for k, r in sub_results.items():
                w.writerow([k] + [r.get(x, "") for x in keys])
        if overall.get("top1_acc") is not None:
            support = collections.Counter(i["true_type"] for i in items)
            with open(args.out + "_per_type.csv", "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["type", "support", "train_count", "precision", "recall", "f1"])
                for c in sorted(support):
                    tp = sum(1 for i in items if i["top"][0] == c and i["true_type"] == c)
                    fp = sum(1 for i in items if i["top"][0] == c and i["true_type"] != c)
                    fn = support[c] - tp
                    p = tp / (tp + fp) if tp + fp else 0.0
                    r = tp / (tp + fn) if tp + fn else 0.0
                    w.writerow([c, support[c], train_count[c], round(p, 4), round(r, 4),
                                round(2 * p * r / (p + r), 4) if p + r else 0.0])
            pairs = collections.Counter((i["true_type"], i["top"][0]) for i in items if i["top"][0] != i["true_type"])
            with open(args.out + "_confusions.csv", "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["true_type", "pred_type", "count"])
                for (t, p), c in pairs.most_common(50):
                    w.writerow([t, p, c])
        print(f"\n결과 저장: {os.path.abspath(args.out)}_*.csv / _metrics.json")


if __name__ == "__main__":
    main()
