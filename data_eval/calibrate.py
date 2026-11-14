"""
M1 데이터·평가 - 확신도 보정 (calibrate.py)

모델이 자기 답을 실제 정답률보다 과하게(또는 덜) 확신하면 ECE가 높게 나온다.
온도 보정(temperature scaling)은 확률을 p^(1/T)로 고르게 펴서 이 차이를 줄인다.
1위 답은 바뀌지 않으므로 Top-1·Top-3·과실 점수는 그대로이고, 확신도(top1_prob)와 ECE만 바뀐다.

규칙 (테스트 누수 방지)
  - 온도 T는 개발 세트로만 정한다.
  - 개발 세트 성적은 5겹 교차검증(다른 4겹으로 정한 T를 나머지 1겹에 적용)으로 계산해 부풀지 않게 한다.
  - 테스트 세트에는 개발 세트 전체로 정한 T를 그대로 적용한다 (테스트로 T를 다시 정하지 않음).

입력: 모델이 저장한 전체 유형 확률 npz (video_names, type_probs, type_classes)
      M2 예측 저장 코드가 만드는 predictions/<방법>_<split>_seed<번호>.npz 형식

사용법 (data_eval 폴더에서):
    python calibrate.py fit   --name m2_ep20                 # 개발 세트로 T 정하기 + 보정된 개발 예측 CSV
    python calibrate.py apply --name m2_ep20 --split test    # 모델 확정 후: 같은 T로 테스트 예측 보정
결과:
    results/calibration_<방법>.json                      시드별 T, 보정 전후 ECE
    predictions/<방법>_cal_<split>_seed<번호>.csv          보정된 예측 (run_all_eval.py로 바로 채점)
"""
import argparse, csv, glob, json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dataset import LabelSpace, write_predictions  # noqa: E402

T_GRID = np.round(np.arange(0.5, 5.0001, 0.01), 2)


def load_npz(path, ls):
    d = np.load(path, allow_pickle=False)
    names = [str(x) for x in d["video_names"]]
    P = d["type_probs"].astype(np.float64)
    cls = [int(x) for x in d["type_classes"]]
    if cls != list(ls.types):  # 번호표 순서가 다르면 맞춰 준다
        idx = {t: i for i, t in enumerate(cls)}
        Q = np.zeros((len(names), ls.n_types))
        for j, t in enumerate(ls.types):
            if t in idx:
                Q[:, j] = P[:, idx[t]]
        P = Q / np.clip(Q.sum(1, keepdims=True), 1e-12, None)
    return names, P


def scale(P, T):
    lg = np.log(np.clip(P, 1e-12, 1.0)) / T
    lg -= lg.max(1, keepdims=True)
    Q = np.exp(lg)
    return Q / Q.sum(1, keepdims=True)


def nll(P, y):
    return float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1.0))))


def ece(P, y, bins=15):
    conf, ok = P.max(1), P.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(e)


def fit_T(P, y):
    return float(T_GRID[int(np.argmin([nll(scale(P, t), y) for t in T_GRID]))])


def seed_files(name, split):
    out = {}
    for p in glob.glob(os.path.join(HERE, "predictions", f"{name}_{split}_seed*.npz")):
        m = re.search(r"_seed(\d+)\.npz$", p)
        if m:
            out[int(m.group(1))] = p
    return dict(sorted(out.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fit", "apply"])
    ap.add_argument("--name", required=True, help="방법 이름 (예: m2_ep20)")
    ap.add_argument("--split", default="test", help="apply할 세트 (기본 test)")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    ls = LabelSpace.load()
    with open(os.path.join(HERE, "labels.csv"), encoding="utf-8-sig") as f:
        true = {r["video_name"]: int(r["type"]) for r in csv.DictReader(f)}
    tidx = {t: i for i, t in enumerate(ls.types)}
    cal_path = os.path.join(HERE, "results", f"calibration_{args.name}.json")

    if args.mode == "fit":
        files = seed_files(args.name, "dev")
        if not files:
            sys.exit(f"predictions/{args.name}_dev_seed*.npz 가 없습니다.")
        report = {"name": args.name, "seeds": {}}
        for seed, path in files.items():
            names, P = load_npz(path, ls)
            y = np.array([tidx.get(true.get(n), -1) for n in names])
            ok = y >= 0                       # 번호표에 없는 유형(학습에 없던 유형)은 T를 정할 때 뺀다
            T_full = fit_T(P[ok], y[ok])
            # 교차검증: 겹마다 다른 겹으로 T를 정해 적용 → 부풀지 않은 개발 세트 확률
            rng = np.random.default_rng(seed)
            idx_ok = np.nonzero(ok)[0]
            folds = np.array_split(rng.permutation(idx_ok), args.folds)
            Pcv = P.copy()
            for k in range(args.folds):
                tr = np.concatenate([folds[j] for j in range(args.folds) if j != k])
                Pcv[folds[k]] = scale(P[folds[k]], fit_T(P[tr], y[tr]))
            rest = np.setdiff1d(np.arange(len(names)), idx_ok)
            if len(rest):
                Pcv[rest] = scale(P[rest], T_full)
            out = os.path.join(HERE, "predictions", f"{args.name}_cal_dev_seed{seed}.csv")
            write_predictions(out, names, Pcv, ls)
            r = {"T": T_full, "ece_before": ece(P[ok], y[ok]), "ece_after_cv": ece(Pcv[ok], y[ok]),
                 "top1_unchanged": bool(np.all(Pcv.argmax(1) == P.argmax(1)))}
            report["seeds"][str(seed)] = r
            print(f"seed{seed}: T={T_full:.2f}  ECE {100 * r['ece_before']:.1f}% → {100 * r['ece_after_cv']:.1f}% "
                  f"(교차검증)  1위 답 그대로: {r['top1_unchanged']}  → {os.path.relpath(out, HERE)}")
        Ts = [v["T"] for v in report["seeds"].values()]
        report["T_mean"] = float(np.mean(Ts))
        os.makedirs(os.path.dirname(cal_path), exist_ok=True)
        with open(cal_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\n저장: {os.path.relpath(cal_path, HERE)}")
        print(f"채점: python run_all_eval.py --split dev --reference {args.name}_cal")

    else:
        if not os.path.exists(cal_path):
            sys.exit(f"{cal_path}가 없습니다. 먼저 calibrate.py fit --name {args.name}")
        with open(cal_path, encoding="utf-8") as f:
            report = json.load(f)
        files = seed_files(args.name, args.split)
        if not files:
            sys.exit(f"predictions/{args.name}_{args.split}_seed*.npz 가 없습니다.")
        for seed, path in files.items():
            T = report["seeds"].get(str(seed), {}).get("T", report["T_mean"])
            names, P = load_npz(path, ls)
            out = os.path.join(HERE, "predictions", f"{args.name}_cal_{args.split}_seed{seed}.csv")
            write_predictions(out, names, scale(P, T), ls)
            print(f"seed{seed}: T={T:.2f} (개발 세트로 정한 값) → {os.path.relpath(out, HERE)}")


if __name__ == "__main__":
    main()
