"""
M3 상황 추출 - C3 상황 재순위 시험 (c3_rescore.py)

설계문서 4.1절 점수 식의 M3 항을 영상 모델 없이 먼저 붙여 본다.
    S(t) = log 사전확률(t) + μ · max_{내 차 ∈ A,B} Σ_j log(q̃_j(a_j(t)) · K_j)
    - 사전확률: B0처럼 학습 세트의 유형 빈도 (영상을 보지 않음). 후보는 학습에 나온 유형만 (C2)
    - q̃_j: M3 속성 확률을 [0.05, 0.95]로 자르고 다시 정규화. K_j: 그 속성의 클래스 수
    - a_j(t): 유형 t의 속성 값 (attribute_table.csv). 내 차가 A인지 B인지 모르므로 두 경우 중 큰 쪽
    - 'unknown' 속성, 유형에 없는 속성, 3인칭 영상은 0
    - μ는 학습 세트(M3 교차 예측)에서 고르고, 개발 세트에는 결과만 잰다.

비교하는 설정
    B0 사전확률          영상을 보지 않는 하한선 (B0의 1~3위를 전체 유형 분포로 넓힌 것)
    B0 + M3              위에 M3 항을 더함
    [오라클] 장소         정답 장소·장소 특징과 맞는 유형으로만 후보를 줄임 (영상 모델이 장소를 맞힌다고 가정)
    [오라클] 장소 + M3    위에 M3 항을 더함. 실제 영상 모델과 붙였을 때 M3가 보탤 몫의 대략적 상한
오라클 설정은 정답 라벨을 쓰므로 개발 세트 분석용이고 결과표의 주 결과가 아니다.

사용법 (P-Project 폴더에서, train_attrs.py를 돌린 뒤):
    python situation/c3_rescore.py
결과:
    situation/out/c3_<설정>_dev.csv     data_eval/evaluate.py 형식 예측 파일
    situation/out/c3_explain_dev.jsonl  영상별 상위 3개 유형, 기본과실, 근거로 쓴 상황 (오라클 장소 + M3)
"""
import argparse, collections, csv, json, os, sys

import numpy as np

import common as C
from train_attrs import ATTRS, targets

sys.path.insert(0, C.DATA_EVAL)
from evaluate import evaluate_predictions  # noqa: E402

MU_GRID = [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
SAY = {
    "my_signal": {"green": "내 차 녹색 신호", "green_left": "내 차 좌회전 신호", "red": "내 차 적색 신호", "yellow": "내 차 황색 신호"},
    "my_entry": {"first": "내 차가 먼저 진입", "later": "상대 차가 먼저 진입", "simultaneous": "거의 동시에 진입"},
    "other_direction": {"left": "상대 차는 왼쪽에서", "right": "상대 차는 오른쪽에서", "opposite": "상대 차는 맞은편에서"},
    "my_progress": {"straight": "내 차 직진", "left": "내 차 좌회전", "right": "내 차 우회전", "uturn": "내 차 유턴", "lane_change": "내 차 차로 변경"},
}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return {r["video_name"]: r for r in map(json.loads, f)}


def clip_norm(p):
    q = np.clip(np.asarray(p, float), 0.05, 0.95)
    return q / q.sum()


def m3_terms(sit, types, att, attrs, ego_fixed=None):
    """영상 1개 → 유형별 M3 항 (len(types),). 근거가 없으면 0"""
    out = np.zeros(len(types))
    if sit is None or sit.get("viewpoint") != 1:
        return out
    q = {}
    for a in attrs:
        r = sit["attributes"][a]
        if not r["unknown"]:
            q[a] = dict(zip(ATTRS[a], clip_norm([r["probs"][c] for c in ATTRS[a]])))
    if not q:
        return out
    egos = [ego_fixed] if ego_fixed in ("A", "B") else ["A", "B"]
    for i, t in enumerate(types):
        best = -np.inf
        for ego in egos:
            tv = targets(att[t], ego)
            s = sum(np.log(q[a][tv[a]] * len(ATTRS[a])) for a in q if tv[a] in q[a])
            best = max(best, s)
        out[i] = best
    return out


def softmax(s):
    z = np.exp(s - s.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def top1_acc(S, y):
    return float((S.argmax(1) == y).mean())


def write_preds(path, names, types, S, rate):
    P = softmax(S)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video_name", "top1_type", "top1_prob", "top2_type", "top2_prob", "top3_type", "top3_prob", "pred_rate_A"])
        for i, v in enumerate(names):
            o = np.argsort(-P[i])[:3]
            row = [v]
            for j in o:
                row += [types[j], round(float(P[i, j]), 4)]
            w.writerow(row + [rate[types[o[0]]]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev"], default="dev")
    args = ap.parse_args()

    labels = C.load_labels()
    splits = C.load_splits()
    att = {int(r["type"]): r for r in C.read_csv(os.path.join(C.HERE, "attribute_table.csv"))}
    rate = {int(r["type"]): float(r["rate_A"]) for r in C.read_csv(os.path.join(C.DATA_EVAL, "type_table.csv"))}
    sit = {s: read_jsonl(os.path.join(C.HERE, "out", f"situation_{s}.jsonl")) for s in ("train", args.split)}
    party_path = os.path.join(C.HERE, "party.jsonl")
    party = {v: r.get("ego") for v, r in read_jsonl(party_path).items()} if os.path.exists(party_path) else {}

    train = [v for v, s in splits.items() if s == "train" and v in labels]
    cnt = collections.Counter(int(labels[v]["type"]) for v in train)
    types = sorted(t for t in cnt if t in att)
    logprior = np.log(np.array([cnt[t] for t in types], float) / sum(cnt[t] for t in types))
    scene_of = {}
    for v in train:
        scene_of.setdefault(int(labels[v]["type"]), collections.Counter())[(labels[v]["place"], labels[v]["feature"])] += 1
    scene = {t: scene_of[t].most_common(1)[0][0] for t in types}

    def build(split):
        names = [v for v, s in splits.items() if s == split and v in labels and int(labels[v]["type"]) in types]
        y = np.array([types.index(int(labels[v]["type"])) for v in names])
        base = np.tile(logprior, (len(names), 1))
        mask = np.array([[scene[t] == (labels[v]["place"], labels[v]["feature"]) for t in types] for v in names])
        mask[~mask.any(1)] = True
        oracle = np.where(mask, base, -1e9)
        term = {a: np.array([m3_terms(sit[split].get(v), types, att, [a]) for v in names]) for a in ATTRS}
        term_all = np.array([m3_terms(sit[split].get(v), types, att, list(ATTRS)) for v in names])
        term_ego = np.array([m3_terms(sit[split].get(v), types, att, list(ATTRS), party.get(v)) for v in names])
        return names, y, base, oracle, term, term_all, term_ego

    print("학습 세트(M3 교차 예측)로 μ 고르는 중 ...")
    _, y_tr, base_tr, orc_tr, term1_tr, term_tr, _ = build("train")
    first_tr = term_tr.any(1)
    pick = {}
    for key, b in (("B0 + M3", base_tr), ("[오라클] 장소 + M3", orc_tr)):
        accs = [top1_acc(b + mu * term_tr, y_tr) for mu in MU_GRID]
        pick[key] = MU_GRID[int(np.argmax(accs))]
        print(f"  {key:18s} " + "  ".join(f"μ={m}:{a:.1%}" for m, a in zip(MU_GRID, accs)) + f"  → μ={pick[key]}")
    print(f"  (학습 세트 중 M3 근거가 하나라도 있는 영상 {first_tr.mean():.1%})\n")

    names, y, base, orc, term, term_all, term_ego = build(args.split)
    settings = {
        "b0prior": ("B0 사전확률", base),
        "b0_m3": (f"B0 + M3 (μ={pick['B0 + M3']})", base + pick["B0 + M3"] * term_all),
        "oracle_scene": ("[오라클] 장소", orc),
        "oracle_scene_m3": (f"[오라클] 장소 + M3 (μ={pick['[오라클] 장소 + M3']})", orc + pick["[오라클] 장소 + M3"] * term_all),
    }
    os.makedirs(os.path.join(C.HERE, "out"), exist_ok=True)
    rows = []
    for key, (title, S) in settings.items():
        path = os.path.join(C.HERE, "out", f"c3_{key}_{args.split}.csv")
        write_preds(path, names, types, S, rate)
        r = evaluate_predictions(path, args.split, quiet=True)
        rows.append((title, r))

    def g(d, k):
        x = d.get(k)
        return "-" if x is None else (f"{x:.1%}" if k != "rate_mae" else f"{x:.1f}")

    print(f"[개발 세트 {len(names)}개, data_eval/evaluate.py 채점]")
    hdr = f"{'설정':34s} {'Top-1':>7s} {'Top-3':>7s} {'과실일치':>8s} {'과실MAE':>7s} | {'1인칭T1':>7s} {'헷갈림T1':>8s} {'3인칭T1':>7s}"
    print(hdr)
    for title, r in rows:
        o, sb = r["overall"], r["subsets"]
        print(f"{title:34s} {g(o, 'top1_acc'):>7s} {g(o, 'top3_acc'):>7s} {g(o, 'rate_exact'):>8s} {g(o, 'rate_mae'):>7s} | "
              f"{g(sb['1인칭'], 'top1_acc'):>7s} {g(sb['헷갈리는 유형'], 'top1_acc'):>8s} {g(sb['3인칭'], 'top1_acc'):>7s}")
    n_conf = rows[0][1]["subsets"]["헷갈리는 유형"]["n"]
    n_first = rows[0][1]["subsets"]["1인칭"]["n"]
    print(f"(1인칭 {n_first}개, 헷갈리는 유형 {n_conf}개. 3인칭은 M3 항이 0이라 사전확률과 같음)\n")

    mu = pick["[오라클] 장소 + M3"]
    print(f"[속성 하나씩만 넣을 때, 오라클 장소 + M3, μ={mu}, Top-1]  (J*는 학습 열로 정한다)")
    print(f"  {'':18s} {'학습':>6s} {'개발':>6s}")
    print(f"  {'M3 없음':18s} {top1_acc(orc_tr, y_tr):6.1%} {top1_acc(orc, y):6.1%}")
    for a in ATTRS:
        print(f"  {a:18s} {top1_acc(orc_tr + mu * term1_tr[a], y_tr):6.1%} {top1_acc(orc + mu * term[a], y):6.1%}"
              f"   (개발에서 이 속성 근거가 있는 영상 {term[a].any(1).mean():.1%})")
    print(f"  {'4개 모두':18s} {top1_acc(orc_tr + mu * term_tr, y_tr):6.1%} {top1_acc(orc + mu * term_all, y):6.1%}")
    if party:
        print(f"  4개 모두 + 내 차 A/B를 정답으로 줄 때 (참고, 개발) {top1_acc(orc + mu * term_ego, y):.1%}")
    for title, A, B in (("B0 → B0 + M3", base, base + pick["B0 + M3"] * term_all),
                        ("오라클 장소 → + M3", orc, orc + mu * term_all)):
        a_ok, b_ok = A.argmax(1) == y, B.argmax(1) == y
        fix, brk = int((~a_ok & b_ok).sum()), int((a_ok & ~b_ok).sum())
        # 부호 검정 (McNemar 정확 검정, 양측)
        from math import comb
        n, k = fix + brk, min(fix, brk)
        p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
        print(f"  {title}: M3로 맞게 바뀐 영상 {fix}개, 틀리게 바뀐 영상 {brk}개 (McNemar p={p:.3g})")

    # 설명용 출력 (영상별, 화면·RAG 입력 예시). 출력하지 않고 파일로만 저장
    S = settings["oracle_scene_m3"][1]
    P = softmax(S)
    path = os.path.join(C.HERE, "out", f"c3_explain_{args.split}.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for i, v in enumerate(names):
            s = sit[args.split].get(v)
            facts = []
            if s and s.get("viewpoint") == 1:
                for a in ATTRS:
                    r = s["attributes"][a]
                    if not r["unknown"]:
                        c, p = max(r["probs"].items(), key=lambda kv: kv[1])
                        if p >= 0.6:
                            facts.append({"attr": a, "value": c, "prob": p, "text": SAY[a][c]})
            o = np.argsort(-P[i])[:3]
            f.write(json.dumps({"video_name": v, "top3": [{"type": types[j], "prob": round(float(P[i, j]), 3),
                                                            "rate_A": rate[types[j]]} for j in o],
                                "situation": facts}, ensure_ascii=False) + "\n")
    print(f"\n저장: situation/out/c3_*_{args.split}.csv, {os.path.relpath(path, C.PROJECT)}")


if __name__ == "__main__":
    main()
