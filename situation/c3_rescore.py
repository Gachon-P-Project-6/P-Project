"""
M3 상황 추출 - C3 상황 재순위 시험 (c3_rescore.py)

설계문서 4.1절 점수 식의 M3 항을 영상 모델 없이 먼저 붙여 본다.
    S(t) = log 사전확률(t) + M3 항(t)
    s_e(t) = Σ_j log(q̃_j(a_j(t, e)) · K_j)          촬영 차량이 e(A 또는 B)일 때 M3 속성과 유형 t가 맞는 정도
    - q̃_j: M3 속성 확률을 [0.05, 0.95]로 자르고 다시 정규화. K_j: 그 속성의 클래스 수
    - a_j(t, e): 유형 t의 속성 값을 촬영 차량 e 기준으로 바꾼 것 (attribute_table.csv, train_attrs.targets)
    - 'unknown' 속성, 유형에 없는 속성은 빼고, 3인칭 영상은 M3 항이 0
    촬영 차량 처리 (실제 영상에는 A/B 라벨이 없음)
    - 큰 쪽:  M3 항 = μ · max_e s_e(t)
    - 결합:  M3 항 = log Σ_e w(e | t, x) · exp(μ · s_e(t))
             w(e | t, x) ∝ p(e | t) · p(e | x) / p(e)
             p(e | t): 학습 세트에서 유형 t 영상의 촬영 차량 비율 (A/B 이름은 유형마다 정해져 있어서 치우침이 큼)
             p(e | x): ego_model.py가 특징으로 낸 확률. p(e): 학습 세트 전체 비율
    - 사전확률: B0처럼 학습 세트의 유형 빈도 (영상을 보지 않음). 후보는 학습에 나온 유형만 (C2)
    - μ는 학습 세트(M3·촬영 차량 모두 교차 예측)에서 고르고, 개발 세트에는 결과만 잰다.

비교하는 설정
    B0 사전확률          영상을 보지 않는 하한선 (B0의 1~3위를 전체 유형 분포로 넓힌 것)
    B0 + M3              위에 M3 항을 더함
    [오라클] 장소         정답 장소·장소 특징과 맞는 유형으로만 후보를 줄임 (영상 모델이 장소를 맞힌다고 가정)
    [오라클] 장소 + M3    위에 M3 항을 더함. 실제 영상 모델과 붙였을 때 M3가 보탤 몫의 대략적 상한
오라클 설정은 정답 라벨을 쓰므로 개발 세트 분석용이고 결과표의 주 결과가 아니다.

사용법 (P-Project 폴더에서, train_attrs.py와 ego_model.py를 돌린 뒤):
    python situation/c3_rescore.py
결과:
    situation/out/c3_<설정>_dev.csv     data_eval/evaluate.py 형식 예측 파일
    situation/out/explain_<영상 모델>_dev.jsonl  (--base를 줄 때) 영상별 상위 3개 유형, 내 과실, 상황 문장. 설명(RAG)·화면 입력
    situation/out/c3_explain_oracle_dev.jsonl   같은 형식, 오라클 장소 + M3 (분석용)
"""
import argparse, collections, csv, json, os, sys
from math import comb

import numpy as np

import common as C
from train_attrs import ATTRS, targets

sys.path.insert(0, C.DATA_EVAL)
from evaluate import evaluate_predictions  # noqa: E402

MU_GRID = [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
EGOS = ("A", "B")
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


def m3_scores(sit, types, att, attrs):
    """영상 1개 → {A: (len(types),), B: (len(types),)} 촬영 차량별 s_e(t). 1인칭이 아니거나 근거가 없으면 0"""
    out = {e: np.zeros(len(types)) for e in EGOS}
    if sit is None or sit.get("viewpoint") != 1:
        return out
    q = {}
    for a in attrs:
        r = sit["attributes"][a]
        if not r["unknown"]:
            q[a] = dict(zip(ATTRS[a], clip_norm([r["probs"][c] for c in ATTRS[a]])))
    for i, t in enumerate(types):
        for e in EGOS:
            tv = targets(att[t], e)
            out[e][i] = sum(np.log(q[a][tv[a]] * len(ATTRS[a])) for a in q if tv[a] in q[a])
    return out


def m3_term(sA, sB, mu, wA=None, wB=None):
    """촬영 차량 처리. 가중치가 없으면 큰 쪽, 있으면 log Σ_e w_e · exp(μ s_e) (w는 유형마다 합 1)"""
    if wA is None:
        return mu * np.maximum(sA, sB)
    return np.logaddexp(np.log(wA) + mu * sA, np.log(wB) + mu * sB)


def softmax(s):
    z = np.exp(s - s.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def top1_acc(S, y):
    return float((S.argmax(1) == y).mean())


def mcnemar(a_ok, b_ok):
    fix, brk = int((~a_ok & b_ok).sum()), int((a_ok & ~b_ok).sum())
    n, k = fix + brk, min(fix, brk)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return fix, brk, p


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


def score_base_model(args, d, types, rate, pick):
    """영상 모델(M2 등) 유형 확률 + M3. 그 모델은 학습 세트 교차 예측이 없어서 μ를 개발 세트 안에서 고른다.
    보고 값은 개발 세트를 이름 묶음 5겹으로 나눠, 다른 4겹에서 고른 μ를 남은 1겹에 적용한 결과(교차 검증)다."""
    rows = {r["video_name"]: r for r in C.read_csv(args.base)}
    cols = {int(c.split("_", 1)[1]): c for c in next(iter(rows.values())) if c.startswith("type_")}
    names, y = d["names"], d["y"]
    miss = [v for v in names if v not in rows]
    if miss:
        raise SystemExit(f"{args.base}에 개발 영상 {len(miss)}개가 없습니다.")
    P = np.array([[float(rows[v][cols[t]]) if t in cols else 0.0 for t in types] for v in names])
    lost = 1 - P.sum(1)
    only_m2 = sorted(set(cols) - set(types))
    P = np.clip(P, 1e-6, None)
    base = np.log(P / P.sum(1, keepdims=True))
    tag = os.path.splitext(os.path.basename(args.base))[0]
    print(f"\n[영상 모델 + M3: {tag}]")
    print(f"  유형 {len(cols)}개 중 후보 {len(types)}개와 겹침 {len(set(cols) & set(types))}개. "
          f"후보 밖 유형 {only_m2} 확률 평균 {lost.mean():.3f} (빼고 다시 정규화)")

    folds = np.array([C.group_fold(v, 5) for v in names])
    out, res = {}, {}
    for name, w in (("큰 쪽", None), ("결합", d["w"])):
        S_mu = {mu: base + m3_term(*d["s"], mu, *(w or (None, None))) for mu in MU_GRID}
        accs = {mu: top1_acc(S, y) for mu, S in S_mu.items()}
        pred = np.zeros(len(names), int)
        chosen = []
        for k in range(5):
            tr = folds != k
            mu_k = max(MU_GRID, key=lambda m: (float((S_mu[m][tr].argmax(1) == y[tr]).mean()), -m))
            chosen.append(mu_k)
            pred[~tr] = S_mu[mu_k][~tr].argmax(1)
        cv = float((pred == y).mean())
        mu_all = max(MU_GRID, key=lambda m: (accs[m], -m))
        print(f"  M3 {name:4s} 개발 μ별 Top-1: " + " ".join(f"{m}:{a:.1%}" for m, a in accs.items()))
        print(f"  {'':9s} 교차 검증 Top-1 {cv:.1%} (겹마다 고른 μ {chosen}), 개발 전체로 고르면 μ={mu_all}")
        # 예측 파일: 개발 전체로 고른 μ (채점기의 Top-3·과실·부분집합 지표용. Top-1은 위 교차 검증 값이 공정한 값)
        out[f"{tag}_m3_{'max' if w is None else 'joint'}"] = (f"{tag} + M3 ({name}, μ={mu_all})", S_mu[mu_all])
        res[name] = (S_mu[0], S_mu[mu_all], pred)
    out = {f"{tag}": (f"{tag} 단독", base), **out}

    def g(x, k):
        v = x.get(k)
        return "-" if v is None else (f"{v:.1%}" if k != "rate_mae" else f"{v:.1f}")

    print(f"  {'설정':44s} {'Top-1':>6s} {'Top-3':>6s} {'과실일치':>7s} {'과실MAE':>7s} | {'1인칭T1':>7s} {'헷갈림T1':>7s} {'3인칭T1':>7s}")
    for key, (title, S) in out.items():
        path = os.path.join(C.HERE, "out", f"c3_{key}_{args.split}.csv")
        write_preds(path, names, types, S, rate)
        r = evaluate_predictions(path, args.split, quiet=True)
        o, sb = r["overall"], r["subsets"]
        print(f"  {title:44s} {g(o, 'top1_acc'):>6s} {g(o, 'top3_acc'):>6s} {g(o, 'rate_exact'):>7s} {g(o, 'rate_mae'):>7s} | "
              f"{g(sb['1인칭'], 'top1_acc'):>7s} {g(sb['헷갈리는 유형'], 'top1_acc'):>7s} {g(sb['3인칭'], 'top1_acc'):>7s}")
    ok0 = base.argmax(1) == y
    for name, (_, S_best, pred) in res.items():
        fix, brk, p = mcnemar(ok0, pred == y)
        print(f"  단독 → + M3 ({name}, 교차 검증 예측): 맞게 바뀐 영상 {fix}개, 틀리게 바뀐 영상 {brk}개 (McNemar p={p:.3g})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev"], default="dev")
    ap.add_argument("--base", default="", help="영상 모델 유형 확률 CSV (video_name, type_<번호>...). 주면 그 모델 + M3도 채점")
    args = ap.parse_args()

    labels = C.load_labels()
    splits = C.load_splits()
    att = {int(r["type"]): r for r in C.read_csv(os.path.join(C.HERE, "attribute_table.csv"))}
    rate = {int(r["type"]): float(r["rate_A"]) for r in C.read_csv(os.path.join(C.DATA_EVAL, "type_table.csv"))}
    sit = {s: read_jsonl(os.path.join(C.HERE, "out", f"situation_{s}.jsonl")) for s in ("train", args.split)}
    party = {v: r.get("ego") for v, r in read_jsonl(os.path.join(C.HERE, "party.jsonl")).items()}
    ego_p = {}
    for s in ("train", args.split):   # ego_model.py 출력 (촬영 차량이 A일 확률)
        p = os.path.join(C.HERE, "out", f"ego_{s}.csv")
        if not os.path.exists(p):
            raise SystemExit(f"{p}가 없습니다. 먼저 python situation/ego_model.py 를 실행하세요.")
        ego_p[s] = {r["video_name"]: float(r["p_A"]) for r in C.read_csv(p)}

    train = [v for v, s in splits.items() if s == "train" and v in labels]
    cnt = collections.Counter(int(labels[v]["type"]) for v in train)
    types = sorted(t for t in cnt if t in att)
    logprior = np.log(np.array([cnt[t] for t in types], float) / sum(cnt[t] for t in types))
    scene_of = {}
    for v in train:
        scene_of.setdefault(int(labels[v]["type"]), collections.Counter())[(labels[v]["place"], labels[v]["feature"])] += 1
    scene = {t: scene_of[t].most_common(1)[0][0] for t in types}
    # p(e | t): 유형별 촬영 차량 A 비율 (학습 세트, 라플라스 1), p(e): 전체 비율
    ego_cnt = {t: collections.Counter() for t in types}
    for v in train:
        if party.get(v) in EGOS and int(labels[v]["type"]) in ego_cnt:
            ego_cnt[int(labels[v]["type"])][party[v]] += 1
    pA_t = np.array([(ego_cnt[t]["A"] + 1) / (ego_cnt[t]["A"] + ego_cnt[t]["B"] + 2) for t in types])
    nA, nB = sum(c["A"] for c in ego_cnt.values()), sum(c["B"] for c in ego_cnt.values())
    pA0 = nA / (nA + nB)
    by_type = sum(max(c["A"], c["B"]) for c in ego_cnt.values()) / (nA + nB)
    print(f"학습 세트 촬영 차량 A {nA} / B {nB}. 유형을 알면 다수 쪽으로 {by_type:.1%}를 맞힘 (유형 없이 {max(pA0, 1 - pA0):.1%})")

    def weights(names, split, use_type=True, use_model=True):
        """w(A | t, x), w(B | t, x): (영상 수, 유형 수)"""
        wA = np.tile(pA_t if use_type else np.full(len(types), 0.5), (len(names), 1))
        wB = 1 - wA
        if use_model:
            px = np.array([ego_p[split].get(v, pA0) for v in names])
            wA, wB = wA * (px / pA0)[:, None], wB * ((1 - px) / (1 - pA0))[:, None]
        z = wA + wB
        return wA / z, wB / z

    def build(split):
        names = [v for v, s in splits.items() if s == split and v in labels and int(labels[v]["type"]) in types]
        y = np.array([types.index(int(labels[v]["type"])) for v in names])
        base = np.tile(logprior, (len(names), 1))
        mask = np.array([[scene[t] == (labels[v]["place"], labels[v]["feature"]) for t in types] for v in names])
        mask[~mask.any(1)] = True
        orc = np.where(mask, base, -1e9)
        s_all = [m3_scores(sit[split].get(v), types, att, list(ATTRS)) for v in names]
        s_one = {a: [m3_scores(sit[split].get(v), types, att, [a]) for v in names] for a in ATTRS}
        stack = lambda L: (np.array([d["A"] for d in L]), np.array([d["B"] for d in L]))
        truth = np.array([party.get(v) for v in names])
        return dict(names=names, y=y, base=base, orc=orc, s=stack(s_all), s1={a: stack(L) for a, L in s_one.items()},
                    w=weights(names, split), w_type=weights(names, split, use_model=False),
                    w_model=weights(names, split, use_type=False), truth=truth)

    def ego_truth_w(d):
        """참고용: 촬영 차량을 정답으로 줄 때 (정답이 없는 영상은 큰 쪽과 같게 반반)"""
        wA = np.where(d["truth"] == "A", 1 - 1e-9, np.where(d["truth"] == "B", 1e-9, 0.5))[:, None] * np.ones(len(types))
        return wA, 1 - wA

    print("학습 세트(교차 예측)로 μ 고르는 중 ...")
    tr = build("train")
    pick = {}
    for key, b, w in (("B0 + M3 (큰 쪽)", tr["base"], None), ("B0 + M3 (결합)", tr["base"], tr["w"]),
                      ("오라클 장소 + M3 (큰 쪽)", tr["orc"], None), ("오라클 장소 + M3 (결합)", tr["orc"], tr["w"]),
                      ("오라클 장소 + M3 (유형별 비율만)", tr["orc"], tr["w_type"]),
                      ("오라클 장소 + M3 (분류기만)", tr["orc"], tr["w_model"])):
        accs = [top1_acc(b + m3_term(*tr["s"], mu, *(w or (None, None))), tr["y"]) for mu in MU_GRID]
        pick[key] = MU_GRID[int(np.argmax(accs))]
        print(f"  {key:26s} " + " ".join(f"{m}:{a:.1%}" for m, a in zip(MU_GRID, accs)) + f"  → μ={pick[key]}")
    print()

    d = build(args.split)
    y = d["y"]

    def S_of(base, key, w):
        return base + m3_term(*d["s"], pick[key], *(w or (None, None)))

    settings = {
        "b0prior": ("B0 사전확률", d["base"]),
        "b0_m3_max": ("B0 + M3 (A/B 큰 쪽)", S_of(d["base"], "B0 + M3 (큰 쪽)", None)),
        "b0_m3": ("B0 + M3 (A/B 결합)", S_of(d["base"], "B0 + M3 (결합)", d["w"])),
        "oracle_scene": ("[오라클] 장소", d["orc"]),
        "oracle_scene_m3_max": ("[오라클] 장소 + M3 (A/B 큰 쪽)", S_of(d["orc"], "오라클 장소 + M3 (큰 쪽)", None)),
        "oracle_scene_m3": ("[오라클] 장소 + M3 (A/B 결합)", S_of(d["orc"], "오라클 장소 + M3 (결합)", d["w"])),
    }
    os.makedirs(os.path.join(C.HERE, "out"), exist_ok=True)

    def g(x, k):
        v = x.get(k)
        return "-" if v is None else (f"{v:.1%}" if k != "rate_mae" else f"{v:.1f}")

    print(f"[개발 세트 {len(d['names'])}개, data_eval/evaluate.py 채점]")
    print(f"{'설정':32s} {'Top-1':>6s} {'Top-3':>6s} {'과실일치':>7s} {'과실MAE':>7s} | {'1인칭T1':>7s} {'헷갈림T1':>7s} {'3인칭T1':>7s}")
    for key, (title, S) in settings.items():
        path = os.path.join(C.HERE, "out", f"c3_{key}_{args.split}.csv")
        write_preds(path, d["names"], types, S, rate)
        r = evaluate_predictions(path, args.split, quiet=True)
        o, sb = r["overall"], r["subsets"]
        print(f"{title:32s} {g(o, 'top1_acc'):>6s} {g(o, 'top3_acc'):>6s} {g(o, 'rate_exact'):>7s} {g(o, 'rate_mae'):>7s} | "
              f"{g(sb['1인칭'], 'top1_acc'):>7s} {g(sb['헷갈리는 유형'], 'top1_acc'):>7s} {g(sb['3인칭'], 'top1_acc'):>7s}")
    print("(3인칭은 M3 항이 0이라 사전확률과 같음)\n")

    k = "오라클 장소 + M3 (결합)"
    mu = pick[k]
    print(f"[오라클 장소 + M3, 개발 Top-1]  (J*와 결합 방식은 학습 열로 정한다)")
    print(f"  {'':30s} {'학습':>6s} {'개발':>6s}")
    print(f"  {'M3 없음':30s} {top1_acc(tr['orc'], tr['y']):6.1%} {top1_acc(d['orc'], y):6.1%}")
    for a in ATTRS:
        print(f"  {'속성 ' + a + '만 (결합)':30s} {top1_acc(tr['orc'] + m3_term(*tr['s1'][a], mu, *tr['w']), tr['y']):6.1%} "
              f"{top1_acc(d['orc'] + m3_term(*d['s1'][a], mu, *d['w']), y):6.1%}")
    for name, kk, wkey in (("4개, A/B 큰 쪽", "오라클 장소 + M3 (큰 쪽)", None),
                           ("4개, 분류기만", "오라클 장소 + M3 (분류기만)", "w_model"),
                           ("4개, 유형별 비율만", "오라클 장소 + M3 (유형별 비율만)", "w_type"),
                           ("4개, 결합 (유형별 비율 + 분류기)", k, "w")):
        wt, wd = (tr[wkey], d[wkey]) if wkey else ((None, None), (None, None))
        print(f"  {name:30s} {top1_acc(tr['orc'] + m3_term(*tr['s'], pick[kk], *wt), tr['y']):6.1%} "
              f"{top1_acc(d['orc'] + m3_term(*d['s'], pick[kk], *wd), y):6.1%}")
    print(f"  {'4개, 촬영 차량 정답 (참고)':30s} {'':6s} {top1_acc(d['orc'] + m3_term(*d['s'], mu, *ego_truth_w(d)), y):6.1%}")

    ok = lambda S: S.argmax(1) == y
    for title, A, B in (("B0 → B0 + M3 (결합)", settings["b0prior"][1], settings["b0_m3"][1]),
                        ("오라클 장소 → + M3 (결합)", settings["oracle_scene"][1], settings["oracle_scene_m3"][1]),
                        ("오라클 장소 + M3: 큰 쪽 → 결합", settings["oracle_scene_m3_max"][1], settings["oracle_scene_m3"][1])):
        fix, brk, p = mcnemar(ok(A), ok(B))
        print(f"  {title}: 맞게 바뀐 영상 {fix}개, 틀리게 바뀐 영상 {brk}개 (McNemar p={p:.3g})")

    def write_explain(path, S):
        """설명용 출력 (영상별, 화면·RAG 입력). 형식은 README '출력 형식' 절"""
        P = softmax(S)
        with open(path, "w", encoding="utf-8") as f:
            for i, v in enumerate(d["names"]):
                s = sit[args.split].get(v) or {}
                first = s.get("viewpoint") == 1
                facts = []
                if first:
                    for a in ATTRS:
                        r = s["attributes"][a]
                        if not r["unknown"]:
                            c, p = max(r["probs"].items(), key=lambda kv: kv[1])
                            if p >= 0.6:
                                facts.append({"attr": a, "value": c, "prob": p, "text": SAY[a][c]})
                o = np.argsort(-P[i])[:3]
                pA = ego_p[args.split].get(v)
                me = ("A" if pA >= 0.5 else "B") if first and pA is not None else None
                rA = rate[types[o[0]]]
                f.write(json.dumps({
                    "video_name": v, "viewpoint": s.get("viewpoint"),
                    "top3": [{"type": types[j], "prob": round(float(P[i, j]), 3), "rate_A": rate[types[j]]} for j in o],
                    "my_side": me, "my_side_prob": round(pA if me == "A" else 1 - pA, 3) if me else None,
                    "my_fault": (rA if me == "A" else 100 - rA) if me else None,
                    "collision_time_s": (s.get("collision") or {}).get("time_s"),
                    "situation": facts}, ensure_ascii=False) + "\n")
        return os.path.relpath(path, C.PROJECT)

    if args.base:
        settings.update(score_base_model(args, d, types, rate, pick))
        tag = os.path.splitext(os.path.basename(args.base))[0]
        # 영상 모델 + M3 (결합, 개발 전체로 고른 μ): 실제 서비스와 같은 흐름의 설명 입력
        print(f"저장: {write_explain(os.path.join(C.HERE, 'out', f'explain_{tag}_{args.split}.jsonl'), settings[f'{tag}_m3_joint'][1])}")
    # 분석용: 오라클 장소 + M3 (정답 장소를 쓰므로 서비스용 아님)
    path = write_explain(os.path.join(C.HERE, "out", f"c3_explain_oracle_{args.split}.jsonl"), settings["oracle_scene_m3"][1])
    print(f"\n저장: situation/out/c3_*_{args.split}.csv, {path}")


if __name__ == "__main__":
    main()
