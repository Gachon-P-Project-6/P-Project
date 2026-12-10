"""
사용자 답 → 내 차가 A인지 B인지 (user_side.py, 데모의 입력 양식용)

멘토링(12/7) 피드백: 내 차 A/B를 모델이 추측하지 말고 사용자에게 묻는다.
그런데 A/B는 유형마다 뜻이 다르다 (110번: A 대로 직진 · B 소로 좌회전, 21번: A 오른쪽에서 직진 · B 왼쪽에서 직진).
사용자는 A/B를 모르므로 '내 차 진행', '상대 차가 온 쪽'처럼 답하기 쉬운 질문을 하고,
M2가 예측한 유형의 A쪽 설명과 B쪽 설명 중 답과 더 잘 맞는 쪽을 내 차로 정한다.

- 유형별 A/B 속성은 situation/attribute_table.csv (M3 학습 정답과 같은 표, train_attrs.targets와 같은 방향 규칙)
- 답으로 A/B가 갈리지 않으면 side=None → 화면에서 유형 설명 두 줄(side_options)을 보여 주고 고르게 하거나 M3 판정을 쓴다.

사용법 (P-Project 폴더에서):
    from user_side import QUESTIONS, resolve_side, side_options
    resolve_side(110, {"my_progress": "straight"})        # → side "A"
    python situation/user_side.py --type 110 --answers my_progress=left
    python situation/user_side.py --simulate               # 개발·테스트 세트 모의 실험 (집계만 출력)
"""
import argparse, csv, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
FLIP = {"first": "later", "later": "first", "simultaneous": "simultaneous"}
MIRROR = {"left": "right", "right": "left", "opposite": "opposite"}

# 화면에 그대로 쓸 질문. 값은 영어 코드, 보기는 한국어. '모름'은 답하지 않은 것으로 본다.
QUESTIONS = [
    {"id": "my_progress", "text": "내 차는 어떻게 움직이고 있었나요?",
     "options": [("straight", "직진"), ("left", "좌회전"), ("right", "우회전"), ("uturn", "유턴"),
                 ("lane_change", "차로 변경·추월"), ("start", "멈춰 있다가 출발"), ("round_enter", "회전교차로에 들어가는 중"),
                 ("round_inside", "회전교차로 안에서 도는 중"), ("", "모름")]},
    {"id": "other_direction", "text": "상대 차는 어느 쪽에서 왔나요? (내 차 기준)",
     "options": [("left", "왼쪽"), ("right", "오른쪽"), ("opposite", "맞은편"), ("", "모름")]},
    {"id": "my_road", "text": "내 차가 달린 길은 상대 차 길과 비교해 어땠나요?",
     "options": [("wide", "더 넓은 길(대로)"), ("narrow", "더 좁은 길(소로)"), ("", "비슷함·모름")]},
    {"id": "my_entry", "text": "교차로에 누가 먼저 들어갔나요?",
     "options": [("first", "내 차가 먼저"), ("later", "상대 차가 먼저"), ("simultaneous", "거의 동시에"), ("", "모름")]},
    {"id": "my_signal", "text": "내 차가 교차로에 들어갈 때 신호는?",
     "options": [("green", "녹색"), ("green_left", "녹색 좌회전 화살표"), ("yellow", "황색"), ("red", "적색"),
                 ("no_signal", "내 쪽 신호등이 없거나 꺼져 있었음"), ("", "모름")]},
]
QIDS = [q["id"] for q in QUESTIONS]

# 사용자 답 → 상황 문장 (infer.py SAY와 같은 말투, RAG 입력의 situation 목록에 들어감)
USER_SAY = {
    "my_progress": {"straight": "내 차 직진", "left": "내 차 좌회전", "right": "내 차 우회전", "uturn": "내 차 유턴",
                    "lane_change": "내 차 차로 변경·추월", "start": "내 차가 멈춰 있다가 출발",
                    "round_enter": "내 차가 회전교차로에 진입 중", "round_inside": "내 차가 회전교차로 안에서 회전 중"},
    "other_direction": {"left": "상대 차는 왼쪽에서", "right": "상대 차는 오른쪽에서", "opposite": "상대 차는 맞은편에서"},
    "my_road": {"wide": "내 차가 더 넓은 길(대로)", "narrow": "내 차가 더 좁은 길(소로)"},
    "my_entry": {"first": "내 차가 먼저 진입", "later": "상대 차가 먼저 진입", "simultaneous": "거의 동시에 진입"},
    "my_signal": {"green": "내 차 녹색 신호", "green_left": "내 차 좌회전 신호", "yellow": "내 차 황색 신호",
                  "red": "내 차 적색 신호", "no_signal": "내 쪽 신호등 없음(무신호)"},
}


def merge_facts(model_facts, answers):
    """M3 상황 문장 + 사용자 답 → 상황 문장 목록. 같은 항목은 사용자 답이 이긴다 (source "user", prob 1.0)."""
    user = [{"attr": q, "value": v, "prob": 1.0, "text": USER_SAY[q][v], "source": "user"}
            for q in QIDS if (v := (answers or {}).get(q)) in USER_SAY[q]]
    answered = {f["attr"] for f in user}
    return user + [f for f in (model_facts or []) if f.get("attr") not in answered]


def _read_table():
    with open(os.path.join(HERE, "attribute_table.csv"), encoding="utf-8-sig", newline="") as f:
        return {int(r["type"]): r for r in csv.DictReader(f)}


TABLE = _read_table()


def _read_no_signal():
    """유형표 원본에서 '무신호' 쪽 (attribute_table은 A쪽 무신호를 빈칸으로 둠)"""
    path = os.path.join(HERE, "..", "data_eval", "situation_types.csv")
    out = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                out[int(r["type"])] = {s for s in "AB" if r[f"{s}_signal_entry"] == "no_signal"}
    return out


NO_SIGNAL = _read_no_signal()


def _progress(text, base):
    """유형표 진행 설명 → 내 차 진행 코드 (attribute_table의 값에 회전교차로·추월을 더함)"""
    s = re.sub(r"\[[^\]]*\]", "", text).replace(" ", "")
    if "회전교차로" in s and "진입" in s:
        return "round_enter"
    if s.startswith("회전(") or "교차로내회전" in s:
        return "round_inside"
    if "추월" in s:
        return "lane_change"
    if "정차후출발" in s:
        return "start"
    return base


def _road(text):
    s = text.replace(" ", "")
    return "wide" if "대로" in s else "narrow" if "소로" in s else ""


def profile(type_id):
    """유형 하나 → {"A": 내 차가 A일 때의 답, "B": 내 차가 B일 때의 답} (train_attrs.targets와 같은 규칙)"""
    r = TABLE.get(int(type_id))
    if r is None:
        return None
    a_full, b_full = r["a_progress_full"], r["b_progress_full"]
    ns = NO_SIGNAL.get(int(type_id), set())
    return {
        "B": {"my_progress": _progress(b_full, r["b_progress"]), "other_direction": r["a_direction"],
              "my_road": _road(b_full), "my_entry": r["b_entry"],
              "my_signal": "no_signal" if "B" in ns else r["b_signal"]},
        "A": {"my_progress": _progress(a_full, r["a_progress"]), "other_direction": MIRROR.get(r["a_direction"], ""),
              "my_road": _road(a_full), "my_entry": FLIP.get(r["b_entry"], ""),
              "my_signal": "no_signal" if "A" in ns else r["a_signal"]},
    }


def side_options(type_id):
    """확인용 보기: 유형 설명의 A쪽, B쪽 문장 ("내 차는 어느 쪽인가요?")"""
    r = TABLE.get(int(type_id))
    if r is None:
        return []
    return [{"side": "A", "text": r["a_progress_full"]}, {"side": "B", "text": r["b_progress_full"]}]


def resolve_side(type_id, answers):
    """사용자 답 → {"side": "A"/"B"/None, "score": {...}, "used": [근거가 된 질문], "ask": [더 물으면 갈리는 질문]}

    질문마다 A쪽 값과 B쪽 값이 다를 때만 점수를 준다 (답과 같으면 +1, 다르면 -1).
    두 쪽 점수가 같으면 side=None.
    """
    prof = profile(type_id)
    if prof is None:
        return {"side": None, "score": {"A": 0, "B": 0}, "used": [], "ask": []}
    score = {"A": 0, "B": 0}
    used, ask = [], []
    for q in QIDS:
        va, vb = prof["A"][q], prof["B"][q]
        if not va and not vb or va == vb:
            continue                       # 이 유형에서는 A/B를 가르지 못하는 질문
        ans = (answers or {}).get(q) or ""
        if not ans:
            ask.append(q)
            continue
        hit = False
        for s, v in (("A", va), ("B", vb)):
            if v:
                score[s] += 1 if v == ans else -1
                hit |= v == ans
        if hit:
            used.append(q)
    side = "A" if score["A"] > score["B"] else "B" if score["B"] > score["A"] else None
    return {"side": side, "score": score, "used": used, "ask": ask}


# ---------------------------------------------------------------- 모의 실험
def simulate(question_sets, noise=0.0, seed=0):
    """정답 유형·정답 촬영 차량에서 나온 답을 사용자가 정확히 입력했다고 가정 (상한값).
    유형은 M2 1위 예측을 쓰고, 답으로 A/B가 안 갈리면 M3 판정을 쓴다. 집계만 출력한다.
    noise > 0이면 답마다 그 비율로 다른 보기(모름 제외)를 잘못 고른 것으로 바꾼다."""
    import random
    rng = random.Random(seed)
    opts = {q["id"]: [v for v, _ in q["options"] if v] for q in QUESTIONS}
    sys.path.insert(0, HERE)
    import common as C
    ROOT = os.path.join(HERE, "..")
    labels = {r["video_name"]: r for r in csv.DictReader(open(os.path.join(ROOT, "data_eval", "labels.csv"), encoding="utf-8-sig"))}
    ego = {r["video_name"]: r["ego"] for r in csv.DictReader(open(os.path.join(ROOT, "data_eval", "ego_sides.csv"), encoding="utf-8-sig"))}
    files = {"dev": "explain_m2_ep20_dev_seed1_all_types_dev.jsonl", "test": "explain_m2_ep20_test_seed2_test.jsonl"}
    for split, fn in files.items():
        rows = [json.loads(l) for l in open(os.path.join(HERE, "out", fn), encoding="utf-8")]
        rows = [r for r in rows if r["viewpoint"] == 1 and ego.get(r["video_name"]) in ("A", "B") and r["top3"]]
        print(f"\n[{split}] 1인칭·정답 있는 영상 {len(rows)}건 (M2 {'시드 1' if split == 'dev' else '시드 2'} 1위 유형 기준"
              + (f", 답마다 {noise:.0%} 확률로 틀리게 입력" if noise else "") + ")")
        print(f"  {'입력':<44} {'A/B 정확':>8} {'답으로 정함':>10} {'내 과실 MAE':>11} {'정확 일치':>9}")
        for name, qs in question_sets:
            ok = dec = exact = 0
            err = 0.0
            for r in rows:
                v, e = r["video_name"], ego[r["video_name"]]
                L = labels[v]
                true_ans = profile(int(L["type"]))[e] if qs else {}
                ans = {q: true_ans.get(q, "") for q in qs}
                for q, a in ans.items():
                    if a and rng.random() < noise:
                        ans[q] = rng.choice([o for o in opts[q] if o != a])
                top = r["top3"][0]
                res = resolve_side(top["type"], ans) if qs != ["oracle"] else {"side": e}
                side = res["side"] or r["my_side"]
                dec += res["side"] is not None
                ok += side == e
                pred = top["rate_A"] if side == "A" else 100 - top["rate_A"]
                true = float(L["rate_A"]) if e == "A" else 100 - float(L["rate_A"])
                err += abs(pred - true)
                exact += pred == true
            n = len(rows)
            print(f"  {name:<44} {ok / n:>8.1%} {dec / n:>10.1%} {err / n:>10.1f}%p {exact / n:>9.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", type=int)
    ap.add_argument("--answers", nargs="*", default=[], help="질문id=값 (예: my_progress=left other_direction=right)")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--noise", type=float, default=0.0, help="모의 실험에서 답을 틀리게 넣는 비율 (예: 0.1)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.simulate:
        simulate([
            ("모델만 (M3 판정)", []),
            ("내 차 진행", ["my_progress"]),
            ("내 차 진행 + 상대 방향", ["my_progress", "other_direction"]),
            ("진행 + 방향 + 길 넓이", ["my_progress", "other_direction", "my_road"]),
            ("진행 + 방향 + 길 넓이 + 진입 순서", ["my_progress", "other_direction", "my_road", "my_entry"]),
            ("전부 (+ 신호)", QIDS),
            ("(참고) 내 차 A/B를 정답으로", ["oracle"]),
        ], noise=args.noise)
        return
    ans = dict(a.split("=", 1) for a in args.answers)
    print(json.dumps({"options": side_options(args.type), "profile": profile(args.type),
                      "result": resolve_side(args.type, ans)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
