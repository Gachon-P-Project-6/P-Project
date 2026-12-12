"""
M1 데이터·평가 - 판단 기준표·근거 설명(RAG) 시험용 정답 묶음 만들기 (make_rag_cases.py)

통합 결과(설명용 JSON, explain_*.jsonl)와 정답을 영상마다 한 줄로 묶는다.
RAG 쪽은 input을 그대로 넣고, answer와 비교해 채점하면 된다 (evaluate_rag.py의 expected_answer 형식 포함).

정답 출처
  type, place_name, fault_percent(A/B) : labels.csv (AI Hub 라벨)
  my_side                              : ego_sides.csv (프레임 라벨에서 화면에 없는 쪽, 1인칭만)
  my_fault                             : my_side 쪽 과실 (my_side를 모르면 빈칸)
  situation_answer                     : situation_labels.csv (내 차 신호, 진입 순서, 자동 정답)
  flags                                : rate_mismatch = 라벨 과실이 기준표와 다름 (채점에서 빼는 것을 권장)

규칙: 프롬프트·검색 설정은 dev로만 고치고, test는 마지막에 한 번만 채점한다.
결과 파일은 AI Hub 라벨에서 나온 것이라 GitHub에 올리지 않고 공유 드라이브로만 주고받는다.

사용법 (data_eval 폴더에서):
    python make_rag_cases.py --split dev  --explain predictions/explain_m2_ep20_dev_seed1_all_types_dev.jsonl
    python make_rag_cases.py --split test --explain predictions/explain_m2_ep20_test_seed2_test.jsonl
결과: rag_cases/rag_cases_<split>.jsonl
"""
import argparse, csv, json, os

HERE = os.path.dirname(os.path.abspath(__file__))


def read_csv(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return {r["video_name"]: r for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--explain", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    lab = read_csv(os.path.join(HERE, "labels.csv"))
    ego = read_csv(os.path.join(HERE, "ego_sides.csv"))
    sit = read_csv(os.path.join(HERE, "situation_labels.csv"))
    out = args.out or os.path.join(HERE, "rag_cases", f"rag_cases_{args.split}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    n = top1 = top3 = mism = 0
    with open(args.explain, encoding="utf-8") as f, open(out, "w", encoding="utf-8") as fo:
        for line in f:
            if not line.strip():
                continue
            x = json.loads(line)
            v = x["video_name"]
            L = lab[v]
            ra = float(L["rate_A"])
            side = ego.get(v, {}).get("ego", "") if L["pov"] == "1" else ""
            my_fault = (ra if side == "A" else 100 - ra) if side else None
            flags = [s for s in (L.get("flags") or "").split("|") if s]
            s = sit.get(v, {})
            preds = [int(t["type"]) for t in x.get("top3", [])]
            case = {
                "video_name": v, "split": args.split,
                "input": x,
                "answer": {
                    "type": int(L["type"]), "place_name": L["place_name"], "pov": int(L["pov"]),
                    "fault_percent": {"A": ra, "B": 100 - ra},
                    "my_side": side or None, "my_fault": my_fault,
                    "type_in_top1": bool(preds) and preds[0] == int(L["type"]),
                    "type_in_top3": int(L["type"]) in preds,
                },
                "situation_answer": {"my_signal": s.get("my_signal_entry") or None,
                                     "first_entry": s.get("first_entry_me") or None},
                "flags": flags,
            }
            fo.write(json.dumps(case, ensure_ascii=False) + "\n")
            n += 1
            top1 += case["answer"]["type_in_top1"]
            top3 += case["answer"]["type_in_top3"]
            mism += "rate_mismatch" in flags
    print(f"{args.split}: {n}건 → {out}")
    print(f"  입력 1위 유형이 정답인 영상 {top1}건, 상위 3개 안에 정답 {top3}건, 라벨 과실 불일치 {mism}건")


if __name__ == "__main__":
    main()
