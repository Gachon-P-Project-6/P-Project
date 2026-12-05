"""
M1 데이터·평가 - 신호 색·진입 순서 추출 채점 (evaluate_situation.py)

상황 추출(M3)이 낸 예측을 situation_labels.csv의 자동 정답으로 채점한다 (계획서 6.1 목표 2).
  - 1인칭 영상의 '내 차 신호 색'(교차로 진입 시) 정확도   목표 80% 이상
  - 1인칭 영상의 '진입 순서'(내가 먼저 / 상대가 먼저) 정확도  목표 70% 이상
  - 비교 기준: 학습 세트의 최빈값을 모든 영상에 찍었을 때의 정확도

정답이 없는 영상(설명에 신호·진입 표시가 없는 유형)은 채점에서 뺀다.
M3가 'unknown'(신호등이 안 보임 등)으로 낸 영상은 오답이 아니라 '판단 보류'로 따로 센다.

예측 파일 형식 (CSV, UTF-8):
    video_name, my_signal, first_entry
    my_signal   : green / green_left / yellow / red / no_signal / unknown
    first_entry : me / other / unknown
    (두 열 중 하나만 있어도 된다)

정답 두 가지 (--gold):
    auto  (기본): situation_labels.csv 자동 정답 (1인칭 영상 전체, '내 차' = 과실 적은 쪽 규칙)
    human       : manual_review/human_labels.csv 사람이 영상을 보고 표시한 정답 (dev 60, test 100건)
                  자동 정답의 '내 차' 규칙이 완벽하지 않으므로(사람과 약 82% 일치) 최종 보고에는 둘 다 쓴다.

사용법:
    python evaluate_situation.py --pred predictions/situation_m3_dev.csv --split dev
    python evaluate_situation.py --pred predictions/situation_m3_test.csv --split test --gold human
"""
import argparse, collections, csv, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = [("my_signal", "my_signal_entry", "내 차 신호 색", 0.80), ("first_entry", "first_entry_me", "진입 순서", 0.70)]


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="", help="없으면 기준값(학습 최빈값)만 계산")
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--gt", default=os.path.join(HERE, "situation_labels.csv"))
    ap.add_argument("--gold", default="auto", choices=["auto", "human"])
    ap.add_argument("--human", default=os.path.join(HERE, "manual_review", "human_labels.csv"))
    args = ap.parse_args()

    gt = read_csv(args.gt)
    train = [r for r in gt if r["split"] == "train" and r["pov"] == "1"]
    if args.gold == "human":
        # 수작업 검토 영상은 분할 v1 기준으로 뽑았으므로, 지금 분할(gt의 split 열)에서 이 세트에 있는 영상만 쓴다.
        cur = {r["video_name"]: r["split"] for r in gt}
        hum = read_csv(args.human)
        ev = [{"video_name": r["video_name"],
               "my_signal_entry": "" if r["my_signal"] == "unknown" else r["my_signal"],
               "first_entry_me": "" if r["first_entry"] == "unknown" else r["first_entry"]}
              for r in hum if cur.get(r["video_name"]) == args.split]
        print(f"(정답: 사람 표시 {len(ev)}건 - 지금 분할의 {args.split}에 있는 영상만. "
              f"'안 보임'·'판단 불가'로 표시한 항목은 뺌. '신호등 없음'은 예측이 no_signal이나 unknown이면 맞음)")
    else:
        ev = [r for r in gt if r["split"] == args.split and r["pov"] == "1"]
    preds = {r["video_name"]: r for r in read_csv(args.pred)} if args.pred else {}

    print(f"=== {args.split} 1인칭 {len(ev)}건 ===")
    for pcol, gcol, label, target in TASKS:
        rows = [r for r in ev if r[gcol]]
        if not rows:
            continue
        mode = collections.Counter(r[gcol] for r in train if r[gcol]).most_common(1)[0][0]
        base = sum(r[gcol] == mode for r in rows) / len(rows)
        print(f"\n[{label}] 정답 있는 영상 {len(rows)}건, 정답 분포 {dict(collections.Counter(r[gcol] for r in rows))}")
        print(f"  기준(학습 최빈값 '{mode}' 찍기): {100 * base:.1f}%")
        if not preds or pcol not in next(iter(preds.values())):
            continue
        missing = [r["video_name"] for r in rows if r["video_name"] not in preds]
        if missing:
            sys.exit(f"예측에 영상 {len(missing)}개가 없습니다. 예: {missing[:3]}")
        def ok(r):
            pv = preds[r["video_name"]][pcol] or "unknown"
            # 신호등이 없는 교차로는 '신호 없음'이나 '보류'가 맞는 답이다
            return pv == r[gcol] or (r[gcol] == "no_signal" and pv == "unknown")
        answered = [r for r in rows if preds[r["video_name"]][pcol] not in ("", "unknown") or ok(r)]
        correct = sum(ok(r) for r in answered)
        print(f"  예측 정확도 (전체 {len(rows)}건 기준, 보류=오답): {100 * correct / len(rows):.1f}%  (목표 {100 * target:.0f}%)")
        if answered:
            print(f"  답한 영상만 정확도: {100 * correct / len(answered):.1f}%  (답한 비율 {100 * len(answered) / len(rows):.1f}%)")
        conf = collections.Counter((r[gcol], preds[r["video_name"]][pcol] or "unknown") for r in rows)
        print("  혼동표 (정답 → 예측: 건수):", dict(sorted(conf.items())))


if __name__ == "__main__":
    main()
