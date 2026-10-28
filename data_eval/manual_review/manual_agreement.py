"""
M1 데이터·평가 - 수작업 정답 일치도 계산 (manual_agreement.py)

두 평가자가 채운 평가자1.xlsx, 평가자2.xlsx를 읽어
  1) 평가자끼리 일치도: 일치율, Cohen's kappa (우연히 맞는 부분을 뺀 일치도)
  2) 자동 정답이 맞는지: 두 사람이 같은 답을 낸 영상(합의 정답)에서 자동 정답과 같은 비율
  3) 의견이 갈린 영상 목록: 두 사람이 다시 보고 합의할 목록
을 계산한다. 결과는 최종보고서 6장 '정답이 없는 부분'에 쓴다.

사용법:
    python manual_review/manual_agreement.py
결과:
    manual_review/agreement_report.md, manual_review/disagreements.csv
"""
import argparse, collections, csv, os

from openpyxl import load_workbook

HERE = os.path.dirname(os.path.abspath(__file__))
SIG = {"녹색": "green", "녹색 좌회전": "green_left", "황색": "yellow", "적색": "red",
       "신호등 없음": "no_light", "안 보임": "not_visible"}
ENT = {"내가 먼저": "me", "상대가 먼저": "other", "판단 불가": "unknown"}


def load(path):
    ws = load_workbook(path, data_only=True)["표시"]
    out = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] is None:
            continue
        out[int(row[0])] = {"split": row[1], "sig": SIG.get((row[3] or "").strip(), ""),
                            "ent": ENT.get((row[4] or "").strip(), "")}
    return out


def kappa(pairs):
    n = len(pairs)
    if n == 0:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = collections.Counter(a for a, _ in pairs), collections.Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r1", default=os.path.join(HERE, "평가자1.xlsx"))
    ap.add_argument("--r2", default=os.path.join(HERE, "평가자2.xlsx"))
    ap.add_argument("--key", default=os.path.join(HERE, "answer_key.csv"))
    args = ap.parse_args()

    r1, r2 = load(args.r1), load(args.r2)
    with open(args.key, encoding="utf-8-sig", newline="") as f:
        key = {int(r["no"]): r for r in csv.DictReader(f)}

    lines = ["# 수작업 정답 일치도", ""]
    dis = []
    for field, auto_col, label in (("sig", "auto_my_signal", "내 차 신호"), ("ent", "auto_first_entry", "진입 순서")):
        lines += [f"## {label}", "", "| 세트 | 두 사람 모두 표시 | 평가자 일치율 | Cohen's kappa | 합의된 영상 | 자동 정답과 일치 |",
                  "|---|---|---|---|---|---|"]
        for split in ("dev", "test", None):
            nos = [n for n in key if split is None or key[n]["split"] == split]
            both = [n for n in nos if r1.get(n, {}).get(field) and r2.get(n, {}).get(field)]
            pairs = [(r1[n][field], r2[n][field]) for n in both]
            agree = [n for n in both if r1[n][field] == r2[n][field]]
            # 자동 정답이 있고, 두 사람이 같은 '구체적인' 답을 낸 영상만 비교
            comp = [n for n in agree if key[n][auto_col] and r1[n][field] not in ("unknown", "not_visible")]
            auto_ok = sum(1 for n in comp if r1[n][field] == key[n][auto_col])
            k = kappa(pairs)
            lines.append(f"| {split or '전체'} | {len(both)} | "
                         f"{(100 * len(agree) / len(both)):.1f}% | " if both else f"| {split or '전체'} | 0 | - | ")
            lines[-1] += (f"{k:.2f} | " if k is not None else "- | ") + f"{len(comp)} | " + \
                         (f"{100 * auto_ok / len(comp):.1f}% |" if comp else "- |")
            if split is None:
                for n in both:
                    if r1[n][field] != r2[n][field]:
                        dis.append({"no": n, "split": key[n]["split"], "video_name": key[n]["video_name"], "항목": label,
                                    "평가자1": r1[n][field], "평가자2": r2[n][field], "자동 정답": key[n][auto_col]})
                for n in comp:
                    if r1[n][field] != key[n][auto_col]:
                        dis.append({"no": n, "split": key[n]["split"], "video_name": key[n]["video_name"],
                                    "항목": f"{label}(자동 정답과 다름)", "평가자1": r1[n][field],
                                    "평가자2": r2[n][field], "자동 정답": key[n][auto_col]})
        lines.append("")
    lines += ["kappa 해석(관례): 0.8 이상 매우 높음, 0.6~0.8 높음, 0.4~0.6 보통, 0.4 미만 낮음.",
              f"의견이 갈렸거나 자동 정답과 다른 영상 {len(dis)}건 → disagreements.csv (두 사람이 다시 보고 합의)"]
    text = "\n".join(lines)
    with open(os.path.join(HERE, "agreement_report.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(os.path.join(HERE, "disagreements.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["no", "split", "video_name", "항목", "평가자1", "평가자2", "자동 정답"])
        w.writeheader()
        w.writerows(dis)
    print(text)


if __name__ == "__main__":
    main()
