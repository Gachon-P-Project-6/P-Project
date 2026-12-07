"""
M3 상황 추출 - M1 채점용 예측 파일 만들기 (export_preds.py)

out/situation_{split}.jsonl → data_eval/evaluate_situation.py가 읽는 CSV
    video_name, my_signal, first_entry
    my_signal   : green / green_left / red / yellow / unknown
    first_entry : me / other / unknown
M1 정답의 진입 순서는 (선진입)/(후진입) 유형만 있어서 '동시'가 없다.
그래서 진입 순서는 first와 later 확률만 비교해 me / other로 낸다. 근거가 없거나 3인칭이면 unknown.

사용법 (P-Project 폴더에서, train_attrs.py를 돌린 뒤):
    python situation/export_preds.py --split dev
    python data_eval/evaluate_situation.py --pred situation/out/situation_m3_dev.csv --split dev
결과:
    situation/out/situation_m3_{split}.csv   (드라이브 predictions 폴더에 올리는 파일)
"""
import argparse, csv, json, os

import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    ap.add_argument("--allow-test", action="store_true")
    args = ap.parse_args()
    C.guard_split(args.split, args.allow_test)

    src = os.path.join(C.HERE, "out", f"situation_{args.split}.jsonl")
    dst = os.path.join(C.HERE, "out", f"situation_m3_{args.split}.csv")
    n = 0
    with open(src, encoding="utf-8") as f, open(dst, "w", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo)
        w.writerow(["video_name", "my_signal", "first_entry"])
        for line in f:
            r = json.loads(line)
            sig, ent = r["attributes"]["my_signal"], r["attributes"]["my_entry"]
            my_signal = "unknown" if sig["unknown"] else max(sig["probs"], key=sig["probs"].get)
            p = ent["probs"]
            first_entry = "unknown" if ent["unknown"] else ("me" if p["first"] >= p["later"] else "other")
            w.writerow([r["video_name"], my_signal, first_entry])
            n += 1
    print(f"영상 {n}개 → {dst}")


if __name__ == "__main__":
    main()
