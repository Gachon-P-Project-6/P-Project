"""
M3 상황 추출 - 프레임 라벨에서 당사자 박스와 촬영 차량 찾기 (party.py)

프레임 라벨의 객체에는 isObjectA / isObjectB 표시가 있다. 1인칭 영상에서는 촬영 차량이 화면에 안 보이므로
화면에 박스가 있는 쪽이 상대 차, 없는 쪽이 촬영 차량(내 차)이다.
    A 박스만 있음 → 내 차 = B
    B 박스만 있음 → 내 차 = A
    둘 다 / 둘 다 없음 → 판단 안 함 (ego 빈칸)
상대 차 박스는 features.py에서 '상대 트랙 고르기' 정답으로 쓴다.

사용법 (P-Project 폴더에서):
    python situation/party.py
결과:
    situation/party.jsonl   영상 1개당 1줄 (라벨에서 나온 값이라 GitHub에 올리지 않음)
    화면 출력                시점·세트별 내 차 A/B 수 (집계만)
"""
import argparse, collections, json, os, sys, zipfile
from concurrent.futures import ProcessPoolExecutor

import common as C


def read_zip(zip_path, names):
    """zip 하나 → {영상: {seq: {"A": [xyxy...], "B": [...]}}, 라벨 W, H}"""
    out = {}
    with zipfile.ZipFile(zip_path) as z:
        for m in z.namelist():
            v = m.split("/")[0]
            if not m.endswith(".json") or v not in names:
                continue
            d = json.loads(z.read(m).decode("utf-8-sig"))
            rec = out.setdefault(v, {"wh": [d["width"], d["height"]], "seq": {}})
            boxes = rec["seq"].setdefault(d["sequence_frame_number"], {"A": [], "B": []})
            for o in d.get("objects") or []:
                if len(o.get("bbox") or []) != 4:
                    continue
                x, y, w, h = o["bbox"]
                for k in ("A", "B"):
                    if o.get(f"isObject{k}"):
                        boxes[k].append([x, y, x + w, y + h])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=C.DATA_ROOT)
    ap.add_argument("--out", default=os.path.join(C.HERE, "party.jsonl"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    splits, labels = C.load_splits(), C.load_labels()
    names = {v for v, s in splits.items() if s in ("train", "dev")}
    zips = C._zips(args.data, ("TL_", "VL_"), "이미지")
    merged = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for part in ex.map(read_zip, zips, [names] * len(zips)):
            for v, rec in part.items():
                m = merged.setdefault(v, {"wh": rec["wh"], "seq": {}})
                for s, b in rec["seq"].items():
                    m["seq"].setdefault(s, b)

    stat = collections.Counter()
    with open(args.out, "w", encoding="utf-8") as f:
        for v in sorted(merged):
            seq = merged[v]["seq"]
            na = sum(len(b["A"]) for b in seq.values())
            nb = sum(len(b["B"]) for b in seq.values())
            pov = labels[v]["pov"] if v in labels else ""
            ego = ""
            if pov == "1":
                ego = "B" if na and not nb else "A" if nb and not na else ""
            other = {"A": "B", "B": "A"}.get(ego)
            boxes = {s: b[other] for s, b in sorted(seq.items()) if other and b[other]}
            f.write(json.dumps({"video_name": v, "pov": pov, "ego": ego, "n_A": na, "n_B": nb,
                                "label_wh": merged[v]["wh"], "other_boxes": boxes}, ensure_ascii=False) + "\n")
            stat[(splits[v], pov, ego or "-")] += 1

    print(f"영상 {len(merged)}개 (라벨 zip {len(zips)}개)")
    for k in sorted(stat):
        print(f"  {k[0]:5s} {k[1]}인칭  내 차 {k[2]}: {stat[k]}")
    print(f"결과: {args.out}")


if __name__ == "__main__":
    main()
