"""
M3 상황 추출 - 저장된 모델로 한 세트 예측 (predict_split.py, 테스트 세트용)

학습 세트·개발 세트는 train_attrs.py 등이 학습과 함께 출력을 만든다. 테스트 세트는 설정을 고정한 뒤 한 번만 평가하므로
다시 학습하지 않고, models/에 저장된 모델(상대 차 고르기, 시점, 속성 4개, 촬영 차량)로만 예측한다. infer.py와 같은 코드다.

순서 (P-Project 폴더에서, 설정을 고정한 뒤):
    python situation/detect.py --split test --allow-test --weights situation/runs/F1/weights/best.pt --fold-of-model F1
    python situation/flow.py --det situation/det/test_F1.jsonl
    python situation/predict_split.py --split test --allow-test --m2-npz <M2 m2_ep20_test_seed2.npz>   (시점은 M2 시점 헤드)
    python situation/export_preds.py --split test --allow-test
    python data_eval/evaluate_situation.py --pred situation/out/situation_m3_test.csv --split test             (자동 정답)
    python data_eval/evaluate_situation.py --pred situation/out/situation_m3_test.csv --split test --gold human (사람 정답)
결과:
    situation/out/situation_<split>.jsonl, ego_<split>.csv (video_name, p_A)
"""
import argparse, csv, json, os, sys, time

import numpy as np

import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--det", nargs="+", default=None,
                    help="기본: 테스트는 det/test_F1.jsonl, 개발은 학습·개발 탐지 파일 3개 (v2 개발 영상은 v1 학습 탐지 파일에도 있음)")
    ap.add_argument("--flow", default=os.path.join(C.HERE, "flow.jsonl"))
    ap.add_argument("--out", default=os.path.join(C.HERE, "out"))
    ap.add_argument("--suffix", default="", help="출력 이름 뒤에 붙일 말 (개발 세트 확인용, 예: _check)")
    ap.add_argument("--m2-npz", default="", help="M2 예측 NPZ (video_names, pov_probs). 주면 시점은 M2 시점 헤드로 정한다")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    C.guard_split(args.split, args.allow_test)
    from infer import SituationModel

    det_paths = args.det or ([os.path.join(C.HERE, "det", "test_F1.jsonl")] if args.split == "test" else
                             [os.path.join(C.HERE, "det", f) for f in ("train_F1_F2.jsonl", "train_F2_F1.jsonl", "dev_F1.jsonl")])
    splits = C.load_splits()
    flows = {}
    with open(args.flow, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            flows[r["video_name"]] = r["flow"]
    m = SituationModel()
    m2_pov = {}
    if args.m2_npz:
        z = np.load(args.m2_npz, allow_pickle=False)
        cls = [str(c) for c in z["pov_classes"]]
        m2_pov = {str(v): dict(zip(cls, map(float, p))) for v, p in zip(z["video_names"], z["pov_probs"])}
        tcls = [str(c) for c in z["type_classes"]]
        m2_type = {str(v): dict(zip(tcls, map(float, p))) for v, p in zip(z["video_names"], z["type_probs"])}
        print(f"M2 시점 헤드 {len(m2_pov)}개 영상 ({os.path.basename(args.m2_npz)})")
    os.makedirs(args.out, exist_ok=True)
    sit_path = os.path.join(args.out, f"situation_{args.split}{args.suffix}.jsonl")
    ego_path = os.path.join(args.out, f"ego_{args.split}{args.suffix}.csv")
    tag = os.path.splitext(os.path.basename(args.m2_npz))[0] if args.m2_npz else ""
    exp_path = os.path.join(args.out, f"explain_{tag}_{args.split}{args.suffix}.jsonl") if tag else None
    fx = open(exp_path, "w", encoding="utf-8") if exp_path else None
    n = miss = 0
    t0 = time.time()
    def dets():
        for path in det_paths:
            with open(path, encoding="utf-8") as fd:
                for line in fd:
                    yield json.loads(line)

    with open(sit_path, "w", encoding="utf-8") as fs, open(ego_path, "w", newline="", encoding="utf-8") as fe:
        we = csv.writer(fe)
        we.writerow(["video_name", "p_A"])
        for det in dets():
            name = det["video_name"]
            if splits.get(name) != args.split:
                continue
            if name not in flows:
                miss += 1
            if m2_pov and name not in m2_pov:
                raise SystemExit(f"M2 NPZ에 {name}이 없습니다.")
            s = m.from_det(det, flows.get(name, []), m2_pov.get(name))
            we.writerow([name, round(s.pop("_p_A"), 4)])
            fs.write(json.dumps(s, ensure_ascii=False) + "\n")
            if fx:   # 설명용 (M2 유형 확률 + 상황, infer.py와 같은 형식)
                fx.write(json.dumps(m.explain(s, m2_type[name]), ensure_ascii=False) + "\n")
            n += 1
    if fx:
        fx.close()
    print(f"{args.split} 영상 {n}개 ({time.time() - t0:.0f}초), 광류 없는 영상 {miss}개")
    print(f"저장: {sit_path}\n      {ego_path}" + (f"\n      {exp_path}" if exp_path else ""))


if __name__ == "__main__":
    main()
