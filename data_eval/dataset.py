"""
M1 데이터·평가 - 공통 데이터 로더 (dataset.py)

모든 모듈(M2 영상 모델, B1·B3·B4 베이스라인, M3 등)이 같은 방식으로 데이터를 읽기 위한 코드.
계획서 6.1 '공정한 비교 조건: 같은 데이터 분할과 같은 전처리'를 지키는 장치다.

들어 있는 것
  1. LabelSpace      : 유형·요소·시점 번호 매기기(학습 세트 기준으로 고정), 유효 조합 표, 과실비율 표
  2. ClipDataset     : 분할 이름을 넣으면 (프레임, 라벨 묶음)을 돌려주는 데이터셋 (PyTorch DataLoader에 그대로 사용)
  3. write_predictions : 모델 확률 → PREDICTION_FORMAT.md 형식 CSV (evaluate.py로 바로 채점)

torch 없이도 import 된다 (데이터셋은 numpy 배열을 돌려주고, DataLoader가 자동으로 텐서로 바꿔 준다).

------------------------------------------------------------------
빠른 사용 예 (M2)

    from torch.utils.data import DataLoader
    from dataset import LabelSpace, ClipDataset, write_predictions

    ls = LabelSpace.load()                                   # label_space.json (모두 같은 파일 사용)
    train = ClipDataset("train", ls, train_aug=True)         # 학습: 밝기·대비 증강 (좌우 반전 없음)
    dev = ClipDataset("dev", ls)
    loader = DataLoader(train, batch_size=4, shuffle=True, num_workers=4)

    for batch in loader:
        x = batch["pixel_values"]          # (B, 16, 3, 224, 224) float32  ← VideoMAE 입력 모양
        y_type = batch["type"]             # (B,)  유형 번호 0~96 (학습에 없던 유형은 -100)
        y_place, y_feature = batch["place"], batch["feature"]
        y_a, y_b = batch["a_progress"], batch["b_progress"]
        y_pov = batch["pov"]               # 0 = 1인칭, 1 = 3인칭
        rate = batch["rate_A"]             # 과실비율 A (0~100, float)
        ...

    # 조합 제한 디코딩: 유효 조합 116개 x 요소 번호 표
    combos = ls.combo_index()              # numpy (116, 4): [place, feature, a, b] 번호
    combo_type = ls.combo_type_index()     # numpy (116,): 각 조합의 유형 번호

    # 예측 저장 → evaluate.py 채점
    write_predictions("predictions/proposed_dev_seed1.csv", names, type_probs, ls)

------------------------------------------------------------------
명령어
    python dataset.py --build      # label_space.json 만들기 (분할 v1 기준, 이미 만들어 둠)
    python dataset.py --check dev  # 개발 세트 몇 개를 읽어 모양·값 확인
"""
import argparse, collections, csv, json, os, random

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ELEMENTS = ("place", "feature", "a_progress", "b_progress")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)   # VideoMAE 기본 정규화 (ImageNet)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SPLIT_VERSION = "v2"   # 학습·개발·테스트 분할. v2 = 중복 영상 정리. 유형 번호표(label_space.json)는 v1 기준 그대로 쓴다
IGNORE = -100   # 정답이 없거나 학습에 없던 값 (PyTorch CrossEntropyLoss의 ignore_index 기본값과 같음)


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- 1. 라벨 공간
class LabelSpace:
    """유형·요소·시점의 번호(인덱스)를 학습 세트 기준으로 고정한다. 모든 모듈이 같은 파일을 쓴다."""

    def __init__(self, d):
        self.d = d
        self.types = d["types"]                                   # 인덱스 → 유형 번호
        self.elements = d["elements"]                             # 요소 이름 → [값, ...]
        self.combos = [tuple(c) for c in d["combos"]]             # 유효 조합 (값)
        self.combo_types = d["combo_types"]                       # 조합 → 유형 번호
        self.rate_A = {int(k): v for k, v in d["rate_A"].items()} # 유형 번호 → 기본과실 A
        self.type_idx = {t: i for i, t in enumerate(self.types)}
        self.elem_idx = {e: {v: i for i, v in enumerate(vals)} for e, vals in self.elements.items()}

    # 만들기 / 읽기
    @classmethod
    def build(cls, labels_path=None, splits_dir=None, type_table=None):
        labels = {r["video_name"]: r for r in read_csv(labels_path or os.path.join(HERE, "labels.csv"))}
        # 번호표는 v1 학습 세트 기준으로 고정 (v2에서 바꾸면 모든 모델의 유형 번호가 어긋남)
        train = [labels[r["video_name"]] for r in read_csv(os.path.join(splits_dir or os.path.join(HERE, "splits", "v1"), "train.csv"))]
        table = {int(r["type"]): int(r["rate_A"]) for r in read_csv(type_table or os.path.join(HERE, "type_table.csv"))}
        types = sorted({int(r["type"]) for r in train})
        elements = {e: sorted({int(r[e]) for r in train}) for e in ELEMENTS}
        c2t = collections.defaultdict(collections.Counter)
        for r in train:
            c2t[tuple(int(r[e]) for e in ELEMENTS)][int(r["type"])] += 1
        combos = sorted(c2t)
        return cls({
            "source": "splits/v1 train",
            "types": types, "elements": elements,
            "combos": [list(c) for c in combos],
            "combo_types": [c2t[c].most_common(1)[0][0] for c in combos],
            "rate_A": {str(t): table[t] for t in types},
            "pov": [1, 3],
        })

    @classmethod
    def load(cls, path=None):
        with open(path or os.path.join(HERE, "label_space.json"), encoding="utf-8") as f:
            return cls(json.load(f))

    def save(self, path=None):
        with open(path or os.path.join(HERE, "label_space.json"), "w", encoding="utf-8") as f:
            json.dump(self.d, f, ensure_ascii=False, indent=1)

    # 크기
    @property
    def n_types(self):
        return len(self.types)

    def n_values(self, element):
        return len(self.elements[element])

    # 인코딩 (값 → 인덱스, 없으면 IGNORE)
    def encode_type(self, t):
        return self.type_idx.get(int(t), IGNORE)

    def encode_element(self, element, v):
        return self.elem_idx[element].get(int(v), IGNORE)

    # 조합 제한 디코딩용 표
    def combo_index(self):
        """(조합 수, 4) 배열: 각 유효 조합의 [place, feature, a, b] 인덱스"""
        return np.array([[self.elem_idx[e][v] for e, v in zip(ELEMENTS, c)] for c in self.combos], dtype=np.int64)

    def combo_type_index(self):
        """(조합 수,) 배열: 각 유효 조합의 유형 인덱스"""
        return np.array([self.type_idx[t] for t in self.combo_types], dtype=np.int64)

    def rate_by_type_index(self):
        """(유형 수,) 배열: 유형 인덱스 → 기본과실 A"""
        return np.array([self.rate_A[t] for t in self.types], dtype=np.float32)


# ---------------------------------------------------------------- 2. 데이터셋
class ClipDataset:
    """
    split        : "train" / "dev" / "test"
    resize       : "squash"(기본, 화면 전체를 224x224로 늘림) / "pad"(비율 유지, 위아래 검은 띠) / "center"(가운데 자르기)
                   블랙박스는 옆에서 오는 차량이 중요해서 기본값은 자르지 않는 squash
    num_frames   : 16(기본). 8 등으로 줄이면 16장 중 고르게 뽑음
    train_aug    : 밝기·대비 증강 (영상 전체에 같은 값). 좌우 반전은 진행 방향이 뒤집혀서 하지 않음
    with_situation : situation_labels.csv의 신호 색·진입 순서 정답도 함께 (M3용)
    """

    SIGNALS = ["green", "green_left", "yellow", "red", "no_signal"]
    ENTRY = ["me", "other"]

    def __init__(self, split, label_space=None, frames_dir=None, labels_path=None, splits_dir=None,
                 size=224, num_frames=16, resize="squash", train_aug=False, with_situation=False, limit=0, seed=0):
        self.ls = label_space or LabelSpace.load()
        self.frames_dir = frames_dir or os.path.join(HERE, "frames")
        labels = {r["video_name"]: r for r in read_csv(labels_path or os.path.join(HERE, "labels.csv"))}
        names = [r["video_name"] for r in read_csv(os.path.join(splits_dir or os.path.join(HERE, "splits", SPLIT_VERSION), f"{split}.csv"))]
        if limit:
            names = random.Random(seed).sample(names, min(limit, len(names)))
        self.rows = [labels[n] for n in names]
        self.split, self.size, self.num_frames, self.resize, self.train_aug = split, size, num_frames, resize, train_aug
        self.frame_ids = np.linspace(0, 15, num_frames).round().astype(int).tolist() if num_frames != 16 else list(range(16))
        self.situation = {}
        if with_situation:
            for r in read_csv(os.path.join(HERE, "situation_labels.csv")):
                self.situation[r["video_name"]] = r
        self._rng = random.Random(seed)

    def __len__(self):
        return len(self.rows)

    @property
    def video_names(self):
        return [r["video_name"] for r in self.rows]

    def _load_frame(self, path):
        from PIL import Image
        im = Image.open(path).convert("RGB")
        s = self.size
        if self.resize == "squash":
            im = im.resize((s, s), Image.BILINEAR)
        elif self.resize == "pad":
            w, h = im.size
            scale = s / max(w, h)
            im2 = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR)
            canvas = Image.new("RGB", (s, s))
            canvas.paste(im2, ((s - im2.size[0]) // 2, (s - im2.size[1]) // 2))
            im = canvas
        elif self.resize == "center":
            w, h = im.size
            scale = s / min(w, h)
            im = im.resize((max(s, round(w * scale)), max(s, round(h * scale))), Image.BILINEAR)
            w, h = im.size
            im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
        else:
            raise ValueError(f"resize: {self.resize}")
        return np.asarray(im, dtype=np.float32) / 255.0

    def __getitem__(self, i):
        r = self.rows[i]
        vdir = os.path.join(self.frames_dir, r["video_name"])
        x = np.stack([self._load_frame(os.path.join(vdir, f"{k:02d}.jpg")) for k in self.frame_ids])  # (T,H,W,3)
        if self.train_aug:
            c = 1.0 + (self._rng.random() - 0.5) * 0.4     # 대비 0.8~1.2
            b = (self._rng.random() - 0.5) * 0.2           # 밝기 -0.1~0.1
            m = x.mean()
            x = np.clip((x - m) * c + m + b, 0, 1)
        x = ((x - MEAN) / STD).transpose(0, 3, 1, 2).astype(np.float32)                              # (T,3,H,W)
        out = {
            "pixel_values": x,
            "video_name": r["video_name"],
            "type": self.ls.encode_type(r["type"]),
            "place": self.ls.encode_element("place", r["place"]),
            "feature": self.ls.encode_element("feature", r["feature"]),
            "a_progress": self.ls.encode_element("a_progress", r["a_progress"]),
            "b_progress": self.ls.encode_element("b_progress", r["b_progress"]),
            "pov": 0 if r["pov"] == "1" else 1,
            "rate_A": np.float32(r["rate_A"]),
        }
        if self.situation:
            s = self.situation.get(r["video_name"], {})
            sig, ent = s.get("my_signal_entry", ""), s.get("first_entry_me", "")
            out["my_signal"] = self.SIGNALS.index(sig) if sig in self.SIGNALS else IGNORE
            out["first_entry"] = self.ENTRY.index(ent) if ent in self.ENTRY else IGNORE
        return out

    def class_weights(self, field="type", power=0.5):
        """희소 유형 보정용 가중치 (빈도^-power, 평균 1). 학습 세트에서만 쓴다."""
        n = self.ls.n_types if field == "type" else self.ls.n_values(field)
        cnt = np.zeros(n)
        for r in self.rows:
            k = self.ls.encode_type(r["type"]) if field == "type" else self.ls.encode_element(field, r[field])
            if k != IGNORE:
                cnt[k] += 1
        w = np.where(cnt > 0, np.maximum(cnt, 1) ** (-power), 0.0)
        return (w / w[cnt > 0].mean()).astype(np.float32)


# ---------------------------------------------------------------- 3. 예측 저장
def write_predictions(path, video_names, type_probs, label_space=None, rate_pred=None, element_preds=None):
    """
    type_probs    : (N, 유형 수) 확률 (softmax 후). None이면 유형 열을 비움 (B1처럼 과실만 예측할 때)
    rate_pred     : (N,) 과실비율 A 예측. None이면 evaluate.py가 1위 유형의 기본과실을 씀
    element_preds : {"place": (N,), "feature": ..., "a_progress": ..., "b_progress": ...} 요소 인덱스 (B3처럼 요소를 따로 예측할 때)
    """
    ls = label_space or LabelSpace.load()
    n = len(video_names)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cols = ["video_name", "top1_type", "top1_prob", "top2_type", "top2_prob", "top3_type", "top3_prob", "pred_rate_A"]
    if element_preds is not None:
        cols += ["pred_place", "pred_feature", "pred_a", "pred_b"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in range(n):
            row = [video_names[i]]
            if type_probs is not None:
                p = np.asarray(type_probs[i], dtype=np.float64)
                top = np.argsort(-p)[:3]
                for j in top:
                    row += [ls.types[j], round(float(p[j]), 6)]
                row += [""] * (6 - 2 * len(top))
            else:
                row += [""] * 6
            row.append("" if rate_pred is None else round(float(rate_pred[i]), 3))
            if element_preds is not None:
                row += [ls.elements[e][int(element_preds[e][i])] for e in ELEMENTS]
            w.writerow(row)
    return path


# ---------------------------------------------------------------- 명령어
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="label_space.json 만들기")
    ap.add_argument("--check", default="", help="이 분할에서 몇 개 읽어 보기 (train/dev/test)")
    ap.add_argument("--frames", default=None)
    args = ap.parse_args()
    if args.build:
        ls = LabelSpace.build()
        ls.save()
        print(f"label_space.json 저장: 유형 {ls.n_types}개, 조합 {len(ls.combos)}개, "
              + ", ".join(f"{e} {ls.n_values(e)}개" for e in ELEMENTS))
    if args.check:
        ls = LabelSpace.load()
        ds = ClipDataset(args.check, ls, frames_dir=args.frames, with_situation=True, limit=4)
        for k in range(len(ds)):
            o = ds[k]
            print(o["video_name"], o["pixel_values"].shape, o["pixel_values"].dtype,
                  {k2: o[k2] for k2 in o if k2 not in ("pixel_values", "video_name")})


if __name__ == "__main__":
    main()
