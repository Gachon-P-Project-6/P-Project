"""B3 공통 코드: 라벨 읽기, 요소별 클래스 정의, 프레임 데이터셋"""
import csv, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # m1_데이터평가 폴더

# AI Hub 공식 모델의 4개 요소 = labels.csv의 열 이름
ELEMENTS = {
    "place": "place",            # 사고 장소
    "feature": "feature",        # 사고 장소 특징
    "a": "a_progress",           # 사고객체 A 진행 정보
    "b": "b_progress",           # 사고객체 B 진행 정보
}

N_FRAMES = 16
SIZE = 224
MEAN = (0.485, 0.456, 0.406)   # VideoMAE 기본 정규화 값 (ImageNet)
STD = (0.229, 0.224, 0.225)


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_split(split, labels_path, splits_dir):
    labels = {r["video_name"]: r for r in read_csv(labels_path)}
    names = [r["video_name"] for r in read_csv(os.path.join(splits_dir, f"{split}.csv"))]
    return [labels[n] for n in names]


def element_classes(train_rows, element):
    """학습 데이터에 나온 값만 클래스로 쓴다 (공식 방식과 동일하게 요소별 분류)"""
    col = ELEMENTS[element]
    return sorted({int(r[col]) for r in train_rows})


def make_dataset(rows, element, classes, frames_dir, train=False):
    """torch가 필요한 부분은 함수 안에서 불러온다 (combine.py는 torch 없이 돌게)"""
    import numpy as np
    import torch
    from PIL import Image

    col = ELEMENTS[element]
    idx = {c: i for i, c in enumerate(classes)}
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)

    class FrameDataset(torch.utils.data.Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, i):
            r = rows[i]
            vdir = os.path.join(frames_dir, r["video_name"])
            imgs = []
            for k in range(N_FRAMES):
                im = Image.open(os.path.join(vdir, f"{k:02d}.jpg")).convert("RGB")
                # 가로를 자르지 않고 224x224로 맞춘다 (옆에서 오는 차량이 잘리지 않게)
                im = im.resize((SIZE, SIZE), Image.BILINEAR)
                imgs.append(np.asarray(im, dtype=np.uint8))
            x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float() / 255.0  # (T, C, H, W)
            if train:
                # 밝기·대비 증강 (영상 전체에 같은 값). 좌우 반전은 방향 정보가 뒤집혀서 쓰지 않는다.
                c = 1.0 + (torch.rand(1).item() - 0.5) * 0.4     # 대비 0.8~1.2
                b = (torch.rand(1).item() - 0.5) * 0.2           # 밝기 -0.1~0.1
                m = x.mean()
                x = ((x - m) * c + m + b).clamp(0, 1)
            x = (x - mean) / std
            y = idx.get(int(r[col]), -100)  # 학습에 없던 값은 -100 (loss 계산 제외, 평가 시 오답)
            return x, y, i

    return FrameDataset()
