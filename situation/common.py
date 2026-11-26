"""
M3 상황 추출 - 공통 함수 (common.py)

- 원천 영상 zip(TS_/VS_ 차대차 영상)과 프레임 라벨 zip(TL_/VL_ 차대차 이미지)을 풀지 않고 영상 이름으로 찾는다.
- 영상은 임시 파일로 하나씩 꺼내 읽고 바로 지운다.
- 테스트 영상은 기본으로 막는다. 설계 규칙: 테스트 영상은 2차 점검(11/22) 이후, 테스트 채점 때만 쓴다.

프레임 번호: 라벨 JSON의 sequence_frame_number는 1부터 시작한다(1~150).
mp4 프레임 번호(0부터)와의 차이는 LABEL_OFFSET으로 맞추고, check_frames.py로 확인한다.
"""
import csv, os, sys, tempfile, zipfile, zlib

for _s in (sys.stdout, sys.stderr):   # 오류 메시지의 한글도 깨지지 않게
    _s.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
DATA_EVAL = os.path.join(PROJECT, "data_eval")
DATA_ROOT = os.path.join(os.path.dirname(PROJECT), "데이터", "095.교통사고 영상 데이터", "01.데이터")

PLACES = ["T자형교차로", "사거리교차로(신호등없음)", "사거리교차로(신호등있음)", "회전교차로"]

# YOLO 클래스 9종 (AI Hub 프레임 라벨 그대로). 순서를 바꾸면 학습한 모델과 번호가 어긋난다.
CLASSES = ["vehicle", "pedestrian", "two-wheeled-vehicle", "bike",
           "traffic-light-green", "traffic-light-red", "traffic-light-etc",
           "crosswalk", "traffic-sign"]
CLASS_ALIAS = {"crosswlalk": "crosswalk"}   # 원본 라벨 오타 366개

# 사전학습(COCO) YOLO 클래스 → 우리 클래스. 횡단보도·교통표지는 COCO에 없음
COCO_TO_OURS = {0: "pedestrian", 1: "bike", 2: "vehicle", 3: "two-wheeled-vehicle",
                5: "vehicle", 7: "vehicle", 9: "traffic-light"}

LABEL_OFFSET = -1   # mp4 프레임 번호 = sequence_frame_number + LABEL_OFFSET (check_frames.py로 확인)

# 분할 버전. v2(11/7, 중복 정리)부터 특징·속성 학습과 채점에 쓴다.
# YOLO 학습 데이터와 교차 탐지(F1/F2)는 v1 학습 세트로 만들었으므로 그 단계 스크립트는 v1을 쓴다.
# v2 학습·개발 영상은 모두 v1 학습·개발 안에 있어서, 어느 영상이든 그 영상을 학습하지 않은 YOLO의 탐지 결과가 있다.
SPLIT_VERSION = "v2"


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_splits(version=SPLIT_VERSION):
    """영상 이름 → train / dev / test / excluded"""
    out = {}
    for s in ("train", "dev", "test", "excluded"):
        for r in read_csv(os.path.join(DATA_EVAL, "splits", version, f"{s}.csv")):
            out[r["video_name"]] = s
    return out


def load_folds():
    return {r["video_name"]: r["fold"] for r in read_csv(os.path.join(HERE, "folds_v1.csv"))}


def group_fold(name, k=5):
    """이름 끝 두 토큰이 같은 영상은 같은 겹 (교차 예측용)"""
    return zlib.crc32("_".join(name.split("_")[-2:]).encode()) % k


def load_labels():
    return {r["video_name"]: r for r in read_csv(os.path.join(DATA_EVAL, "labels.csv"))}


def _zips(root, prefixes, kind, place_filter=""):
    out = []
    for dirpath, _, files in os.walk(root):
        for fn in files:
            if not fn.endswith(".zip") or not fn.startswith(prefixes) or f"_차대차_{kind}_" not in fn:
                continue
            place = fn[:-4].split(f"_{kind}_", 1)[1]
            if place in PLACES and place_filter in place:
                out.append(os.path.join(dirpath, fn))
    return sorted(out)


def video_index(root=DATA_ROOT, place_filter="", prefixes=("TS_", "VS_")):
    """영상 이름 → (zip 경로, zip 안 mp4 경로)"""
    idx = {}
    for zp in _zips(root, prefixes, "영상", place_filter):
        with zipfile.ZipFile(zp) as z:
            for m in z.namelist():
                if m.lower().endswith(".mp4"):
                    idx[os.path.splitext(os.path.basename(m))[0]] = (zp, m)
    return idx


def label_index(root=DATA_ROOT, place_filter="", names=None):
    """영상 이름 → {zip 경로: [프레임 JSON 경로...]}. names를 주면 그 영상만.
    한 영상의 프레임 라벨이 TL과 VL zip에 나뉘어 있는 경우가 있어서 zip별로 모은다."""
    idx = {}
    for zp in _zips(root, ("TL_", "VL_"), "이미지", place_filter):
        with zipfile.ZipFile(zp) as z:
            for m in z.namelist():
                if not m.endswith(".json"):
                    continue
                v = m.split("/")[0]
                if names is None or v in names:
                    idx.setdefault(v, {}).setdefault(zp, []).append(m)
    return idx


def guard_split(split, allow_test=False):
    if split == "test" and not allow_test:
        raise SystemExit("테스트 영상은 2차 점검(11/22) 이후 테스트 채점 때만 씁니다. 필요하면 --allow-test를 붙이세요.")


class Video:
    """zip 안의 mp4를 임시 파일로 꺼내 읽는다. with 블록이 끝나면 임시 파일을 지운다."""

    def __init__(self, zip_path, member):
        self.zip_path, self.member, self.path = zip_path, member, None

    def __enter__(self):
        import cv2
        fd, self.path = tempfile.mkstemp(suffix=".mp4")
        with os.fdopen(fd, "wb") as f, zipfile.ZipFile(self.zip_path) as z, z.open(self.member) as src:
            while True:
                buf = src.read(1 << 20)
                if not buf:
                    break
                f.write(buf)
        cap = cv2.VideoCapture(self.path)
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        return self

    def frames(self, wanted=None, step=1):
        """(프레임 번호, BGR 이미지)를 차례로 돌려준다. wanted(집합)나 step으로 고른다."""
        import cv2
        cap = cv2.VideoCapture(self.path)
        i, last = 0, (max(wanted) if wanted else None)
        while cap.grab():
            if (wanted is not None and i in wanted) or (wanted is None and i % step == 0):
                ok, fr = cap.retrieve()
                if ok:
                    yield i, fr
            i += 1
            if last is not None and i > last:
                break
        cap.release()

    def __exit__(self, *exc):
        if self.path and os.path.exists(self.path):
            os.remove(self.path)


class VideoFile(Video):
    """zip이 아닌 일반 영상 파일 (infer.py, 데모용). Video와 같은 방식으로 프레임을 읽는다"""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        import cv2
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise ValueError(f"영상을 열 수 없습니다: {self.path}")
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        return self

    def __exit__(self, *exc):
        pass   # 사용자 파일은 지우지 않는다


def read_frame_labels(zip_members):
    """label_index()의 한 항목 {zip 경로: [JSON...]} → {sequence_frame_number: dict}. 같은 번호가 겹치면 먼저 읽은 것"""
    import json
    out = {}
    for zip_path, members in zip_members.items():
        with zipfile.ZipFile(zip_path) as z:
            for m in members:
                d = json.loads(z.read(m).decode("utf-8-sig"))
                out.setdefault(d["sequence_frame_number"], d)
    return out


def boxes_of(frame_label):
    """프레임 라벨 → [(클래스 이름, x1, y1, x2, y2)]. bbox는 [x, y, 너비, 높이]"""
    out = []
    for o in frame_label.get("objects") or []:
        c = CLASS_ALIAS.get(o.get("category", ""), o.get("category", ""))
        if c not in CLASSES or len(o.get("bbox") or []) != 4:
            continue
        x, y, w, h = o["bbox"]
        if w > 0 and h > 0:
            out.append((c, x, y, x + w, y + h))
    return out


def imwrite(path, img, quality=92):
    """한글 경로에도 저장되게 imencode + tofile 사용 (윈도우 cv2.imwrite는 한글 경로 실패)"""
    import cv2
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise IOError(f"저장 실패: {path}")
    buf.tofile(path)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0
