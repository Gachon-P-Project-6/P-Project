"""예측 CSV와 함께 저장된 NPZ에서 모든 유형의 확률을 CSV로 추출합니다.

프로젝트 루트에서 실행:
    python m2_videomae/export_all_types.py m2_videomae/predictions/m2_ep20_dev_seed1.csv

CSV에는 Top-3 확률만 있으므로 같은 이름의 NPZ가 필요합니다.
NPZ 경로를 직접 지정할 수도 있습니다. 기존 출력 파일은 덮어쓰지 않습니다.
"""

import argparse
import csv
from pathlib import Path

import numpy as np


def export_all_types(source, output=None):
    source = Path(source)
    if source.suffix.lower() not in {".csv", ".npz"}:
        raise ValueError("입력은 예측 CSV 또는 NPZ 파일이어야 합니다.")
    npz_path = source.with_suffix(".npz")
    output = Path(output) if output else source.with_name(source.stem + "_all_types.csv")
    with np.load(npz_path, allow_pickle=False) as arrays:
        names = arrays["video_names"]
        classes = arrays["type_classes"]
        probs = arrays["type_probs"]
        if names.ndim != 1 or not len(names) or len(set(names.tolist())) != len(names):
            raise ValueError("영상 이름은 비어 있지 않은 중복 없는 1차원 배열이어야 합니다.")
        if classes.ndim != 1 or not len(classes) or not np.issubdtype(classes.dtype, np.integer):
            raise ValueError("유형 코드는 비어 있지 않은 정수 배열이어야 합니다.")
        if len(set(classes.tolist())) != len(classes):
            raise ValueError("유형 코드가 중복되었습니다.")
        if probs.shape != (len(names), len(classes)):
            raise ValueError("영상 수, 유형 수와 확률 배열 크기가 일치하지 않습니다.")
        if (not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1))
                or not np.allclose(probs.sum(axis=1), 1, atol=1e-5)):
            raise ValueError("유형 확률이 유효하지 않습니다.")
        if source.suffix.lower() == ".csv":
            with source.open(newline="", encoding="utf-8-sig") as file:
                csv_names = [row["video_name"] for row in csv.DictReader(file)]
            if csv_names != names.tolist():
                raise ValueError("CSV와 NPZ의 영상 이름 또는 순서가 일치하지 않습니다.")
        with output.open("x", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file)
            writer.writerow(["video_name", *[f"type_{code}" for code in classes]])
            for name, row in zip(names, probs):
                writer.writerow([name, *[format(float(value), ".9g") for value in row]])
    return output, len(names), len(classes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="예측 CSV 또는 NPZ 경로")
    parser.add_argument("--output", help="출력 CSV 경로 (기본: 입력 이름_all_types.csv)")
    args = parser.parse_args()
    try:
        path, videos, types = export_all_types(args.source, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"변환 실패: {error}\n")
    print(f"저장 완료: {path} (영상 {videos}개, 유형 {types}개)")


if __name__ == "__main__":
    main()
