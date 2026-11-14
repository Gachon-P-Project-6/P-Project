"""Decode saved six-head NPZ predictions without retraining.

Scores are normalized ranking scores, not calibrated correctness probabilities.
Lambda and all other settings must be chosen on dev, never test.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_eval.dataset import ELEMENTS, LabelSpace, write_predictions


def decode(probabilities, label_space, weight):
    """Return normalized type scores and each type's best valid combination."""
    if not np.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("type weight must be between 0 and 1")
    ls = label_space
    combos, combo_types = ls.combo_index(), ls.combo_type_index()
    n = len(probabilities["type"])
    for task in (*ELEMENTS, "type"):
        p = np.asarray(probabilities[task], dtype=np.float64)
        expected = ls.n_types if task == "type" else ls.n_values(task)
        if p.shape != (n, expected) or not np.isfinite(p).all():
            raise ValueError(f"Invalid shape or nonfinite values: {task}")
        if np.any((p < 0) | (p > 1)) or not np.allclose(p.sum(axis=1), 1, atol=1e-5):
            raise ValueError(f"Invalid probabilities: {task}")
    element_score = sum(
        np.log(np.maximum(probabilities[e][:, combos[:, j]], 1e-30))
        for j, e in enumerate(ELEMENTS)
    ) / len(ELEMENTS)
    scores = weight * np.log(np.maximum(probabilities["type"][:, combo_types], 1e-30))
    scores += (1 - weight) * element_score
    type_scores = np.full((n, ls.n_types), -np.inf)
    best_combos = np.empty((n, ls.n_types), dtype=np.int64)
    for t in range(ls.n_types):
        candidates = np.flatnonzero(combo_types == t)
        if not len(candidates):
            raise ValueError(f"No valid combination for type {ls.types[t]}")
        # At weight=1 elements only break ties between combinations of the same type.
        local = element_score[:, candidates] if weight == 1 else scores[:, candidates]
        selected = candidates[np.argmax(local, axis=1)]
        best_combos[:, t] = selected
        type_scores[:, t] = scores[np.arange(n), selected]
    normalized = np.exp(type_scores - type_scores.max(axis=1, keepdims=True))
    normalized /= normalized.sum(axis=1, keepdims=True)
    return normalized, best_combos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--label-space", type=Path)
    parser.add_argument("--type-weight", type=float, required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    outputs = [args.output, args.output.with_suffix(".npz"), args.output.with_suffix(".json")]
    if args.output.suffix.lower() != ".csv" or any(p.exists() for p in outputs):
        parser.error("Use a new .csv output path; existing outputs are never overwritten")
    ls = LabelSpace.load(str(args.label_space) if args.label_space else None)
    with np.load(args.input, allow_pickle=False) as bundle:
        probabilities = {}
        for task in (*ELEMENTS, "type"):
            expected = ls.types if task == "type" else ls.elements[task]
            if not np.array_equal(bundle[f"{task}_classes"], expected):
                raise ValueError(f"Class ordering mismatch: {task}")
            probabilities[task] = bundle[f"{task}_probs"].astype(np.float64)
        names = bundle["video_names"].astype(str)
    if not len(names) or len(set(names)) != len(names) or len(names) != len(probabilities["type"]):
        raise ValueError("Expected nonempty unique names matching prediction rows")
    normalized, best = decode(probabilities, ls, args.type_weight)
    top = np.argmax(normalized, axis=1)
    selected = ls.combo_index()[best[np.arange(len(names)), top]]
    write_predictions(str(args.output), names, normalized, ls,
                      element_preds={e: selected[:, j] for j, e in enumerate(ELEMENTS)})
    np.savez_compressed(outputs[1], video_names=names, type_scores=normalized,
                        type_classes=np.asarray(ls.types), selected_combo_indices=selected)
    metadata = {
        "input": str(args.input.resolve()), "type_weight": args.type_weight,
        "formula": "lambda*log(p_type)+(1-lambda)*mean(log(p_elements))",
        "type_aggregation": "max_over_valid_combinations",
        "score_semantics": "softmax_over_type_scores_not_calibrated",
        "combo_decoding": True, "m3_correction": False,
        "confidence_calibrated": False, "label_space": ls.d,
    }
    outputs[2].write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(names)} predictions: {args.output}")


if __name__ == "__main__":
    main()
