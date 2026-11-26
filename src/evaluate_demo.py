# -*- coding: utf-8 -*-
r"""Part D synthetic scoring demo; no model files or trajectory data required.

From the workspace root (PowerShell):
    & "$env:USERPROFILE\.venv\Scripts\python.exe" .\project\src\evaluate_demo.py

Uses the INTERFACE.md fields and the same sklearn metrics as evaluate.py.
Original sampling is stored as an empty interval_s cell, as in evaluate.py.
Only walk/bike contribute to this demo's macro-F1 (not all config.MODES).
"""

import os
import sys
import tempfile
from pathlib import Path

# Keep matplotlib's font cache in a writable temporary location on Windows.
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "3111project-matplotlib-demo")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C


DEMO_LABELS = ["walk", "bike"]
RESULT_COLUMNS = [
    "model", "interval_s", "noise_m", "dropout_p", "outlier", "macro_f1", "accuracy"
]
MODEL_NAMES = {"rf": "Random Forest", "xgb": "XGBoost", "lstm": "LSTM"}


def score_predictions(truth: pd.DataFrame, predictions: pd.DataFrame, *, labels=None):
    """Align the full prediction set to truth by segment_id before scoring.

    truth uses segment_id/label; predictions use segment_id/y_true/y_pred.
    IDs refer to the same four synthetic trajectories under both conditions.
    Reject incomplete or ambiguous inputs before invoking either metric.
    labels defaults to the demo classes; callers may pass the fixed project classes.
    """
    labels = DEMO_LABELS if labels is None else list(labels)
    for name, frame, required in (
        ("truth", truth, {"segment_id", "label"}),
        ("predictions", predictions, {"segment_id", "y_true", "y_pred"}),
    ):
        missing_columns = required.difference(frame.columns)
        if missing_columns:
            raise ValueError(f"{name}: missing columns {sorted(missing_columns)}")
        if frame.empty:
            raise ValueError(f"{name}: empty input")
        if frame[list(required)].isna().any().any():
            raise ValueError(f"{name}: null IDs or labels")
        duplicated = frame.loc[frame.segment_id.duplicated(), "segment_id"].tolist()
        if duplicated:
            raise ValueError(f"{name}: duplicate segment_id(s): {duplicated}")

    truth_ids = pd.Index(truth.segment_id)
    prediction_ids = pd.Index(predictions.segment_id)
    missing = truth_ids.difference(prediction_ids).tolist()
    unexpected = prediction_ids.difference(truth_ids).tolist()
    if missing or unexpected:
        raise ValueError(
            f"Prediction ID mismatch: missing segment_id(s): {missing}; "
            f"unexpected segment_id(s): {unexpected}"
        )

    aligned = predictions.set_index("segment_id").loc[truth_ids]
    y_true = truth.label.to_numpy()
    y_pred = aligned.y_pred.to_numpy()
    if not np.array_equal(aligned.y_true.to_numpy(), y_true):
        raise ValueError("Prediction y_true disagrees with truth after ID alignment")
    if not truth.label.isin(labels).all() or not aligned.y_pred.isin(labels).all():
        raise ValueError(f"Scoring labels must be in {labels}")

    return {
        "macro_f1": f1_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        ),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def make_predictions(truth, labels):
    return pd.DataFrame({
        "segment_id": truth.segment_id.to_numpy(),
        "y_true": truth.label.to_numpy(),
        "y_pred": labels,
    })


def main():
    truth = pd.DataFrame({
        "segment_id": [0, 1, 2, 3],
        "label": ["walk", "walk", "bike", "bike"],
    })
    example = make_predictions(truth, ["walk", "walk", "walk", "bike"])
    scores = score_predictions(truth, example)
    np.testing.assert_allclose(scores["accuracy"], 0.75, rtol=0, atol=1e-12)
    np.testing.assert_allclose(scores["macro_f1"], 11 / 15, rtol=0, atol=1e-12)
    print(
        f"PASS expected scores: accuracy={scores['accuracy']:.6f}, "
        f"macro_f1={scores['macro_f1']:.6f} (walk/bike only)"
    )

    shuffled = example.sample(frac=1, random_state=C.SEED).reset_index(drop=True)
    if shuffled.segment_id.tolist() == example.segment_id.tolist():
        raise AssertionError("Shuffle must change row order")
    if score_predictions(truth, shuffled) != scores:
        raise AssertionError("Scores changed after shuffling prediction rows")
    print(f"PASS shuffled prediction IDs: {shuffled.segment_id.tolist()}; scores unchanged")

    # Remove ID 2 explicitly, regardless of its position after the shuffle.
    incomplete = shuffled[shuffled.segment_id != 2]
    try:
        score_predictions(truth, incomplete)
    except ValueError as exc:
        if "missing segment_id(s): [2]" not in str(exc):
            raise AssertionError("Missing ID was not reported correctly") from exc
        print(f"PASS missing prediction rejected: {exc}")
    else:
        raise AssertionError("Incomplete predictions must never be scored")

    # Fixed predictions, not trained models. Each tuple follows truth's ID order.
    # Use the same truth and IDs in every cell of the 3-model x 2-condition grid.
    demo_predictions = {
        "rf": {
            None: ("walk", "walk", "bike", "bike"),
            30: ("walk", "walk", "walk", "bike"),
        },
        "xgb": {
            None: ("walk", "walk", "walk", "bike"),
            30: ("walk", "bike", "walk", "bike"),
        },
        "lstm": {
            None: ("walk", "bike", "bike", "bike"),
            30: ("bike", "walk", "walk", "walk"),
        },
    }
    rows = []
    for model, conditions in demo_predictions.items():
        for interval, labels in conditions.items():
            predictions = make_predictions(truth, labels)
            metrics = score_predictions(truth, predictions)
            shuffled_metrics = score_predictions(
                truth, predictions.sample(frac=1, random_state=C.SEED)
            )
            if shuffled_metrics != metrics:
                raise AssertionError(f"Row order changed scores for {model}/{interval}")
            rows.append({
                "model": model, "interval_s": interval, "noise_m": 0,
                "dropout_p": 0.0, "outlier": False, **shuffled_metrics,
            })
    print("PASS ID alignment for all 6 model/condition combinations")

    grid = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    # Nullable integer keeps Original blank and the sampled interval exactly 30.
    grid["interval_s"] = pd.array(grid.interval_s, dtype="Int64")
    csv_path = C.ARTIFACTS / "demo" / "results_grid.csv"
    png_path = C.FIGURES / "demo" / "macro_f1_vs_sampling.png"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    grid.to_csv(csv_path, index=False)

    # Plot the exported results so the demo exercises the CSV handoff as well.
    exported = pd.read_csv(csv_path)
    if list(exported.columns) != RESULT_COLUMNS or len(exported) != 6:
        raise AssertionError("Export must contain the interface columns and 6 rows")
    pd.testing.assert_frame_equal(exported, grid, check_dtype=False)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for model, name in MODEL_NAMES.items():
        subset = exported[exported.model == model]
        values = [
            subset.loc[subset.interval_s.isna(), "macro_f1"].item(),
            subset.loc[subset.interval_s == 30, "macro_f1"].item(),
        ]
        ax.plot([0, 1], values, marker="o", linewidth=2, label=name)
    ax.set_xticks([0, 1], ["Original", "30 s"])
    ax.set_xlabel("Sampling interval")
    ax.set_ylabel("Macro-F1 (walk / bike)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Synthetic demo: macro-F1 vs sampling (noise = 0 m)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(png_path, dpi=200)
    plt.close(fig)

    # Decode the file, rather than checking existence alone.
    pixels = plt.imread(png_path)
    if pixels.ndim != 3 or min(pixels.shape[:2]) == 0:
        raise AssertionError("PNG could not be decoded as a nonempty color image")
    print("\nSynthetic demo results (blank/<NA> interval_s = Original):")
    print(grid.to_string(index=False))
    print(f"\nPASS CSV: 6 rows -> {csv_path}")
    print(f"PASS PNG: {pixels.shape[1]} x {pixels.shape[0]} -> {png_path}")


if __name__ == "__main__":
    main()
