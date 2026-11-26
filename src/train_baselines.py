# -*- coding: utf-8 -*-
"""Train and select Part B baselines with the fixed user-level train/dev split."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from baseline_models import ModeXGBClassifier
from features import FEATS

XGB_CANDIDATES = [
    {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.10},
    {"n_estimators": 350, "max_depth": 5, "learning_rate": 0.05},
    {"n_estimators": 450, "max_depth": 6, "learning_rate": 0.05},
    {"n_estimators": 600, "max_depth": 7, "learning_rate": 0.05},
]


def load(split):
    df = pd.read_csv(C.ARTIFACTS / f"features_{split}.csv", index_col="segment_id")
    X = df[FEATS].to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError(f"Nonfinite features in features_{split}.csv")
    if df.empty or not df.label.isin(C.MODES).all():
        raise ValueError(f"Empty set or unknown labels in features_{split}.csv")
    return X, df.label.to_numpy(dtype=str), df.index.to_numpy()


def main():
    X_train, y_train, _ = load("train")
    X_dev, y_dev, ids_dev = load("dev")
    print(f"train={X_train.shape}  dev={X_dev.shape}")

    rf_params = dict(n_estimators=400, max_depth=None, class_weight="balanced_subsample",
                     n_jobs=4, random_state=C.SEED)
    xgb_defaults = dict(subsample=0.9, colsample_bytree=0.9, tree_method="hist",
                        importance_type="gain", n_jobs=4, random_state=C.SEED)
    candidates = [("rf", "rf_1", RandomForestClassifier(**rf_params), rf_params)]
    for i, candidate in enumerate(XGB_CANDIDATES, start=1):
        params = {**xgb_defaults, **candidate}
        candidates.append(("xgb", f"xgb_{i}", ModeXGBClassifier(XGBClassifier(**params)), params))

    best_models = {}
    candidate_rows = []
    for name, candidate, model, params in candidates:
        model.fit(X_train, y_train)
        prediction = model.predict(X_dev)
        macro_f1 = f1_score(y_dev, prediction, labels=C.MODES, average="macro", zero_division=0)
        accuracy = accuracy_score(y_dev, prediction)
        row = dict(model=name, candidate=candidate, split="dev", n_samples=len(y_dev),
                   macro_f1=macro_f1, accuracy=accuracy, selected=False,
                   params=json.dumps(params, sort_keys=True))
        candidate_rows.append(row)
        print(f"{candidate} | dev macro-F1 = {macro_f1:.4f} | accuracy = {accuracy:.4f}")
        # Select on dev macro-F1, then accuracy. Exact ties keep the earlier candidate.
        score = (macro_f1, accuracy)
        if name not in best_models or score > best_models[name][0]:
            best_models[name] = (score, model, prediction, row)

    metrics = []
    per_class = []
    importance = []
    for name, (_, model, prediction, row) in best_models.items():
        row["selected"] = True
        metrics.append(row)
        joblib.dump(model, C.MODELS / f"{name}_clean.joblib")
        pd.DataFrame({"segment_id": ids_dev, "y_true": y_dev, "y_pred": prediction}).to_csv(
            C.ARTIFACTS / f"pred_{name}_dev_orig_n0.csv", index=False)
        print(f"\n=== Selected {row['candidate']} ===")
        print(classification_report(y_dev, prediction, labels=C.MODES, digits=4, zero_division=0))
        report = classification_report(y_dev, prediction, labels=C.MODES,
                                       zero_division=0, output_dict=True)
        per_class.extend({
            "model": name,
            "split": "dev",
            "label": label,
            "precision": report[label]["precision"],
            "recall": report[label]["recall"],
            "f1": report[label]["f1-score"],
            "support": int(report[label]["support"]),
        } for label in C.MODES)
        ranked = sorted(zip(FEATS, model.feature_importances_), key=lambda item: item[1],
                        reverse=True)
        importance.extend({
            "model": name, "importance_type": "impurity" if name == "rf" else "gain",
            "rank": rank, "feature": feature, "importance": value,
        } for rank, (feature, value) in enumerate(ranked, start=1))

    pd.DataFrame(metrics).to_csv(C.ARTIFACTS / "baseline_dev_metrics.csv", index=False)
    pd.DataFrame(per_class).to_csv(C.ARTIFACTS / "baseline_dev_per_class.csv", index=False)
    pd.DataFrame(candidate_rows).to_csv(C.ARTIFACTS / "baseline_dev_candidates.csv", index=False)
    pd.DataFrame(importance).to_csv(C.ARTIFACTS / "baseline_feature_importance.csv", index=False)


if __name__ == "__main__":
    main()
