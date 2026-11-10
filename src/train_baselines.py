# -*- coding: utf-8 -*-
"""Part B — Day 6-7：M1 RandomForest + M2 XGBoost 基线训练与 dev 调参。
用法：python src/train_baselines.py            # 在 clean train/dev 上训练+验证
"""
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

FEATS = ["speed_mean", "speed_median", "speed_std", "speed_max", "acc_mean", "acc_std",
         "heading_change_rate", "stop_ratio", "duration_s", "length_m",
         "displacement_m", "point_density"]


def load(split):
    df = pd.read_csv(C.ARTIFACTS / f"features_{split}.csv", index_col=0)
    return df[FEATS].values, df.label.values, df.index.values


def main():
    Xtr, ytr, ids_tr = load("train")
    Xdv, ydv, ids_dv = load("dev")
    print(f"train={Xtr.shape}  dev={Xdv.shape}")

    models = {
        # M1
        "rf": RandomForestClassifier(n_estimators=400, max_depth=None, class_weight="balanced_subsample",
                                     n_jobs=-1, random_state=C.SEED),
        # M2
        "xgb": __import__("xgboost").XGBClassifier(n_estimators=600, max_depth=7, learning_rate=0.05,
                                                    subsample=0.9, colsample_bytree=0.9,
                                                    tree_method="hist", random_state=C.SEED),
    }
    for name, mdl in models.items():
        mdl.fit(Xtr, ytr)
        pred = mdl.predict(Xdv)
        macro = f1_score(ydv, pred, average="macro")
        print(f"\n=== {name} | dev macro-F1 = {macro:.4f} ===")
        print(classification_report(ydv, pred, digits=3))
        joblib.dump(mdl, C.MODELS / f"{name}_clean.joblib")
        pd.DataFrame({"segment_id": ids_dv, "y_true": ydv, "y_pred": pred}).to_csv(
            C.ARTIFACTS / f"pred_{name}_orig_n0.csv", index=False)


if __name__ == "__main__":
    main()
