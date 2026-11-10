# -*- coding: utf-8 -*-
"""Part D — Day 13-15：应力测试评估矩阵 + Proposal 4.3 的四组可视化。
对每种扰动条件，用 rf/xgb/lstm 三个模型预测 test 并汇总 macro-F1。
用法：python src/evaluate.py
"""
import sys, re
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from features import FEATS, segment_features


def condition_tag(f: Path):
    """points_test_<itag>_n<sigma>(_dropX|_outlier).csv -> 条件字典"""
    m = re.match(r"points_test_(?P<itag>orig|s\d+)_n(?P<sigma>\d+)(?P<extra>.*)\.csv", f.name)
    d = {"interval_s": None if m["itag"] == "orig" else int(m["itag"][1:]),
         "noise_m": int(m["sigma"]), "dropout_p": 0.0, "outlier": False}
    if "drop" in m["extra"]:
        d["dropout_p"] = float(m["extra"].split("drop")[1]) / 10
    if "outlier" in m["extra"]:
        d["outlier"] = True
    return d


def load_points(condition_csv: Path):
    return pd.read_csv(condition_csv)


def features_from_points(pts: pd.DataFrame):
    feats = pts.groupby("segment_id").apply(segment_features).apply(pd.Series)
    return feats[FEATS].fillna(0).values


def lstm_predict(pts: pd.DataFrame):
    import torch
    from train_lstm import LSTMNet, L, DIM   # 复用网络结构（汇总期允许跨模块 import）
    ckpt = torch.load(C.MODELS / "lstm_clean.pt", map_location="cpu", weights_only=False)
    ref = np.load(C.ARTIFACTS / "seq_test.npz")
    sid2row = {sid: r for r, sid in enumerate(ref["segment_ids"])}
    X = np.zeros((pts.segment_id.nunique(), L, DIM), dtype=np.float32)
    mask = np.zeros((len(X), L), dtype=bool)
    for new_sid, g in pts.groupby("segment_id"):
        r = sid2row[int(g.orig_segment_id.iloc[0])]
        n = min(len(g) - 1, L)
        g = g.sort_values("idx")
        lat, lon, t = g.lat.values, g.lon.values, g.t.values.astype(float)
        from build_segments import haversine_m
        d = np.array([haversine_m(lat[i], lon[i], lat[i+1], lon[i+1]) for i in range(len(g)-1)])
        dt = np.diff(t); dt[dt <= 0] = np.nan
        X[r, :n, 0] = np.nan_to_num((d/dt*3.6)[:n], nan=0.0)
        hdg = np.arctan2(np.diff(lon)*np.cos(np.radians(lat[:-1])), np.diff(lat))
        dh = np.abs(np.diff(hdg)); dh = np.minimum(dh, 2*np.pi-dh)
        X[r, :n, 1] = np.nan_to_num(dh[:n], nan=0.0)
        X[r, :n, 2] = np.nan_to_num(d[:n], nan=0.0)
        mask[r, :n] = True
    X = (X - ckpt["mu"]) / ckpt["sd"]
    model = LSTMNet(); model.load_state_dict(ckpt["state"]); model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(X), torch.from_numpy(mask)).argmax(1).numpy()
    segs = pd.read_csv(C.ARTIFACTS / "segments.csv").set_index("segment_id").label
    return np.array([segs[sid] for sid in ref["segment_ids"]]), np.array([C.MODES[i] for i in pred]), ref["segment_ids"]


def main():
    rf = joblib.load(C.MODELS / "rf_clean.joblib")
    xgb = joblib.load(C.MODELS / "xgb_clean.joblib")
    y_ref = pd.read_csv(C.ARTIFACTS / "segments.csv").set_index("segment_id").label
    rows = []
    for f in sorted(C.ARTIFACTS.joinpath("perturbed").glob("*.csv")):
        cond = condition_tag(f)
        pts = load_points(f)
        X = features_from_points(pts)
        yt = pts.drop_duplicates("segment_id").set_index("segment_id").orig_segment_id.map(y_ref)
        for model_name, model in (("rf", rf), ("xgb", xgb)):
            yp = model.predict(X)
            rows.append({**cond, "model": model_name,
                         "macro_f1": f1_score(yt, yp, average="macro"),
                         "accuracy": accuracy_score(yt, yp)})
        yt3, yp3, sids = lstm_predict(pts)
        rows.append({**cond, "model": "lstm",
                     "macro_f1": f1_score(yt3, yp3, average="macro"),
                     "accuracy": accuracy_score(yt3, yp3)})
    grid = pd.DataFrame(rows)
    grid.to_csv(C.ARTIFACTS / "results_grid.csv", index=False)
    print(grid.round(4).to_string())

    # ---- 图 1：macro-F1 vs 采样间隔（每个噪声水平一个面板）----
    fig, axes = plt.subplots(1, 5, figsize=(20, 4), sharey=True)
    for ax, sig in zip(axes, sorted(grid.noise_m.unique())):
        d = grid[grid.noise_m == sig]
        for mdl, gsub in d.groupby("model"):
            gsub = gsub.sort_values("interval_s", key=lambda s: s.map(lambda v: -1 if v is None or pd.isna(v) else v))
            xs = [(-1 if pd.isna(v) else v) for v in gsub.interval_s]
            ax.plot(xs, gsub.macro_f1, "-o", label=mdl)
        ax.set_title(f"noise σ={sig} m"); ax.set_xlabel("sampling interval (s, -1=orig)")
        ax.grid(alpha=.3)
    axes[0].set_ylabel("macro-F1"); axes[0].legend()
    fig.savefig(C.FIGURES / "f1_sampling.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # ---- 图 2：macro-F1 vs 噪声 σ（每个采样间隔一个面板）----
    fig, axes = plt.subplots(1, len(grid.interval_s.dropna().unique()) + 1, figsize=(20, 4), sharey=True)
    ivals = [None] + sorted(grid.interval_s.dropna().unique())
    for ax, iv in zip(axes, ivals):
        d = grid[grid.interval_s.isna()] if iv is None else grid[grid.interval_s == iv]
        for mdl, gsub in d.groupby("model"):
            gsub = gsub.sort_values("noise_m")
            ax.plot(gsub.noise_m, gsub.macro_f1, "-o", label=mdl)
        ax.set_title("orig" if iv is None else f"{iv} s"); ax.set_xlabel("noise σ (m)")
        ax.grid(alpha=.3)
    axes[0].set_ylabel("macro-F1"); axes[0].legend()
    fig.savefig(C.FIGURES / "f1_noise.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # ---- 图 3：最优模型 per-class F1 热力图（采样 × 噪声）----
    best = grid.groupby("model").macro_f1.mean().idxmax()
    print("best model:", best)
    # （完整实现：重跑该模型逐类 F1；汇总期细化）

    print("figures saved ->", C.FIGURES)


if __name__ == "__main__":
    main()
