# -*- coding: utf-8 -*-
"""Part A — Day 3：EDA（Proposal Week 1 交付物，直接进报告 4.1）。
产出：类别分布柱状图、时长/长度/点数直方图、每类速度分布箱线图，
并记录真实段数/用户数与 proposal 预估（5,000–7,000 段）的偏差。
用法：python src/eda.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from build_segments import haversine_vec

PROPOSAL_EST_SEGMENTS = (5000, 7000)


def main():
    segs = pd.read_csv(C.ARTIFACTS / "segments.csv")
    split = pd.read_csv(C.ARTIFACTS / "user_split.csv")
    segs = segs.merge(split, on="user_id")
    train = segs[segs.split == "train"]

    print(f"total: users={segs.user_id.nunique()}  segments={len(segs)}  points={segs.n_points.sum()}")
    est_lo, est_hi = PROPOSAL_EST_SEGMENTS
    print(f"proposal estimate: {est_lo}-{est_hi} segments; "
          f"actual={len(segs)} "
          f"({'within' if est_lo <= len(segs) <= est_hi else 'OUTSIDE'} estimate)\n")
    print("train class distribution:\n", train.label.value_counts().reindex(C.MODES), "\n")

    # ---- 图 1：train 类别分布柱状图 ----
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = train.label.value_counts().reindex(C.MODES)
    bars = ax.bar(counts.index, counts.values, color="#4C72B0")
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, str(v), ha="center", va="bottom", fontsize=9)
    ax.set_xlabel("transportation mode"); ax.set_ylabel("# segments (train split)")
    ax.set_title(f"Class distribution (train, {len(train)} segments) — imbalanced")
    ax.set_yscale("log"); ax.set_ylim(bottom=1)
    fig.savefig(C.FIGURES / "eda_01_class_distribution_train.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- 图 2：时长 / 长度 / 点数直方图 ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col, title in zip(axes,
                              ["duration_s", "length_m", "n_points"],
                              ["duration (s)", "trajectory length (m)", "# points"]):
        ax.hist(np.log10(segs[col].clip(lower=1e-6)), bins=60, color="#55A868", alpha=.85)
        ax.set_xlabel(f"log10({title})"); ax.set_ylabel("# segments"); ax.grid(alpha=.3)
    fig.suptitle("Segment statistics (all splits, log scale)")
    fig.savefig(C.FIGURES / "eda_02_segment_stats_hist.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- 图 3：每类速度分布箱线图（全 split 的段级速度统计）----
    pts = pd.read_csv(C.ARTIFACTS / "points.csv", usecols=["segment_id", "idx", "lat", "lon", "t"])
    pts = pts.sort_values(["segment_id", "idx"])
    g = pts.groupby("segment_id", sort=False)
    d = haversine_vec(g.lat.shift().values, g.lon.shift().values, pts.lat.values, pts.lon.values)
    dt = pts.t.values - g.t.shift().values
    speed = np.where((dt > 0) & np.isfinite(d), d / dt * 3.6, np.nan)
    spd = pd.DataFrame({"segment_id": pts.segment_id.values, "speed": speed}).dropna()
    spd = spd.merge(segs[["segment_id", "label"]], on="segment_id")

    fig, ax = plt.subplots(figsize=(10, 5))
    data = [spd.loc[spd.label == m, "speed"].clip(upper=120).values for m in C.MODES]
    ax.boxplot(data, labels=C.MODES, showfliers=False)
    ax.set_xlabel("transportation mode"); ax.set_ylabel("instantaneous speed (km/h, clipped at 120)")
    ax.set_title("Per-class speed distribution (point level)")
    ax.grid(alpha=.3, axis="y")
    fig.savefig(C.FIGURES / "eda_03_speed_boxplot_by_class.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("figures saved ->", C.FIGURES)


if __name__ == "__main__":
    main()
