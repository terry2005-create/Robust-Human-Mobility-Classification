# -*- coding: utf-8 -*-
"""Part C — Day 11-12：应力测试扰动框架（Proposal Section 4）。
对 test split 的点表施加：子采样 / 高斯噪声 / 随机丢点 / 离群点注入，
固定 seed，所有模型在完全相同的受损输入上评估。
用法：python src/perturb.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

OUT = C.ARTIFACTS / "perturbed"
OUT.mkdir(exist_ok=True)
KM_LAT = 111320.0  # 1 度纬度 ≈ 米


def subsample(g: pd.DataFrame, interval_s):
    """保留每个 interval 窗口的第一个点；interval_s=None 表示原始采样。"""
    if interval_s is None:
        return g
    t0 = g.t.min()
    keep = g[(g.t - t0) // interval_s != (g.t - t0).shift(fill_value=-1e18) // interval_s]
    # 上面写法保留每个窗口首点；若 pandas 版本报错改用下行：
    return keep if len(keep) >= 2 else g


def add_noise(g: pd.DataFrame, sigma_m, rng):
    if sigma_m == 0:
        return g
    glat = sigma_m / KM_LAT
    glon = sigma_m / (KM_LAT * np.cos(np.radians(g.lat.mean())))
    g = g.copy()
    g.lat += rng.normal(0, glat, len(g))
    g.lon += rng.normal(0, glon, len(g))
    return g


def dropout(g: pd.DataFrame, p, rng):
    if p == 0:
        return g
    keep = rng.random(len(g)) >= p
    keep.iloc[0] = keep.iloc[-1] = True
    return g[keep]


def inject_outliers(g: pd.DataFrame, rng):
    g = g.copy()
    hit = rng.random(len(g)) < C.OUTLIER_PROB
    ang = rng.uniform(0, 2 * np.pi, len(g))
    dist = rng.uniform(*C.OUTLIER_RANGE_M, len(g))
    g.loc[hit, "lat"] += dist[hit] * np.sin(ang[hit]) / KM_LAT
    g.loc[hit, "lon"] += dist[hit] * np.cos(ang[hit]) / (KM_LAT * np.cos(np.radians(g.lat.mean())))
    return g


def main():
    segs = pd.read_csv(C.ARTIFACTS / "segments.csv")
    split_df = pd.read_csv(C.ARTIFACTS / "user_split.csv")
    test_ids = segs.loc[segs.user_id.isin(split_df.loc[split_df.split == "test", "user_id"]), "segment_id"]
    pts = pd.read_csv(C.ARTIFACTS / "points.csv")
    pts = pts[pts.segment_id.isin(test_ids)].copy()

    for interval in C.SAMPLING_INTERVALS_S:
        itag = "orig" if interval is None else f"s{interval}"
        # 1) 先按间隔得到基础点集（窗口在每个段内独立计算）
        base = pts.groupby("segment_id", group_keys=False).apply(lambda g: subsample(g.sort_values("idx"), interval))
        for sigma in C.NOISE_SIGMAS_M:
            rng = np.random.default_rng(hash((C.SEED, itag, sigma)) % (2**32))
            out = base.groupby("segment_id", group_keys=False).apply(lambda g: add_noise(g, sigma, rng))
            save(out, f"points_test_{itag}_n{sigma}.csv")
        # 2) 30s 间隔上的附加扰动（Proposal 4.2）
        if interval == 30:
            for p in C.DROPOUT_PROBS:
                rng = np.random.default_rng(hash((C.SEED, itag, "drop", p)) % (2**32))
                out = base.groupby("segment_id", group_keys=False).apply(lambda g: dropout(g, p, rng))
                save(out, f"points_test_{itag}_n0_drop{int(p*10)}.csv")
            rng = np.random.default_rng(hash((C.SEED, itag, "outlier")) % (2**32))
            out = base.groupby("segment_id", group_keys=False).apply(lambda g: inject_outliers(g, rng))
            save(out, f"points_test_{itag}_n0_outlier.csv")
    print("done ->", OUT)


def save(df: pd.DataFrame, name: str):
    df = df.sort_values(["segment_id", "idx"]).copy()
    df["orig_segment_id"] = df.segment_id
    df.segment_id = df.groupby("orig_segment_id").ngroup()
    df.to_csv(OUT / name, index=False)
    print(" ", name, len(df), "points")


if __name__ == "__main__":
    main()
