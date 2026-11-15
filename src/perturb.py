# -*- coding: utf-8 -*-
"""Part C — Day 11-12：应力测试扰动框架（Proposal Section 4）。

对 test split 的点表施加四类扰动：
  - 子采样：每 interval 秒窗口保留第一个点（orig / 10 / 30 / 60 / 120 s）
  - 高斯噪声：经纬度独立加 N(0, sigma) 米（0 / 5 / 10 / 20 / 50 m）
  - 丢点：30 s 档上随机丢 10% / 20% / 30%
  - 离群点：30 s 档上 1% 概率把点随机位移 200–500 m

种子全部由 (config.SEED, 条件) 经 crc32 派生，**跨进程、跨平台可复现**
（旧版用 Python 内置 hash()，每次运行结果都不同，已修正）。
同一条件下三个模型读同一份 CSV，保证公平比较。

用法：python src/perturb.py
"""
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

OUT = C.ARTIFACTS / "perturbed"
M_PER_DEG_LAT = 111320.0


def rng_for(*parts):
    """由常量 + 条件名生成确定性 RNG（不受 PYTHONHASHSEED 影响）。"""
    key = "|".join(str(p) for p in (C.SEED,) + parts)
    return np.random.default_rng(zlib.crc32(key.encode("utf-8")))


def subsample(g: pd.DataFrame, interval_s):
    """每个 interval 秒窗口保留第一个点；不足 2 点时保首末两点。"""
    if interval_s is None:
        return g
    t = g.t.to_numpy()
    win = ((t - t[0]) // interval_s).astype(np.int64)
    keep = np.ones(len(g), dtype=bool)
    keep[1:] = win[1:] != win[:-1]
    out = g[keep]
    return out if len(out) >= 2 else g.iloc[[0, -1]]


def add_noise(g: pd.DataFrame, sigma_m, rng):
    if sigma_m == 0:
        return g
    g = g.copy()
    glat = sigma_m / M_PER_DEG_LAT
    glon = sigma_m / (M_PER_DEG_LAT * np.cos(np.radians(g.lat.mean())))
    g["lat"] = g.lat + rng.normal(0.0, glat, len(g))
    g["lon"] = g.lon + rng.normal(0.0, glon, len(g))
    return g


def dropout(g: pd.DataFrame, p, rng):
    if p == 0:
        return g
    keep = rng.random(len(g)) >= p
    keep[0] = keep[-1] = True
    out = g[keep]
    return out if len(out) >= 2 else g.iloc[[0, -1]]


def inject_outliers(g: pd.DataFrame, rng):
    g = g.copy()
    hit = rng.random(len(g)) < C.OUTLIER_PROB
    if not hit.any():
        return g
    dist = rng.uniform(*C.OUTLIER_RANGE_M, len(g))
    ang = rng.uniform(0.0, 2 * np.pi, len(g))
    glon = M_PER_DEG_LAT * np.cos(np.radians(g.lat.mean()))
    g.loc[hit, "lat"] = g.loc[hit, "lat"] + dist[hit] * np.sin(ang[hit]) / M_PER_DEG_LAT
    g.loc[hit, "lon"] = g.loc[hit, "lon"] + dist[hit] * np.cos(ang[hit]) / glon
    return g


def apply_per_segment(pts: pd.DataFrame, fn):
    parts = [fn(g) for _, g in pts.groupby("segment_id", sort=True)]
    return pd.concat(parts, ignore_index=True)


def save(df: pd.DataFrame, name: str):
    df = df.sort_values(["segment_id", "idx"]).copy()
    df["orig_segment_id"] = df.segment_id
    df["segment_id"] = df.groupby("orig_segment_id").ngroup()
    df = df[["segment_id", "orig_segment_id", "idx", "lat", "lon", "t"]]
    df.to_csv(OUT / name, index=False)
    print(f"  {name:<36} {len(df):>8,} 点  {df.segment_id.nunique():>5} 段", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    segs = pd.read_csv(C.ARTIFACTS / "segments.csv")
    split = pd.read_csv(C.ARTIFACTS / "user_split.csv")
    test_users = set(split.loc[split.split == "test", "user_id"])
    test_ids = set(segs.loc[segs.user_id.isin(test_users), "segment_id"])
    pts = pd.read_csv(C.ARTIFACTS / "points.csv")
    pts = pts[pts.segment_id.isin(test_ids)].sort_values(["segment_id", "idx"])
    print(f"test: {len(test_ids)} 段, {len(pts):,} 点")

    manifest = []
    for interval in C.SAMPLING_INTERVALS_S:
        itag = "orig" if interval is None else f"s{interval}"
        base = apply_per_segment(pts, lambda g: subsample(g, interval))
        for sigma in C.NOISE_SIGMAS_M:
            rng = rng_for(itag, sigma)
            out = apply_per_segment(base, lambda g: add_noise(g, sigma, rng))
            name = f"points_test_{itag}_n{sigma}.csv"
            save(out, name)
            manifest.append({"file": name, "interval_s": interval, "noise_m": sigma,
                             "dropout_p": 0.0, "outlier": False})

        if interval == 30:
            for p in C.DROPOUT_PROBS:
                rng = rng_for(itag, "drop", p)
                out = apply_per_segment(base, lambda g: dropout(g, p, rng))
                name = f"points_test_{itag}_n0_drop{int(round(p * 10))}.csv"
                save(out, name)
                manifest.append({"file": name, "interval_s": interval, "noise_m": 0,
                                 "dropout_p": p, "outlier": False})
            rng = rng_for(itag, "outlier")
            out = apply_per_segment(base, lambda g: inject_outliers(g, rng))
            name = f"points_test_{itag}_n0_outlier.csv"
            save(out, name)
            manifest.append({"file": name, "interval_s": interval, "noise_m": 0,
                             "dropout_p": 0.0, "outlier": True})

    pd.DataFrame(manifest).to_csv(OUT / "manifest.csv", index=False)
    print(f"done -> {OUT}  ({len(manifest)} 个条件)")


if __name__ == "__main__":
    main()
