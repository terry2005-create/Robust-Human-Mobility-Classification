# -*- coding: utf-8 -*-
"""Part B — Day 5：每段的统计特征（Proposal Section 3 列表）。
用法：python src/features.py
"""
import sys, math
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from build_segments import haversine_m


def segment_features(g: pd.DataFrame):
    g = g.sort_values("idx")
    lat, lon, t = g.lat.values, g.lon.values, g.t.values.astype(float)
    d = np.array([haversine_m(lat[i], lon[i], lat[i+1], lon[i+1]) for i in range(len(g)-1)])
    dt = np.diff(t); dt[dt <= 0] = np.nan
    speed = d / dt * 3.6                                    # km/h
    acc = np.diff(speed) / dt[1:] / 3.6                    # m/s^2
    # 航向变化率（rad/s）
    hdg = np.arctan2(np.diff(lon) * np.cos(np.radians(lat[:-1])), np.diff(lat))
    d_hdg = np.abs(np.diff(hdg)); d_hdg = np.minimum(d_hdg, 2*np.pi - d_hdg)
    dheading = d_hdg / dt[1:]
    dur = t[-1] - t[0]
    return dict(
        speed_mean=np.nanmean(speed), speed_median=np.nanmedian(speed),
        speed_std=np.nanstd(speed), speed_max=np.nanmax(speed),
        acc_mean=np.nanmean(acc), acc_std=np.nanstd(acc),
        heading_change_rate=np.nanmean(dheading),
        stop_ratio=float(np.mean(speed < 1.0)),
        duration_s=dur,
        length_m=float(np.nansum(d)),
        displacement_m=haversine_m(lat[0], lon[0], lat[-1], lon[-1]),
        point_density=len(g) / max(float(np.nansum(d)), 1e-6),
    )


def main():
    segs = pd.read_csv(C.ARTIFACTS / "segments.csv")
    pts = pd.read_csv(C.ARTIFACTS / "points.csv")
    split = pd.read_csv(C.ARTIFACTS / "user_split.csv")
    segs = segs.merge(split, on="user_id")

    feats = pts.groupby("segment_id").apply(segment_features).apply(pd.Series)
    # duration_s / length_m 与 segments.csv 重复（且数值一致），join 前去重避免列冲突
    dup = ["duration_s", "length_m"]
    df = segs.set_index("segment_id").join(feats.drop(columns=dup))
    cols = ["user_id", "label"] + dup + [c for c in feats.columns if c not in dup]
    for s in ("train", "dev", "test"):
        out = df[df.split == s][cols]
        out.index.name = "segment_id"
        out.to_csv(C.ARTIFACTS / f"features_{s}.csv")
        print(f"features_{s}.csv: {len(out)} rows, {out.isna().sum().sum()} NaN")


if __name__ == "__main__":
    main()
