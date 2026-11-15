# -*- coding: utf-8 -*-
"""Part B — Day 5：每段的统计特征（Proposal Section 3 列表）。
用法：python src/features.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from build_segments import haversine_m

FEATS = [
    "speed_mean", "speed_median", "speed_std", "speed_max",
    "acc_mean", "acc_std", "heading_change_rate", "stop_ratio",
    "duration_s", "length_m", "displacement_m", "point_density",
]


def segment_features(g: pd.DataFrame):
    # 每个时间戳保留 idx 最小的有效定位。同一规则用于训练和扰动推理。
    valid = g.lat.between(-90, 90) & g.lon.between(-180, 180) & np.isfinite(g.t)
    fixes = g.loc[valid].sort_values(["t", "idx"]).drop_duplicates("t")
    if len(fixes) < 2:
        return dict.fromkeys(FEATS, 0.0)

    lat = fixes.lat.to_numpy(dtype=float)
    lon = fixes.lon.to_numpy(dtype=float)
    t = fixes.t.to_numpy(dtype=float)
    distance = np.array([
        haversine_m(lat[i], lon[i], lat[i + 1], lon[i + 1])
        for i in range(len(fixes) - 1)
    ])
    dt = np.diff(t)
    speed = distance / dt * 3.6                             # km/h
    acc = np.diff(speed) / dt[1:] / 3.6                     # m/s²
    delta_lon = (np.diff(lon) + 180.0) % 360.0 - 180.0
    heading = np.arctan2(delta_lon * np.cos(np.radians(lat[:-1])), np.diff(lat))
    turn = np.abs(np.diff(heading))
    heading_rate = np.minimum(turn, 2 * np.pi - turn) / dt[1:]
    length = float(distance.sum())

    features = dict(
        speed_mean=speed.mean(), speed_median=np.median(speed),
        speed_std=speed.std(), speed_max=speed.max(),
        acc_mean=acc.mean() if acc.size else 0.0,
        acc_std=acc.std() if acc.size else 0.0,
        heading_change_rate=heading_rate.mean() if heading_rate.size else 0.0,
        stop_ratio=float(np.mean(speed < 1.0)),
        duration_s=t[-1] - t[0],
        length_m=length,
        displacement_m=haversine_m(lat[0], lon[0], lat[-1], lon[-1]),
        point_density=len(fixes) / length if length > 0 else 0.0,
    )
    return {key: value if np.isfinite(value) else 0.0 for key, value in features.items()}


def main():
    segs = pd.read_csv(C.ARTIFACTS / "segments.csv").set_index("segment_id")
    if not segs.index.is_unique:
        raise ValueError("segments.csv contains duplicate segment IDs")
    pts = pd.read_csv(C.ARTIFACTS / "points.csv")
    split = pd.read_csv(C.ARTIFACTS / "user_split.csv")
    split_names = ("train", "dev", "test")
    if set(split.split) != set(split_names) or set(segs.user_id) != set(split.user_id):
        raise ValueError("user_split.csv must assign all segment users to train/dev/test")
    if not segs.label.isin(C.MODES).all():
        raise ValueError("segments.csv contains an unknown transportation label")
    segs = segs.join(split.set_index("user_id"), on="user_id", validate="many_to_one")

    counts = pts.groupby("segment_id").size()
    if not counts.sort_index().equals(segs.n_points.sort_index()):
        raise ValueError("points.csv segment IDs or counts do not match segments.csv")

    feats = pts.groupby("segment_id")[["idx", "lat", "lon", "t"]].apply(segment_features).apply(pd.Series)
    df = segs[["user_id", "label", "split"]].join(feats, validate="one_to_one")
    if not np.isfinite(df[FEATS].to_numpy()).all():
        raise ValueError("Feature extraction produced missing or non-finite values")
    for s in split_names:
        out = df.loc[df.split == s, ["user_id", "label", *FEATS]]
        out.to_csv(C.ARTIFACTS / f"features_{s}.csv")
        print(f"features_{s}.csv: {len(out)} rows, {len(FEATS)} features, all finite")


if __name__ == "__main__":
    main()
