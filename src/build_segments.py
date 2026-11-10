# -*- coding: utf-8 -*-
"""Part A — Day 1-2：解析 GeoLife，对齐标签，按 Proposal Section 1 过滤，产出段表+点表。
用法：python src/build_segments.py
"""
import sys, math
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

R_EARTH = 6371000.0


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1); dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R_EARTH * math.asin(math.sqrt(a))


def read_labels(user_dir: Path):
    """labels.txt 每行：start_time  end_time  mode"""
    f = user_dir / "labels.txt"
    if not f.exists():
        return []
    segs = []
    for line in f.read_text(encoding="utf-8", errors="ignore").splitlines()[1:]:
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            t0 = pd.Timestamp(parts[0] + " " + parts[1]).timestamp()
            t1 = pd.Timestamp(parts[2] + " " + parts[3]).timestamp()
        except Exception:
            continue
        segs.append((t0, t1, " ".join(parts[4:]).lower()))
    return segs


def read_plt(f: Path):
    """GeoLife .plt：跳 6 行表头，列为 lat,lon,0,alt,days,date,time"""
    rows = []
    for line in f.read_text(encoding="utf-8", errors="ignore").splitlines()[6:]:
        p = line.split(",")
        if len(p) < 7:
            continue
        try:
            lat, lon = float(p[0]), float(p[1])
            t = pd.Timestamp(p[5] + " " + p[6]).timestamp()
            rows.append((lat, lon, t))
        except Exception:
            continue
    return rows


def segment_stats(pts):
    """返回 duration_s, length_m, max_instant_kmh；pts 按时间排序的 [(lat,lon,t),...]"""
    ts = np.array([p[2] for p in pts]); lats = np.array([p[0] for p in pts]); lons = np.array([p[1] for p in pts])
    d = np.array([haversine_m(lats[i], lons[i], lats[i + 1], lons[i + 1]) for i in range(len(pts) - 1)])
    dt = np.diff(ts); dt[dt <= 0] = np.nan
    speed = d / dt * 3.6                       # km/h
    duration = ts[-1] - ts[0]
    length = float(np.nansum(d))
    max_spd = float(np.nanmax(speed)) if len(speed) else 0.0
    return duration, length, max_spd


def main():
    seg_rows, pt_rows = [], []
    sid = 0
    for user_dir in sorted(C.GEOLIFE_ROOT.iterdir()):
        if not user_dir.is_dir():
            continue
        uid = int(user_dir.name)
        labels = read_labels(user_dir)
        if not labels:
            continue                      # 只保留 69 个有标签用户
        traj = user_dir / "Trajectory"
        pts_all = []
        for plt in sorted(traj.glob("*.plt")):
            pts_all.extend(read_plt(plt))
        pts_all.sort(key=lambda x: x[2])
        for t0, t1, mode in labels:
            if mode not in C.MODES:       # motorcycle 等罕见类直接排除
                continue
            seg = [p for p in pts_all if t0 - 1e-6 <= p[2] <= t1 + 1e-6]
            if len(seg) < C.MIN_POINTS_RAW:
                continue
            dur, length, max_spd = segment_stats(seg)
            if dur < C.MIN_DURATION_S or length < C.MIN_LENGTH_M or max_spd > C.MAX_SPEED_KMH:
                continue
            if len(seg[::max(1, int(round(dur / 120)))]) < C.MIN_POINTS_120S:
                continue                  # 120s 子采样后仍 >=10 点
            seg_rows.append(dict(segment_id=sid, user_id=uid, label=mode,
                                 duration_s=dur, length_m=length, n_points=len(seg)))
            pt_rows.extend((sid, i, p[0], p[1], p[2]) for i, p in enumerate(seg))
            sid += 1

    segs = pd.DataFrame(seg_rows)
    pts = pd.DataFrame(pt_rows, columns=["segment_id", "idx", "lat", "lon", "t"])
    segs.to_csv(C.ARTIFACTS / "segments.csv", index=False)
    pts.to_csv(C.ARTIFACTS / "points.csv", index=False)

    # ---- EDA 摘要（Proposal Week 1 交付物，直接进报告 4.1）----
    print(f"users={segs.user_id.nunique()}  segments={len(segs)}")
    print("\nclass distribution:\n", segs.label.value_counts())
    print("\nsegment stats:\n", segs[["duration_s", "length_m", "n_points"]].describe().round(2))


if __name__ == "__main__":
    main()
