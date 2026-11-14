# -*- coding: utf-8 -*-
"""Part A — Day 1-2：解析 GeoLife，对齐标签，按 Proposal Section 1 过滤，产出段表+点表。
用法：python src/build_segments.py
"""
import sys, math
from bisect import bisect_left, bisect_right
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

R_EARTH = 6371000.0


def haversine_m(lat1, lon1, lat2, lon2):
    """标量 Haversine（米）。features.py / train_lstm.py 从本模块 import 此函数。"""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1); dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R_EARTH * math.asin(math.sqrt(a))


def haversine_vec(lat1, lon1, lat2, lon2):
    """向量版 Haversine（米），内部统计用。"""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1); dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(a))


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
    """GeoLife .plt：跳 6 行表头，数据列为 lat,lon,0,alt,days,date,time。
    返回 (lat, lon, t) 三个 float 数组（pandas C 解析器，比逐行 split 快两个数量级）。"""
    # 不设 names：此时 usecols=[0,1,5,6] 按位置取 GeoLife 的 lat,lon,date,time 四列
    df = pd.read_csv(f, skiprows=6, header=None, usecols=[0, 1, 5, 6], on_bad_lines="skip")
    ts = pd.to_datetime(df.iloc[:, 2].astype(str).str.strip() + " " + df.iloc[:, 3].astype(str).str.strip(),
                        errors="coerce")
    ok = ts.notna().values
    # 先统一到 [ns] 再取 int64：pandas 2.x 的 to_datetime 可能推断 datetime64[s]，
    # 直接 astype("int64") 得到的是秒，会再被 /1e9 错误缩小
    t = ts.astype("datetime64[ns]").astype("int64").values[ok] / 1e9
    return df.iloc[:, 0].values[ok], df.iloc[:, 1].values[ok], t


def segment_stats(lat, lon, t):
    """返回 duration_s, length_m, max_instant_kmh；输入按时间排序的 numpy 数组。"""
    d = haversine_vec(lat[:-1], lon[:-1], lat[1:], lon[1:])
    dt = np.diff(t); dt = np.where(dt <= 0, np.nan, dt)
    speed = d / dt * 3.6                                    # km/h
    duration = t[-1] - t[0]
    length = float(np.nansum(d))
    max_spd = float(np.nanmax(speed)) if len(speed) else 0.0
    return duration, length, max_spd


def main():
    seg_rows, pt_cols = [], []
    sid = 0
    for user_dir in sorted(C.GEOLIFE_ROOT.iterdir()):
        if not user_dir.is_dir():
            continue
        uid = int(user_dir.name)
        labels = read_labels(user_dir)
        if not labels:
            continue                      # 只保留 69 个有标签用户
        lats, lons, ts = [], [], []
        for plt in sorted((user_dir / "Trajectory").glob("*.plt")):
            a, b, c = read_plt(plt)
            lats.append(a); lons.append(b); ts.append(c)
        lat = np.concatenate(lats); lon = np.concatenate(lons); t = np.concatenate(ts)
        order = np.argsort(t, kind="stable")
        lat, lon, t = lat[order], lon[order], t[order]

        for t0, t1, mode in labels:
            if mode not in C.MODES:       # motorcycle 等罕见类直接排除
                continue
            i0, i1 = bisect_left(t, t0 - 1e-6), bisect_right(t, t1 + 1e-6)
            if i1 - i0 < C.MIN_POINTS_RAW:
                continue
            seg_lat, seg_lon, seg_t = lat[i0:i1], lon[i0:i1], t[i0:i1]
            dur, length, max_spd = segment_stats(seg_lat, seg_lon, seg_t)
            if dur < C.MIN_DURATION_S or length < C.MIN_LENGTH_M or max_spd > C.MAX_SPEED_KMH:
                continue
            step = max(1, int(round(dur / 120)))
            if len(seg_t[::step]) < C.MIN_POINTS_120S:
                continue                  # 120s 子采样后仍 >=10 点
            seg_rows.append(dict(segment_id=sid, user_id=uid, label=mode,
                                 duration_s=dur, length_m=length, n_points=len(seg_t)))
            pt_cols.append((np.full(i1 - i0, sid), np.arange(i1 - i0), seg_lat, seg_lon, seg_t))
            sid += 1

    segs = pd.DataFrame(seg_rows)
    cols = ["segment_id", "idx", "lat", "lon", "t"]
    if pt_cols:
        pts = pd.DataFrame({c: np.concatenate(v) for c, v in zip(cols, zip(*pt_cols))})
    else:
        pts = pd.DataFrame(columns=cols)
    segs.to_csv(C.ARTIFACTS / "segments.csv", index=False)
    pts.to_csv(C.ARTIFACTS / "points.csv", index=False)

    # ---- EDA 摘要（Proposal Week 1 交付物，直接进报告 4.1）----
    print(f"users={segs.user_id.nunique()}  segments={len(segs)}")
    print("\nclass distribution:\n", segs.label.value_counts())
    print("\nsegment stats:\n", segs[["duration_s", "length_m", "n_points"]].describe().round(2))


if __name__ == "__main__":
    main()
