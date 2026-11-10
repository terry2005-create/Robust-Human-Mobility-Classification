# -*- coding: utf-8 -*-
"""Part A — Day 2：用户级 60/20/20 分层划分（Proposal Section 2）。
分层依据：每个用户的 mode-usage 向量（各 mode 的段数），用 sklearn 的 StratifiedGroupKFold
思路实现多类分层；固定 seed，划分结果落盘供全员复现。
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

rng = np.random.default_rng(C.SEED)


def main():
    segs = pd.read_csv(C.ARTIFACTS / "segments.csv")
    users = np.array(sorted(segs.user_id.unique()))
    y_user = segs.groupby("user_id")["label"].agg(lambda s: s.value_counts().idxmax()).reindex(users)

    # 贪心分层：轮流把每个用户放入当前人数最少且该用户主导类占比最低的 split
    counts = {"train": 0, "dev": 0, "test": 0}
    class_counts = {s: pd.Series(0, index=C.MODES) for s in counts}
    quota = {"train": C.SPLIT_RATIOS[0], "dev": C.SPLIT_RATIOS[1], "test": C.SPLIT_RATIOS[2]}
    assign = {}
    order = rng.permutation(users)          # 打乱，避免按 user_id 顺序造成偏差
    for u in order:
        n_seg = (segs.user_id == u).sum()
        best, best_key = None, None
        for s in counts:
            if counts[s] + n_seg > quota[s] * len(segs) * 1.15 and counts[s] > 0:
                continue                    # 软上限，防止前面的 split 吃掉所有人
            # 目标：该用户主导类在当前 split 中最稀缺
            key = (class_counts[s][y_user[u]] / (counts[s] + 1), counts[s] / (quota[s] + 1e-9))
            if best_key is None or key < best_key:
                best, best_key = s, key
        assign[u] = best
        counts[best] += n_seg
        class_counts[best][y_user[u]] += n_seg

    out = pd.DataFrame({"user_id": users, "split": [assign[u] for u in users]})
    out.to_csv(C.ARTIFACTS / "user_split.csv", index=False)
    for s in ("train", "dev", "test"):
        u_s = out.loc[out.split == s, "user_id"]
        d = segs[segs.user_id.isin(u_s)]
        print(f"{s}: users={len(u_s)} segments={len(d)}\n", d.label.value_counts(), "\n")


if __name__ == "__main__":
    main()
