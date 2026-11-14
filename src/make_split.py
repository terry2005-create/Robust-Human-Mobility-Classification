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


def greedy_assign(segs, users, y_user, seed):
    """贪心分层：轮流把每个用户放入当前人数最少且该用户主导类占比最低的 split。"""
    rng = np.random.default_rng(seed)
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
    return assign


def split_class_table(segs, out):
    """每个 split × 类别的段数矩阵，用于验证三个 split 都含全部 7 类。"""
    d = segs.merge(out, on="user_id")
    return d.pivot_table(index="split", columns="label", values="segment_id",
                         aggfunc="count", fill_value=0).reindex(index=("train", "dev", "test"),
                                                                columns=C.MODES, fill_value=0)


def main():
    segs = pd.read_csv(C.ARTIFACTS / "segments.csv")
    users = np.array(sorted(segs.user_id.unique()))
    y_user = segs.groupby("user_id")["label"].agg(lambda s: s.value_counts().idxmax()).reindex(users)

    # 固定 seed；若某次划分不满足「每个 split 都含全部 7 类」，换 seed 重试。
    # 重试序列由 C.SEED 决定，整个过程仍完全可复现。
    MAX_TRIES = 200
    for attempt in range(MAX_TRIES):
        seed = C.SEED + attempt
        assign = greedy_assign(segs, users, y_user, seed)
        out = pd.DataFrame({"user_id": users, "split": [assign[u] for u in users]})
        table = split_class_table(segs, out)
        missing = (table == 0).any(axis=None)   # True 表示某 split 缺某类
        if not missing:
            break
    else:
        bad = (table == 0).stack()
        raise SystemExit(f"无法找到满足「三个 split 都含 7 类」的划分（seed={C.SEED}..{C.SEED + MAX_TRIES}）。"
                         f"缺类情况：\n{bad[bad].index.tolist()}\n请调整过滤阈值或分层策略。")

    out.to_csv(C.ARTIFACTS / "user_split.csv", index=False)
    print(f"split 满足 7 类全覆盖（seed={seed}，尝试第 {attempt + 1} 次成功）\n")
    for s in ("train", "dev", "test"):
        u_s = out.loc[out.split == s, "user_id"]
        d = segs[segs.user_id.isin(u_s)]
        print(f"{s}: users={len(u_s)} segments={len(d)}\n", d.label.value_counts(), "\n")
    print("per-split class table:\n", table)


if __name__ == "__main__":
    main()
