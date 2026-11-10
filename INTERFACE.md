# 模块间接口约定（四人必须共同遵守）

> 原则：**先定接口，再并行开发**。每个人的模块只通过 `artifacts/` 下的文件与他人交接，
> 不直接 import 别人的代码。接口在 Day 0 冻结；确需修改时在群里投票并更新本文档版本号。

版本：v1.0（冻结于 Day 0）

所有 CSV 均带表头；所有随机行为使用 `config.SEED`。

## 1. 段表 `artifacts/segments.csv`（Part A 产出，B/C/D 读取）
每个交通方式段一行。

| 列 | 类型 | 说明 |
|---|---|---|
| segment_id | int | 全局唯一编号（0..N-1） |
| user_id | int | GeoLife 用户编号 |
| label | str | 7 类之一（config.MODES） |
| duration_s | float | 段时长（秒） |
| length_m | float | 轨迹长度（米，Haversine 累加） |
| n_points | int | 原始点数 |

## 2. 点表 `artifacts/points.csv`（Part A 产出）
每个 GPS 点一行，按 (segment_id, idx) 排序。

| 列 | 类型 | 说明 |
|---|---|---|
| segment_id | int | 所属段 |
| idx | int | 段内序号（0 起） |
| lat, lon | float | 纬度、经度 |
| t | float | Unix 时间戳（秒） |

## 3. 用户划分 `artifacts/user_split.csv`（Part A 产出）

| 列 | 类型 | 说明 |
|---|---|---|
| user_id | int | |
| split | str | train / dev / test |

固定一次、seed=42，文件提交进 ZIP 以保复现。

## 4. 统计特征 `artifacts/features_{split}.csv`（Part B 产出，D 读取）
split ∈ {train, dev, test}。每段一行。

| 列 | 说明 |
|---|---|
| segment_id, label | |
| speed_mean / speed_median / speed_std / speed_max | km/h |
| acc_mean / acc_std | 加速度（m/s²，由速度差分） |
| heading_change_rate | 航向变化率（rad/s，均值） |
| stop_ratio | 速度 < 1 km/h 的点占比 |
| duration_s, length_m, displacement_m | 起终点直线距离 |
| point_density | n_points / length_m |

## 5. 序列张量 `artifacts/seq_{split}.npz`（Part C 产出，D 读取）
`np.load` 后含：`X` (N, L, 3) float32 — 每步 [speed_kmh, d_heading, step_dist_m]，
长度截断/填充到 L=200；`mask` (N, L) bool；`y` (N,) 类别索引（对照 config.MODS）；
`segment_ids` (N,)。

## 6. 扰动点表 `artifacts/perturbed/points_test_s{interval}_n{sigma}.csv`（Part C 产出，D 读取）
与点表同结构（segment_id 在新文件中从 0 重排并给出 `orig_segment_id` 列），
interval ∈ {orig,10,30,60,120}，sigma ∈ {0,5,10,20,50}。
30s 条件下的附加扰动单独存：`_drop{p}`、`_outlier`。

## 7. 预测结果 `artifacts/pred_{model}_{condition}.csv`（B/C 产出，D 读取）
model ∈ {rf, xgb, lstm}；condition 同扰动命名。

| 列 | 说明 |
|---|---|
| segment_id | 与扰动文件一致 |
| y_true, y_pred | 类别名 |

## 8. 结果汇总 `artifacts/results_grid.csv`（Part D 产出）

| 列 | 说明 |
|---|---|
| model, interval_s, noise_m, dropout_p, outlier | 实验条件 |
| macro_f1, accuracy | 主/次指标 |

## 9. 汇报产物
- 图统一存 `figures/`，命名 `{编号}_{描述}.png`（f1_sampling、f1_noise、heatmap、confusion）。
- 每人在自己 Part 的 notebook 里记录参数与单次结果，汇总时合并进报告第 4 章。
