# GeoLife 交通方式鲁棒分类 — 小组仓库

## 快速开始
1. 下载 GeoLife Trajectories 1.3，解压到 `data/`，最终路径为 `data/Geolife Trajectories 1.3/Data/`。
2. `pip install pandas numpy scikit-learn xgboost torch matplotlib joblib`
3. `python src/run_all.py`（约 2–4 小时，主要耗时在 LSTM 训练）。

## 目录
- `config.py`：全部常量与实验矩阵（唯一事实来源）
- `INTERFACE.md`：四人模块接口约定（Day 0 冻结）
- `src/`：流水线各步骤脚本，文件名即执行顺序
- `artifacts/`：中间产物（CSV/npz，不入版本库，但 `user_split.csv` 与 `results_grid.csv` 需提交）
- `figures/`、`models/`：图与模型文件

## 分工
| 成员 | 部分 | 脚本 |
|---|---|---|
| A | 数据与划分 | build_segments.py, make_split.py |
| B | 特征与统计基线 | features.py, train_baselines.py |
| C | 序列模型与扰动 | train_lstm.py, perturb.py |
| D | 评估与可视化 | evaluate.py |
