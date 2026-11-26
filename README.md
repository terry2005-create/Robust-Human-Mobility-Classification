# GeoLife 交通方式鲁棒分类 — 小组仓库

## 快速开始
1. 建虚拟环境并装依赖（见下「环境」）。
2. 下载 GeoLife Trajectories 1.3，解压到 `data/`，最终路径为 `data/Geolife Trajectories 1.3/Data/`。
3. `python src/run_all.py`（约 2–4 小时，主要耗时在 LSTM 训练）。

## 环境
Day 0 已验证：Windows 11 + Python 3.14.7 + RTX 3050 4GB（驱动 555.99）。

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 有 NVIDIA GPU（Part C 的 LSTM 用）：再装 CUDA 版 torch
pip install -r requirements-cuda.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
# 国内连 PyTorch 官方源慢时，改用交大镜像：
#   pip install --no-deps -f https://mirror.sjtu.edu.cn/pytorch-wheels/cu126 torch==2.14.1+cu126

python src/check_env.py      # 各库版本 + CUDA 是否可用 + 一次 LSTM 前向/反向
```
`config.DEVICE = "cuda"`，无 GPU 时 `train_lstm.py` 自动回退 cpu。注意本机实测 CPU 训练比 GPU 慢两个数量级，只建议应急。

**已知兼容性问题**：Windows + NVIDIA 555.99 驱动下，cuDNN 的 LSTM dropout 内核会在**进程退出时**返回 `0xC0000409`（训练与模型保存均正常，只是退出码非 0，会让 `run_all.py` 误判失败）。规避方式：把 `nn.LSTM(num_layers=2, dropout=0.2)` 拆成两层单层 LSTM 中间夹一个 `nn.Dropout(0.2)`（数学等价），`train_lstm.py` 与 `check_env.py` 已按此实现。升级显卡驱动到 570+ 也可能直接解决。

## 目录
- `config.py`：全部常量与实验矩阵（唯一事实来源）
- `INTERFACE.md`：四人模块接口约定（Day 0 冻结）
- `src/`：流水线各步骤脚本，文件名即执行顺序；`check_env.py` 为 Day 0 环境自检
- `artifacts/`：中间产物（CSV/npz，不入版本库，但 `user_split.csv` 与 `results_grid.csv` 需提交）
- `figures/`、`models/`：图与模型文件

## 分工
| 成员 | 部分 | 脚本 |
|---|---|---|
| A | 数据与划分 | build_segments.py, make_split.py, eda.py |
| B | 特征与统计基线 | features.py, train_baselines.py |
| C | 序列模型与扰动 | train_lstm.py, perturb.py |
| D | 评估与可视化 | evaluate_handoff.py, plot_part_d.py |

## Part A 运行说明（数据管线 + 用户级划分 + EDA）
输入：GeoLife Trajectories 1.3 解压到 `data/Geolife Trajectories 1.3/Data/`（约 1.6 GB，
不入库；`.gitignore` 已忽略 `data/`）。

```powershell
python src/build_segments.py   # ~5-10 分钟：解析 .plt + labels.txt 对齐 + 过滤 → artifacts/segments.csv, points.csv
python src/make_split.py       # 秒级：60/20/20 用户级分层划分，强制校验每个 split 含全部 7 类 → artifacts/user_split.csv
python src/eda.py              # ~1 分钟：EDA 三组图 → figures/eda_*.png
```

- **过滤规则**（`config.py` 常量，Proposal 1.3）：时长 ≥ 120 s、原始点数 ≥ 20、120 s 子采样后
  仍 ≥ 10 点、轨迹长度 ≥ 100 m、瞬时速度 ≤ 200 km/h；只保留 7 类（`config.MODES`），
  airplane / run / motorcycle 等罕见类排除。
- **划分**：按用户主导类别贪心分层（seed=42 起，自动重试直到三个 split 都含 7 类），
  `user_split.csv` 已提交进仓库，B/C/D 直接读取即可复现同一划分。
- `segments.csv`、`points.csv` 体量大（GB 级点表），不入库；需要时跑
  `build_segments.py` 重新生成，或找 A 直接拷贝 `artifacts/`。


## Part B 运行说明（统计特征 + Random Forest / XGBoost）

在仓库根目录运行。将 A 同一批交付的 `segments.csv`、`points.csv` 和 `user_split.csv` 放入 `artifacts/`。只复跑 Part B 时，安装 `requirements.txt` 中的基础依赖即可。

```powershell
python src/features.py
python src/train_baselines.py
```

- **统计特征**有 12 项。按段去掉越界 GPS 坐标和非有限的时间戳，同一时间戳保留 `idx` 最小的有效点。基于整理后的观测重算时长、距离、速度、加速度、航向、停留比例和点密度。观测不足时，无法计算的特征取 0。训练与 D 的扰动推理都调用 `src/features.py` 中的 `segment_features`。
- **训练与选型**沿用 A 的用户划分。RF 使用 `balanced_subsample`。XGBoost 比较 4 组树数、深度和学习率组合，以 dev 的七类 Macro-F1 选型，同分时看 Accuracy。固定随机种子 42。
- **D 的输入**是 `artifacts/features_test.csv` 和 `models/{rf,xgb}_clean.joblib`。模型按 `features.FEATS` 的顺序接收 12 列特征，`predict(X)` 输出原始交通方式标签。XGBoost 模型加载需使 `src/baseline_models.py` 可导入（例如直接运行 `python src/evaluate.py`）。使用仓库固定的 scikit-learn、XGBoost 和 joblib 版本。
- **结果文件**包括 `baseline_dev_metrics.csv`、`baseline_dev_candidates.csv`、`baseline_dev_per_class.csv`、`baseline_feature_importance.csv` 和 `pred_{rf,xgb}_dev_orig_n0.csv`，均输出到 `artifacts/`。预测表为 dev 集，段编号沿用 A 的 `segment_id`。D 在扰动点表上按该条件重新计算特征，按 `orig_segment_id` 找真实标签。

### 验证结果与交接

| 模型 | dev Macro-F1 | dev Accuracy |
|---|---:|---:|
| Random Forest | 0.6822 | 0.8184 |
| XGBoost（350 棵树、深度 5、学习率 0.05） | 0.6929 | 0.8222 |

三份特征表分别为 4,228 / 1,575 / 1,155 段。两个模型均已从文件重新加载并完成 1,155 段原始测试轨迹的预测，用于核对 D 的接口。测试集由 D 统一评分。XGBoost 的 dev 优势约为 0.011 Macro-F1。两模型重要性最高的都是速度均值、中位数和标准差。

本次使用 A 交付的 6,958 段。按 120 秒时间窗口重采样有 4,110 段少于 10 点，鲁棒性汇报需说明此批样本的覆盖情况。验证集仅有 2 段火车轨迹，解释逐类指标时同时报告样本数。详细核对和参数见 [Part B notebook](notebooks/B_features_and_baselines.ipynb)。
## Part C 运行说明（序列模型 + 扰动）

输入：A 的 `segments.csv` / `points.csv` / `user_split.csv`（放在 `artifacts/`）。

```powershell
python src/train_lstm.py --resample even --weighted --epochs 25 --lr 7e-4 --batch-size 64 --seed 42 --tag inv_s42
python src/perturb.py                                                       # 29 个扰动条件 -> artifacts/perturbed/
python src/predict_lstm.py --ckpt models/lstm_inv_s42.pt                     # pred_lstm_*.csv + results_lstm.csv
# 三种子集成：--ckpt models/lstm_inv_s42.pt,models/lstm_inv_s7.pt,models/lstm_inv_s13.pt
```

- 清洗规则与 Part B **完全一致**（`|lat|<=90`、同一时间戳取 `idx` 最小点）。
- 序列通道用**低漂移**表示 `[speed, 每步转角, 加速度]`（三者在 orig→120 s 下漂移 ≤1.7×）；
  不要用 `step_dist`（随采样间隔线性放大 63×，会让模型在 30/120 s 条件下崩溃，见 `docs/partC_results.md` §2.1）。
- 结果与限制：`docs/partC_results.md`。
- 本机 GPU 被锁在 210 MHz（OEM/驱动限制，功率 8 W），训练比正常慢约 10 倍；重启或换机器可能恢复。
## Part D 运行说明（正式交接评估与可视化）

Part D 使用独立入口 `src/evaluate_handoff.py` 和 `src/plot_part_d.py`，完成固定 test 集上的 29 个条件评估与可视化。LSTM 复用 C 的新版序列代码及正式 checkpoint；本交接流程不使用旧 `evaluate.py` 的 LSTM 输入通道。

### 交接包与目录

以下路径均相对仓库根目录，保留 B/C 交接包原有结构：

| 输入 | 放置位置 | D 使用的内容 |
|---|---|---|
| A 冻结的用户划分 | `artifacts/user_split.csv` | 筛选 test 用户；与 C 的副本核对 |
| B 正式交接包 | `partB/` | `models/{rf,xgb}_clean.joblib`、`src/{features,baseline_models,train_baselines}.py`、`artifacts/features_test.csv` |
| C 正式交接包 | `PartC_full/` | `README_D.md`、`data/`、`perturbed/`、`predictions/`、`results/`、`code/`、`seq/seq_test.npz`、`models/lstm_inv_s{42,7,13}.pt` |
| 已通过的 smoke 回归产物 | `artifacts/part_d_smoke/` | 保留 `results_per_run.csv` 及其中引用的 10 份预测；完整评估先复现这 10 组结果 |

模型、大型数据和 `artifacts/` 下的大部分文件被现有 `.gitignore` 忽略；在另一台机器上运行前，需要另外拷贝上述交接包及 smoke 回归产物。只查看本次分析时，使用已有的 `artifacts/part_d_full/` 即可。

### 运行评估与绘图

在仓库根目录执行以下 PowerShell 命令，使用已验证的虚拟环境：

```powershell
# 完整评估：29 条件 ×（RF、XGBoost、LSTM 三个种子）= 145 次
& "$env:USERPROFILE\.venv\Scripts\python.exe" -B .\src\evaluate_handoff.py

# 已有正式结果时，只运行这一条：读取 CSV 和已有预测，生成图表与摘要
& "$env:USERPROFILE\.venv\Scripts\python.exe" -B .\src\plot_part_d.py
```

评估每条件打印进度，不重新训练模型。所有模型按原始 `segment_id` 对齐同一批 **1,155 个测试段**，检查重复、缺失、多余 ID 和未知类别，按 `config.MODES` 固定七类计算 macro-F1 与 accuracy。LSTM 使用种子 **42、7、13**，报告均值与样本标准差（`ddof=1`）；RF/XGBoost 每条件一次，标准差留空。汇总表中的 `macro_f1_drop` 为各模型自身 clean macro-F1 减去当前分数，保留负值。

### 查看结果与 notebook

正式结果统一保存于 [`artifacts/part_d_full/`](artifacts/part_d_full/)，原 smoke 产物保留：

| 产物 | 位置 |
|---|---|
| 145 行逐次结果、87 行模型汇总 | `results_per_run.csv`、`results_summary.csv` |
| 逐类 F1 与测试样本数 | `per_class_per_run.csv`、`per_class_summary.csv`、`class_support.csv` |
| 两组五面板折线图 | `f1_sampling.png`、`f1_noise.png` |
| 七类热力图、归一化混淆矩阵 | `heatmap_per_class_xgb.png`、`confusion_clean_vs_high_perturbation.png` |
| dropout/outlier 匹配对照 | `dropout_outlier_summary.csv`、`dropout_outlier_table.png` |
| 输入、回归和 C 结果核对 | `input_manifest.csv`、`smoke_regression.csv`、`c_report_comparison.csv`、`validation.json` |
| 报告/Poster 结论 | [part_d_results_summary.md](artifacts/part_d_full/part_d_results_summary.md) |

本次结果中，热力图展示 29 条件平均 macro-F1 最高的 XGBoost；混淆矩阵比较 clean 与主网格三模型平均分最低的共同条件 `orig_n50`。选择规则见 `visualization_selection.json`。D 与 C 原汇总的五项微小差异已保留在核对表及摘要中，不将 D 复算值替换为 C 数字。

小组 Part D notebook 为 [`notebooks/D_evaluation.ipynb`](notebooks/D_evaluation.ipynb)。它直接读取已有 CSV，展示条件清单、核心指标、五张图、补充扰动对照、类别分析、C 结果核对与结论，不运行模型推理。Notebook 已保存执行输出，可直接打开查看；逐格重跑需可用的 Python/Jupyter 内核，以及现有 `artifacts/part_d_full/` 结果包。

