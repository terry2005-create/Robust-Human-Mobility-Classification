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
| D | 评估与可视化 | evaluate.py |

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
