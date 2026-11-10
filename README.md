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
| A | 数据与划分 | build_segments.py, make_split.py |
| B | 特征与统计基线 | features.py, train_baselines.py |
| C | 序列模型与扰动 | train_lstm.py, perturb.py |
| D | 评估与可视化 | evaluate.py |
