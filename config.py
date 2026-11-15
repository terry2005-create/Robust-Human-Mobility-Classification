# -*- coding: utf-8 -*-
"""全局配置：路径、随机种子、实验矩阵。
所有模块只从这里读常量，保证四人代码拼接后可复现。"""
from pathlib import Path

# ---------- 路径 ----------
ROOT = Path(__file__).resolve().parent
GEOLIFE_ROOT = ROOT / "data" / "Geolife Trajectories 1.3" / "Data"   # 指向 GeoLife 的 Data 目录
ARTIFACTS = ROOT / "artifacts"      # 中间产物（segments/split/features/predictions/results）
FIGURES = ROOT / "figures"          # 所有图统一输出到这里
MODELS = ROOT / "models"            # 训练好的模型文件
for d in (ARTIFACTS, FIGURES, MODELS):
    d.mkdir(parents=True, exist_ok=True)

# ---------- 复现性 ----------
SEED = 42

# ---------- 任务定义（Proposal Section 1） ----------
MODES = ["walk", "bike", "car", "taxi", "bus", "subway", "train"]

# 段保留条件
MIN_DURATION_S = 120
MIN_POINTS_RAW = 20
MIN_POINTS_120S = 10      # 最激进子采样(120s)后仍 >= 10 点
MIN_LENGTH_M = 100
MAX_SPEED_KMH = 200.0

# ---------- 划分（Proposal Section 2） ----------
SPLIT_RATIOS = (0.6, 0.2, 0.2)   # train / dev / test

# ---------- Part C 序列（INTERFACE §5） ----------
SEQ_LEN = 200                    # 统一序列长度（截断/填充）
SEQ_RESAMPLE = "even"            # even=全段均匀取 SEQ_LEN 步；head=只取前 SEQ_LEN 步

# ---------- 应力测试矩阵（Proposal Section 4） ----------
SAMPLING_INTERVALS_S = [None, 10, 30, 60, 120]   # None = 原始采样
NOISE_SIGMAS_M = [0, 5, 10, 20, 50]              # 高斯噪声标准差（米）
DROPOUT_PROBS = [0.1, 0.2, 0.3]                  # 仅在 30s 间隔上做
OUTLIER_PROB = 0.01                              # 仅在 30s 间隔上做
OUTLIER_RANGE_M = (200, 500)

# 设备
DEVICE = "cuda"   # train_lstm.py 用；无 GPU 时自动回退 cpu
