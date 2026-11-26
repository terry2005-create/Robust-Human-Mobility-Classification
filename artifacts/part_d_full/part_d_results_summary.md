# Part D 可视化与结果摘要

全部图表直接读取已完成的正式评估：29 条件、145 次结果、固定七类、同一批 1,155 个测试段。未加载模型、未重新生成预测。

## 要求与展示选择

- INTERFACE.md §8–9：保留采样、噪声、dropout/outlier 条件字段及 macro-F1/accuracy。
- Proposal §4.3（来源：C:\Users\x1810\Desktop\3111project\Group_13Proposal_refined.pdf）与工作表 Part D Day 14–16（C:\Users\x1810\Desktop\3111project\16天工作表.md）：两组折线、最佳模型逐类热力图、clean/最差条件归一化混淆矩阵和补充扰动。
- 按本次要求，图和新增表统一放在 artifacts/part_d_full/；沿用 f1_sampling、f1_noise、heatmap、confusion 命名，不覆盖已有评估表。
- 热力图按原 evaluate.py 的条件平均规则选择 XGBoost。29 条件均值 0.436048；25 格主网格均值 0.421426 也最高。这是描述性展示选择，不是用 test 重新选训练参数。
- 共同高扰动选择：25 格中三个模型宏 F1 同权平均最低的 orig_n50，平均为 0.085894；所有模型使用这一条件。
- LSTM 曲线为种子 42、7、13 的均值 ± 样本标准差（ddof=1）；RF/XGBoost 为单次结果，没有误差棒。混淆矩阵按真实类逐行归一化，LSTM 先逐种子计算，再平均三个归一化矩阵。

## 可用于报告或 Poster 的五条发现

1. **绝对表现与总体表现应区分。** clean 上 RF 的 macro-F1 最高，为 0.6600，XGBoost 为 0.6224，LSTM 为 0.4683 ± 0.0393。主网格平均由 XGBoost 领先（0.4214），RF/LSTM 为 0.3619/0.3373；XGBoost 在 25 格中赢得 21 格。
2. **相对自身 clean 的平均下降最少的是 LSTM，但并非每个条件都最稳。** 主网格平均分数下降：LSTM 0.1310（27.97%），XGBoost 0.2010（32.29%），RF 0.2980（45.16%）。仅稀疏采样到 120 s、零噪声时，XGBoost 的下降 0.1407 小于 LSTM 的 0.1526。分数下降单位是 F1；括号为除以各自 clean 分数后的百分比，二者不混用。
3. **排序会随条件变化。** clean 为 RF > XGBoost > LSTM；主网格中 LSTM 只在 s10_n20、s10_n50、s30_n50 三格最高，分别为 0.3609、0.1577、0.3211。例如 30 s/50 m 下 LSTM 为 0.3211 ± 0.1023，XGBoost/RF 为 0.3048/0.2430；原始采样/50 m 时 LSTM 却仅 0.0339，因此不能把序列模型概括为普遍更抗噪。
4. **类别脆弱性取决于对照范围。** 在所选 XGBoost 的 25 格平均中，下降最大的三类如下；共同最差条件下 bike 和 bus 均降至 F1=0。

| 类别 | 测试段数 | Clean F1 | 25 格平均 F1 | 平均下降 |
|---|---:|---:|---:|---:|
| bus | 184 | 0.8049 | 0.2370 | 0.5680 |
| bike | 379 | 0.9153 | 0.6186 | 0.2967 |
| taxi | 50 | 0.4894 | 0.2081 | 0.2812 |

5. **附加扰动并非一致降低分数。** 以 30 s/0 m、关闭扰动为对照：30% dropout 后 RF 从 0.4737 升至 0.5272（提升 0.0534），XGBoost 和 LSTM 则下降 0.0583/0.0124。1% 离群点使 XGBoost 下降 0.0522、LSTM 下降 0.0029。这些是本次固定扰动实现的描述性结果，不代表统计显著性或普遍规律。

## 样本数与解释限制

walk 470、bike 379、car 48、taxi 50、bus 184、subway 18、train 6。train 仅 6 段，F1 对极少数预测很敏感；不应因某些格子上升就认定它最稳健。LSTM SD 只表示三个训练种子的变动，不是测试用户置信区间；RF/XGBoost 没有跨种子方差估计。
全部图使用 D 已落盘的真实结果。与 C 原汇总有 5 个微小差异条件（最大 macro-F1 均值差 0.00016392），详见 c_report_comparison.csv；没有将 D 结果替换为 C 数字。

## 复现

```powershell
& "$env:USERPROFILE/.venv/Scripts/python.exe" -B ./src/plot_part_d.py
```

主要文件：f1_sampling.png、f1_noise.png、heatmap_per_class_xgb.png、confusion_clean_vs_high_perturbation.png、dropout_outlier_table.png、dropout_outlier_summary.csv、model_rankings.csv、model_robustness_summary.csv、class_fragility_summary.csv、confusion_per_seed.csv、confusion_mean.csv。
