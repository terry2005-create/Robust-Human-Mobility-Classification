"""Plot and summarize the existing Part D results; never load or infer models.

From repository root, PowerShell:
    & "$env:USERPROFILE/.venv/Scripts/python.exe" -B ./src/plot_part_d.py
Inputs and all generated artifacts: artifacts/part_d_full/.
"""

import ast
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "3111project-matplotlib-demo"))
sys.dont_write_bytecode = True
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "part_d_full"
MODELS = ["rf", "xgb", "lstm"]
NAMES = {"rf": "Random Forest", "xgb": "XGBoost", "lstm": "LSTM"}
COLORS = {"rf": "#2166AC", "xgb": "#D97706", "lstm": "#238B45"}
MARKERS = {"rf": "o", "xgb": "s", "lstm": "^"}
INTERVALS = [-1, 10, 30, 60, 120]
INTERVAL_NAMES = ["Original", "10 s", "30 s", "60 s", "120 s"]
NOISES = [0, 5, 10, 20, 50]
MODES = None
FIGURES = []


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_csv(frame, name):
    frame = frame.copy()
    for column in ("interval_s", "seed"):
        if column in frame:
            frame[column] = pd.array(frame[column], dtype="Int64")
    frame.to_csv(OUT / name, index=False)


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def save_figure(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    pixels = plt.imread(path)
    if pixels.ndim != 3 or min(pixels.shape[:2]) == 0:
        raise ValueError(f"Invalid generated PNG: {path}")
    FIGURES.append(dict(file=name, width=int(pixels.shape[1]), height=int(pixels.shape[0])))
    print(f"FIGURE {name}: {pixels.shape[1]} x {pixels.shape[0]}", flush=True)


def format_f1(row, decimals=4):
    value = f"{row.macro_f1_mean:.{decimals}f}"
    if row.model == "lstm":
        value += f" ± {row.macro_f1_std:.{decimals}f}"
    return value


def load_inputs():
    global MODES
    config = ast.parse((ROOT / "config.py").read_text(encoding="utf-8"))
    MODES = next(ast.literal_eval(node.value) for node in config.body if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id == "MODES" for target in node.targets))
    files = {name: OUT / name for name in (
        "results_summary.csv", "results_per_run.csv", "per_class_summary.csv",
        "per_class_per_run.csv", "truth_test.csv", "class_support.csv",
        "validation.json", "condition_manifest.csv", "c_report_comparison.csv")}
    frames = {name: pd.read_csv(path) for name, path in files.items() if path.suffix == ".csv"}
    summary = frames["results_summary.csv"]
    runs = frames["results_per_run.csv"]
    per_class = frames["per_class_summary.csv"]
    per_run_class = frames["per_class_per_run.csv"]
    truth = frames["truth_test.csv"].set_index("segment_id")
    if [len(summary), len(runs), len(per_class), len(per_run_class)] != [87, 145, 609, 1015]:
        raise ValueError("Existing evaluation tables have unexpected row counts")
    if len(truth) != 1155 or not truth.index.is_unique or not truth.label.isin(MODES).all():
        raise ValueError("Expected exactly 1155 unique labeled test IDs")
    if summary.duplicated(["model", "condition"]).any() or set(summary.model) != set(MODELS):
        raise ValueError("Duplicate or unexpected model/condition summary rows")
    if not summary.n_samples.eq(1155).all() or not runs.n_samples.eq(1155).all():
        raise ValueError("All evaluations must contain 1155 samples")
    support = truth.label.value_counts().reindex(MODES)
    delivered_support = frames["class_support.csv"].set_index("label").support.reindex(MODES)
    np.testing.assert_array_equal(support, delivered_support)
    if not per_class.support.eq(per_class.label.map(support)).all():
        raise ValueError("Per-class support differs from test truth")
    if not per_class.f1_mean.between(0, 1).all() or not summary.macro_f1_mean.between(0, 1).all():
        raise ValueError("F1 values outside [0, 1]")
    grid = summary[summary.dropout_p.eq(0) & summary.outlier.eq(False)].copy()
    grid["sampling_order"] = grid.interval_s.fillna(-1).astype(int)
    if len(grid) != 75:
        raise ValueError("Expected 25 grid conditions per model")
    expected_cells = {(iv, noise) for iv in INTERVALS for noise in NOISES}
    for model in MODELS:
        data = grid[grid.model == model]
        if set(zip(data.sampling_order, data.noise_m)) != expected_cells or len(data) != 25:
            raise ValueError(f"Missing/duplicate 5x5 grid cells: {model}")
    for row in summary.itertuples():
        group = runs[runs.model.eq(row.model) & runs.condition.eq(row.condition)]
        expected = 3 if row.model == "lstm" else 1
        if len(group) != expected or (row.model == "lstm" and set(group.seed) != {42, 7, 13}):
            raise ValueError(f"Invalid run count/seeds: {row.model}/{row.condition}")
        np.testing.assert_allclose(row.macro_f1_mean, group.macro_f1.mean(), rtol=0, atol=1e-12)
        if row.model == "lstm":
            np.testing.assert_allclose(row.macro_f1_std, group.macro_f1.std(ddof=1), rtol=0, atol=1e-12)
        elif pd.notna(row.macro_f1_std):
            raise ValueError("Single-run tree models must not have a seed SD")
        classes = per_class[per_class.model.eq(row.model) & per_class.condition.eq(row.condition)]
        if set(classes.label) != set(MODES) or len(classes) != 7:
            raise ValueError(f"Missing/duplicate per-class rows: {row.model}/{row.condition}")
        np.testing.assert_allclose(classes.f1_mean.mean(), row.macro_f1_mean, rtol=0, atol=1e-12)
    predictions = {}
    protected = list(files.values()) + [ROOT / "config.py", ROOT / "INTERFACE.md"]
    for row in runs.itertuples():
        path = ROOT / row.prediction_file
        frame = pd.read_csv(path)
        if frame.segment_id.isna().any() or frame.segment_id.duplicated().any():
            raise ValueError(f"Null/duplicate prediction IDs: {path}")
        if set(frame.segment_id) != set(truth.index):
            raise ValueError(f"Missing/extra test IDs: {path}")
        frame = frame.set_index("segment_id").loc[truth.index]
        if not frame.y_true.eq(truth.label).all() or not frame.y_pred.isin(MODES).all():
            raise ValueError(f"Unknown labels or truth mismatch: {path}")
        key = (row.model, row.condition, None if pd.isna(row.seed) else int(row.seed))
        if key in predictions:
            raise ValueError(f"Duplicate prediction run: {key}")
        predictions[key] = frame
        protected.append(path)
    print("PASS existing data: 87 summaries, 145 prediction sets x 1155 IDs, 609 per-class rows; no model inference", flush=True)
    return summary, runs, per_class, grid, truth, support, predictions, protected


def select_display_model_and_condition(summary, grid):
    # Same descriptive selection rule as original evaluate.py: mean across conditions.
    means = summary.groupby("model").macro_f1_mean.mean().sort_values(ascending=False)
    selected = means.index[0]
    pooled = grid.groupby("condition", as_index=False).agg(
        mean_macro_f1=("macro_f1_mean", "mean"), model_count=("model", "nunique"),
        interval_s=("interval_s", "first"), noise_m=("noise_m", "first"))
    if not pooled.model_count.eq(3).all():
        raise ValueError("Common high-perturbation selection requires all three models")
    pooled["sampling_order"] = pooled.interval_s.fillna(-1)
    pooled = pooled.sort_values(["mean_macro_f1", "sampling_order", "noise_m"])
    high = pooled.iloc[0].condition
    save_csv(pooled, "common_condition_scores.csv")
    selection = dict(
        heatmap_model=selected,
        heatmap_rule="Maximum unweighted mean macro-F1 across all 29 conditions, as in original evaluate.py; descriptive test visualization only, no training/model selection",
        all29_model_means={model: float(value) for model, value in means.items()},
        grid25_model_means={model: float(value) for model, value in grid.groupby("model").macro_f1_mean.mean().items()},
        high_condition=high,
        high_condition_rule="Minimum mean macro-F1 across the same three models over the 25 sampling/noise grid cells; ties by Original/10/30/60/120 then noise ascending",
        high_condition_mean_macro_f1=float(pooled.iloc[0].mean_macro_f1),
        clean_condition="orig_n0", lstm_std_ddof=1,
        confusion_rule="Normalize each seed matrix by true-class count, then average normalized matrices across the three LSTM seeds",
    )
    write_json("visualization_selection.json", selection)
    return selected, high, selection


def plot_lines(grid, by_noise):
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.8), sharey=True)
    legend = {}
    for panel, ax in enumerate(axes):
        if by_noise:
            data = grid[grid.noise_m.eq(NOISES[panel])]
            title = f"Noise σ = {NOISES[panel]} m"
        else:
            data = grid[grid.sampling_order.eq(INTERVALS[panel])]
            title = f"Sampling: {INTERVAL_NAMES[panel]}"
        for model in MODELS:
            subset = data[data.model.eq(model)].sort_values("sampling_order" if by_noise else "noise_m")
            xs = np.arange(5) if by_noise else subset.noise_m.to_numpy()
            values = subset.macro_f1_mean.to_numpy()
            name = NAMES[model] if model != "lstm" else "LSTM mean ± SD (3 seeds)"
            style = dict(color=COLORS[model], marker=MARKERS[model], linewidth=1.8,
                         markersize=5, label=name)
            if model == "lstm":
                handle = ax.errorbar(xs, values, yerr=subset.macro_f1_std.to_numpy(), capsize=3, **style)
            else:
                handle, = ax.plot(xs, values, **style)
            legend[name] = handle
        if by_noise:
            ax.set_xticks(range(5), INTERVAL_NAMES, rotation=25, ha="right")
            ax.set_xlabel("Sampling interval")
        else:
            ax.set_xticks(NOISES)
            ax.set_xlabel("Noise σ (m)")
            ax.set_xlim(-2, 52)
        ax.set_title(title, fontsize=12)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.23)
        ax.tick_params(labelsize=9)
    axes[0].set_ylabel("Macro-F1 (seven classes)")
    title = "Sampling sparsity" if by_noise else "Positioning noise"
    fig.suptitle(f"Part D | {title}: identical 1,155 test trajectories", fontsize=16, y=0.98)
    fig.legend(list(legend.values()), list(legend), loc="lower center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 0.005), fontsize=11)
    fig.subplots_adjust(left=0.045, right=0.99, top=0.84, bottom=0.25, wspace=0.16)
    save_figure(fig, "f1_sampling.png" if by_noise else "f1_noise.png")


def plot_heatmaps(per_class, selected, support, selection):
    data = per_class[per_class.model.eq(selected) & per_class.dropout_p.eq(0) & per_class.outlier.eq(False)].copy()
    data["sampling_order"] = data.interval_s.fillna(-1).astype(int)
    save_csv(data, f"heatmap_data_{selected}.csv")
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 8.6))
    for ax, label in zip(axes.flat, MODES):
        matrix = data[data.label.eq(label)].pivot(index="sampling_order", columns="noise_m", values="f1_mean")
        values = matrix.reindex(index=INTERVALS, columns=NOISES).to_numpy()
        if values.shape != (5, 5) or not np.isfinite(values).all():
            raise ValueError(f"Incomplete class heatmap: {label}")
        image = ax.imshow(values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{values[i,j]:.2f}", ha="center", va="center", fontsize=8.5,
                        color="white" if values[i,j] < 0.52 else "black")
        ax.set_xticks(range(5), NOISES)
        ax.set_yticks(range(5), INTERVAL_NAMES)
        ax.set_xlabel("Noise σ (m)")
        ax.set_ylabel("Sampling interval")
        ax.set_title(f"{label} | n = {int(support[label])}", fontsize=12)
    note = axes.flat[-1]
    note.axis("off")
    note.text(0, 0.94, f"Selected: {NAMES[selected]}", fontsize=13, weight="bold", va="top")
    note.text(0, 0.78,
              f"Best mean over 29 conditions:\n{selection['all29_model_means'][selected]:.4f} macro-F1\n"
              f"25-cell grid mean: {selection['grid25_model_means'][selected]:.4f}\n\n"
              "One single-run F1 per cell.\nShared color scale: 0 to 1.\n\n"
              "Descriptive display selection.\nTrain: only 6 test segments.",
              fontsize=10.5, va="top", linespacing=1.3)
    fig.suptitle(f"Part D | Seven-class F1 across sampling and noise: {NAMES[selected]}", fontsize=16, y=0.98)
    fig.subplots_adjust(left=0.065, right=0.92, bottom=0.08, top=0.90, hspace=0.55, wspace=0.48)
    color_axis = fig.add_axes([0.945, 0.17, 0.014, 0.66])
    fig.colorbar(image, cax=color_axis, label="Per-class F1", ticks=np.linspace(0, 1, 6))
    save_figure(fig, f"heatmap_per_class_{selected}.png")


def plot_confusions(summary, predictions, support, high, selection):
    per_seed_rows, mean_rows, means = [], [], {}
    high_row = summary[summary.condition.eq(high)].iloc[0]
    high_sampling = "Original" if pd.isna(high_row.interval_s) else f"{int(high_row.interval_s)} s"
    high_description = f"{high_sampling}, {int(high_row.noise_m)} m noise"
    for condition in ("orig_n0", high):
        for model in MODELS:
            matrices = []
            for seed in ((42, 7, 13) if model == "lstm" else (None,)):
                frame = predictions[(model, condition, seed)]
                counts = confusion_matrix(frame.y_true, frame.y_pred, labels=MODES)
                np.testing.assert_array_equal(counts.sum(axis=1), support.to_numpy())
                normalized = counts / counts.sum(axis=1, keepdims=True)
                np.testing.assert_allclose(normalized.sum(axis=1), 1, rtol=0, atol=1e-12)
                matrices.append(normalized)
                per_seed_rows.extend(dict(model=model, condition=condition, seed=seed,
                                          true_label=actual, predicted_label=predicted,
                                          count=int(counts[i,j]), normalized=float(normalized[i,j]))
                                     for i, actual in enumerate(MODES) for j, predicted in enumerate(MODES))
            stack = np.stack(matrices)
            matrix = stack.mean(axis=0)
            std = stack.std(axis=0, ddof=1) if len(matrices) > 1 else np.full((7,7), np.nan)
            means[(model, condition)] = matrix
            mean_rows.extend(dict(model=model, condition=condition, true_label=actual,
                                  predicted_label=predicted, support=int(support[actual]), n_runs=len(matrices),
                                  normalized_mean=float(matrix[i,j]), normalized_std=float(std[i,j]))
                             for i, actual in enumerate(MODES) for j, predicted in enumerate(MODES))
    save_csv(pd.DataFrame(per_seed_rows), "confusion_per_seed.csv")
    save_csv(pd.DataFrame(mean_rows), "confusion_mean.csv")
    fig, axes = plt.subplots(2, 3, figsize=(16.8, 10.6))
    for r, condition in enumerate(("orig_n0", high)):
        for c, model in enumerate(MODELS):
            ax = axes[r,c]
            matrix = means[(model, condition)]
            image = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
            for i in range(7):
                for j in range(7):
                    ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if matrix[i,j] > 0.5 else "#172033")
            row = summary[summary.model.eq(model) & summary.condition.eq(condition)].iloc[0]
            ax.set_title(f"{NAMES[model]} | macro-F1 {format_f1(row, 3)}", fontsize=11)
            ax.set_xticks(range(7), MODES, rotation=35, ha="right", fontsize=9)
            ax.set_yticks(range(7), [f"{label} (n={support[label]})" for label in MODES], fontsize=9)
            ax.set_xlabel("Predicted class")
            if c == 0:
                descriptor = "Clean: Original, 0 m" if r == 0 else f"High: {high_description}"
                ax.set_ylabel(descriptor + "\nTrue class", fontsize=10)
            else:
                ax.set_ylabel("True class")
    fig.suptitle("Part D | Row-normalized confusion matrices", fontsize=16, y=0.98)
    fig.subplots_adjust(left=0.085, right=0.91, top=0.91, bottom=0.12, wspace=0.43, hspace=0.44)
    color_axis = fig.add_axes([0.935, 0.20, 0.012, 0.62])
    fig.colorbar(image, cax=color_axis, label="Fraction within true class", ticks=np.linspace(0, 1, 6))
    fig.text(0.5, 0.025,
             f"Common high condition = {high_description} ({high}): lowest three-model mean over the 25-cell grid "
             f"({selection['high_condition_mean_macro_f1']:.4f}).\n"
             "LSTM: normalize by true class for each seed first, then average the three matrices; no seed pooling or voting.",
             ha="center", fontsize=10)
    save_figure(fig, "confusion_clean_vs_high_perturbation.png")
    return pd.DataFrame(mean_rows)


def supplement(summary):
    extra = summary[summary.dropout_p.gt(0) | summary.outlier.eq(True)]
    rows = []
    for row in extra.itertuples():
        control = summary[summary.model.eq(row.model) & summary.interval_s.eq(row.interval_s)
                          & summary.noise_m.eq(row.noise_m) & summary.dropout_p.eq(0)
                          & summary.outlier.eq(False)]
        if len(control) != 1:
            raise ValueError(f"Ambiguous matched control: {row.model}/{row.condition}")
        baseline = control.iloc[0]
        rows.append(dict(model=row.model, condition=row.condition, interval_s=row.interval_s,
                         noise_m=row.noise_m, dropout_p=row.dropout_p, outlier=row.outlier,
                         control_condition=baseline.condition, n_samples=row.n_samples, n_runs=row.n_runs,
                         macro_f1_mean=row.macro_f1_mean, macro_f1_std=row.macro_f1_std,
                         control_macro_f1_mean=baseline.macro_f1_mean, control_macro_f1_std=baseline.macro_f1_std,
                         macro_f1_drop_vs_control=baseline.macro_f1_mean-row.macro_f1_mean,
                         accuracy_mean=row.accuracy_mean, accuracy_std=row.accuracy_std,
                         control_accuracy_mean=baseline.accuracy_mean,
                         accuracy_drop_vs_control=baseline.accuracy_mean-row.accuracy_mean))
    table = pd.DataFrame(rows)
    if len(table) != 12 or table.control_condition.nunique() != 1:
        raise ValueError("Expected 12 supplemental comparisons against one matched condition")
    save_csv(table, "dropout_outlier_summary.csv")
    labels = [("s30_n0", "Control: 30 s, 0 m"), ("s30_n0_drop1", "Dropout 10%"),
              ("s30_n0_drop2", "Dropout 20%"), ("s30_n0_drop3", "Dropout 30%"),
              ("s30_n0_outlier", "Outliers: 1% at 200–500 m")]
    cells = []
    for condition, description in labels:
        values = [description]
        for model in MODELS:
            row = summary[summary.model.eq(model) & summary.condition.eq(condition)].iloc[0]
            baseline = summary[summary.model.eq(model) & summary.condition.eq("s30_n0")].iloc[0]
            values.append(format_f1(row) + f" ({baseline.macro_f1_mean-row.macro_f1_mean:+.4f})")
        cells.append(values)
    fig, ax = plt.subplots(figsize=(13.0, 4.5))
    ax.axis("off")
    tab = ax.table(cellText=cells, colLabels=["Condition", "Random Forest", "XGBoost", "LSTM mean ± SD"],
                   colWidths=[0.28, 0.20, 0.20, 0.32], cellLoc="center", bbox=[0, 0.19, 1, 0.70])
    tab.auto_set_font_size(False)
    tab.set_fontsize(10.5)
    for (r, c), cell in tab.get_celld().items():
        cell.set_edgecolor("#D8DFE7")
        if r == 0:
            cell.set_facecolor("#17324D")
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        else:
            cell.set_facecolor("#F0F5FA" if r % 2 else "white")
    fig.suptitle("Part D | Dropout and outlier controls", fontsize=16, y=0.95)
    fig.text(0.5, 0.07,
             "Parentheses: F1 drop = matched control − current; negative means improvement. All rows: 30 s, 0 m.\n"
             "LSTM: three-seed mean ± sample SD (ddof=1). Tree models: one run. Same 1,155 test segments.",
             ha="center", fontsize=10)
    fig.subplots_adjust(left=0.04, right=0.96, bottom=0.12, top=0.88)
    save_figure(fig, "dropout_outlier_table.png")
    lines = ["# Dropout/outlier matched controls", "", "F1 drop = control minus current. Negative values indicate improvement.", "",
             "| Condition | RF F1 (drop) | XGBoost F1 (drop) | LSTM mean ± SD (drop) |", "|---|---:|---:|---:|"]
    lines.extend("| " + " | ".join(row) + " |" for row in cells)
    (OUT / "dropout_outlier_summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return table


def derived_tables(summary, grid, per_class, support, high):
    model_rows = []
    for scope, frame in (("grid25", grid), ("all29", summary)):
        winners = frame.loc[frame.groupby("condition").macro_f1_mean.idxmax()].model.value_counts()
        for model in MODELS:
            group = frame[frame.model.eq(model)]
            clean = summary[summary.model.eq(model) & summary.condition.eq("orig_n0")].iloc[0]
            model_rows.append(dict(scope=scope, model=model, n_conditions=len(group),
                                   clean_macro_f1=clean.macro_f1_mean, mean_macro_f1=group.macro_f1_mean.mean(),
                                   mean_f1_drop=group.macro_f1_drop.mean(),
                                   mean_relative_drop_pct=100*group.macro_f1_drop.mean()/clean.macro_f1_mean,
                                   top_rank_conditions=int(winners.get(model,0))))
    model_table = pd.DataFrame(model_rows)
    save_csv(model_table, "model_robustness_summary.csv")
    rankings = []
    for condition, group in summary.groupby("condition", sort=False):
        group = group.copy()
        group["relative_drop_pct"] = 100*group.macro_f1_drop/group.clean_macro_f1
        order = group.sort_values("macro_f1_mean", ascending=False)
        drop_order = group.sort_values("macro_f1_drop")
        percent_order = group.sort_values("relative_drop_pct")
        rankings.append(dict(condition=condition, interval_s=group.interval_s.iloc[0], noise_m=group.noise_m.iloc[0],
                             dropout_p=group.dropout_p.iloc[0], outlier=group.outlier.iloc[0],
                             absolute_rank=" > ".join(order.model), best_absolute_model=order.model.iloc[0],
                             smallest_score_drop_model=drop_order.model.iloc[0],
                             score_drop_rank=" < ".join(drop_order.model),
                             smallest_relative_drop_pct_model=percent_order.model.iloc[0],
                             relative_drop_pct_rank=" < ".join(percent_order.model),
                             **{f"{row.model}_macro_f1": row.macro_f1_mean for row in group.itertuples()}))
    save_csv(pd.DataFrame(rankings), "model_rankings.csv")
    clean_classes = per_class[per_class.condition.eq("orig_n0")][["model", "label", "f1_mean"]].rename(columns={"f1_mean":"clean_f1"})
    degradation = per_class.merge(clean_classes, on=["model", "label"], validate="many_to_one")
    degradation["f1_drop"] = degradation.clean_f1 - degradation.f1_mean
    save_csv(degradation, "class_degradation.csv")
    classes = []
    for (model, label), group in degradation[degradation.dropout_p.eq(0) & degradation.outlier.eq(False)].groupby(["model", "label"]):
        worst = group.sort_values(["f1_mean", "condition"]).iloc[0]
        common_high = group[group.condition.eq(high)].iloc[0]
        classes.append(dict(model=model, label=label, support=int(support[label]), clean_f1=group.clean_f1.iloc[0],
                            grid25_mean_f1=group.f1_mean.mean(), grid25_mean_f1_drop=group.f1_drop.mean(),
                            common_high_condition=high, common_high_f1=common_high.f1_mean,
                            common_high_f1_drop=common_high.f1_drop,
                            class_worst_condition=worst.condition, class_worst_f1=worst.f1_mean,
                            max_f1_drop=worst.f1_drop))
    fragility = pd.DataFrame(classes)
    save_csv(fragility, "class_fragility_summary.csv")
    return model_table, fragility


def write_report(summary, grid, selected, high, selection, model_table, fragility, supplement_table):
    def value(model, condition):
        return summary[summary.model.eq(model)&summary.condition.eq(condition)].iloc[0]
    clean = {model:value(model,"orig_n0") for model in MODELS}
    avg = model_table[model_table.scope.eq("grid25")].set_index("model")
    chosen_fragility = fragility[fragility.model.eq(selected)].sort_values("grid25_mean_f1_drop", ascending=False)
    c = pd.read_csv(OUT / "c_report_comparison.csv")
    refs = c[~c.passed]
    proposal = ROOT.parent / "3111project" / "Group_13Proposal_refined.pdf"
    worksheet = ROOT.parent / "3111project" / "16天工作表.md"
    report = ["# Part D 可视化与结果摘要", "",
              "全部图表直接读取已完成的正式评估：29 条件、145 次结果、固定七类、同一批 1,155 个测试段。未加载模型、未重新生成预测。", "",
              "## 要求与展示选择", "",
              "- INTERFACE.md §8–9：保留采样、噪声、dropout/outlier 条件字段及 macro-F1/accuracy。",
              f"- Proposal §4.3（来源：{proposal}）与工作表 Part D Day 14–16（{worksheet}）：两组折线、最佳模型逐类热力图、clean/最差条件归一化混淆矩阵和补充扰动。",
              "- 按本次要求，图和新增表统一放在 artifacts/part_d_full/；沿用 f1_sampling、f1_noise、heatmap、confusion 命名，不覆盖已有评估表。",
              f"- 热力图按原 evaluate.py 的条件平均规则选择 {NAMES[selected]}。29 条件均值 {selection['all29_model_means'][selected]:.6f}；25 格主网格均值 {selection['grid25_model_means'][selected]:.6f} 也最高。这是描述性展示选择，不是用 test 重新选训练参数。",
              f"- 共同高扰动选择：25 格中三个模型宏 F1 同权平均最低的 {high}，平均为 {selection['high_condition_mean_macro_f1']:.6f}；所有模型使用这一条件。",
              "- LSTM 曲线为种子 42、7、13 的均值 ± 样本标准差（ddof=1）；RF/XGBoost 为单次结果，没有误差棒。混淆矩阵按真实类逐行归一化，LSTM 先逐种子计算，再平均三个归一化矩阵。", "",
              "## 可用于报告或 Poster 的五条发现", "",
              f"1. **绝对表现与总体表现应区分。** clean 上 RF 的 macro-F1 最高，为 {clean['rf'].macro_f1_mean:.4f}，XGBoost 为 {clean['xgb'].macro_f1_mean:.4f}，LSTM 为 {format_f1(clean['lstm'])}。主网格平均由 XGBoost 领先（{avg.loc['xgb','mean_macro_f1']:.4f}），RF/LSTM 为 {avg.loc['rf','mean_macro_f1']:.4f}/{avg.loc['lstm','mean_macro_f1']:.4f}；XGBoost 在 25 格中赢得 {int(avg.loc['xgb','top_rank_conditions'])} 格。",
              f"2. **相对自身 clean 的平均下降最少的是 LSTM，但并非每个条件都最稳。** 主网格平均分数下降：LSTM {avg.loc['lstm','mean_f1_drop']:.4f}（{avg.loc['lstm','mean_relative_drop_pct']:.2f}%），XGBoost {avg.loc['xgb','mean_f1_drop']:.4f}（{avg.loc['xgb','mean_relative_drop_pct']:.2f}%），RF {avg.loc['rf','mean_f1_drop']:.4f}（{avg.loc['rf','mean_relative_drop_pct']:.2f}%）。仅稀疏采样到 120 s、零噪声时，XGBoost 的下降 {value('xgb','s120_n0').macro_f1_drop:.4f} 小于 LSTM 的 {value('lstm','s120_n0').macro_f1_drop:.4f}。分数下降单位是 F1；括号为除以各自 clean 分数后的百分比，二者不混用。",
              f"3. **排序会随条件变化。** clean 为 RF > XGBoost > LSTM；主网格中 LSTM 只在 s10_n20、s10_n50、s30_n50 三格最高，分别为 {value('lstm','s10_n20').macro_f1_mean:.4f}、{value('lstm','s10_n50').macro_f1_mean:.4f}、{value('lstm','s30_n50').macro_f1_mean:.4f}。例如 30 s/50 m 下 LSTM 为 {format_f1(value('lstm','s30_n50'))}，XGBoost/RF 为 {value('xgb','s30_n50').macro_f1_mean:.4f}/{value('rf','s30_n50').macro_f1_mean:.4f}；原始采样/50 m 时 LSTM 却仅 {value('lstm','orig_n50').macro_f1_mean:.4f}，因此不能把序列模型概括为普遍更抗噪。",
              "4. **类别脆弱性取决于对照范围。** 在所选 XGBoost 的 25 格平均中，下降最大的三类如下；共同最差条件下 bike 和 bus 均降至 F1=0。", "",
              "| 类别 | 测试段数 | Clean F1 | 25 格平均 F1 | 平均下降 |", "|---|---:|---:|---:|---:|"]
    for row in chosen_fragility.head(3).itertuples():
        report.append(f"| {row.label} | {row.support} | {row.clean_f1:.4f} | {row.grid25_mean_f1:.4f} | {row.grid25_mean_f1_drop:.4f} |")
    def extra(model, condition):
        return supplement_table[supplement_table.model.eq(model)&supplement_table.condition.eq(condition)].iloc[0]
    report.extend(["", f"5. **附加扰动并非一致降低分数。** 以 30 s/0 m、关闭扰动为对照：30% dropout 后 RF 从 {value('rf','s30_n0').macro_f1_mean:.4f} 升至 {value('rf','s30_n0_drop3').macro_f1_mean:.4f}（提升 {-extra('rf','s30_n0_drop3').macro_f1_drop_vs_control:.4f}），XGBoost 和 LSTM 则下降 {extra('xgb','s30_n0_drop3').macro_f1_drop_vs_control:.4f}/{extra('lstm','s30_n0_drop3').macro_f1_drop_vs_control:.4f}。1% 离群点使 XGBoost 下降 {extra('xgb','s30_n0_outlier').macro_f1_drop_vs_control:.4f}、LSTM 下降 {extra('lstm','s30_n0_outlier').macro_f1_drop_vs_control:.4f}。这些是本次固定扰动实现的描述性结果，不代表统计显著性或普遍规律。", "",
                   "## 样本数与解释限制", "",
                   "walk 470、bike 379、car 48、taxi 50、bus 184、subway 18、train 6。train 仅 6 段，F1 对极少数预测很敏感；不应因某些格子上升就认定它最稳健。LSTM SD 只表示三个训练种子的变动，不是测试用户置信区间；RF/XGBoost 没有跨种子方差估计。",
                   f"全部图使用 D 已落盘的真实结果。与 C 原汇总有 {len(refs)} 个微小差异条件（最大 macro-F1 均值差 {refs.macro_f1_mean_delta.abs().max():.8f}），详见 c_report_comparison.csv；没有将 D 结果替换为 C 数字。", "",
                   "## 复现", "", "```powershell", '& "$env:USERPROFILE/.venv/Scripts/python.exe" -B ./src/plot_part_d.py', "```", "",
                   "主要文件：f1_sampling.png、f1_noise.png、heatmap_per_class_xgb.png、confusion_clean_vs_high_perturbation.png、dropout_outlier_table.png、dropout_outlier_summary.csv、model_rankings.csv、model_robustness_summary.csv、class_fragility_summary.csv、confusion_per_seed.csv、confusion_mean.csv。"])
    (OUT / "part_d_results_summary.md").write_text("\n".join(report)+"\n", encoding="utf-8")
    requirements = dict(interface=str(ROOT/"INTERFACE.md"), proposal=str(proposal), proposal_section="4.3",
                        worksheet=str(worksheet), worksheet_section="Part D Day 14-16",
                        path_override="User requested every new chart/table under artifacts/part_d_full instead of figures/",
                        sources_sha256={str(path):sha256(path) for path in (ROOT/"INTERFACE.md", proposal, worksheet) if path.exists()})
    write_json("visualization_requirements.json", requirements)


def main():
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11, "axes.spines.top":False,
                         "axes.spines.right":False, "axes.titleweight":"normal", "savefig.facecolor":"white"})
    summary, runs, per_class, grid, truth, support, predictions, protected = load_inputs()
    before = {str(path.relative_to(ROOT)):sha256(path) for path in protected}
    selected, high, selection = select_display_model_and_condition(summary, grid)
    print(f"SELECTION heatmap={selected}; common high condition={high}", flush=True)
    model_table, fragility = derived_tables(summary, grid, per_class, support, high)
    plot_lines(grid, by_noise=True)
    plot_lines(grid, by_noise=False)
    plot_heatmaps(per_class, selected, support, selection)
    cm = plot_confusions(summary, predictions, support, high, selection)
    table = supplement(summary)
    write_report(summary, grid, selected, high, selection, model_table, fragility, table)
    for path in protected:
        if sha256(path) != before[str(path.relative_to(ROOT))]:
            raise RuntimeError(f"Existing evaluation input was modified: {path}")
    np.testing.assert_allclose(cm.groupby(["model","condition","true_label"]).normalized_mean.sum(),1,rtol=0,atol=1e-12)
    write_json("visualization_validation.json", dict(
        status="passed", existing_inference_runs=145, n_test_segments=1155, models=MODELS, classes=MODES,
        heatmap_model=selected, common_high_condition=high, source_files_unchanged=True,
        n_prediction_sets_checked=len(predictions), n_summary_rows=len(summary), n_per_class_summary_rows=len(per_class),
        confusion_per_seed_rows=490, confusion_mean_rows=len(cm), supplementary_rows=len(table),
        lstm_confusion_method="mean of per-seed row-normalized matrices", lstm_std_ddof=1,
        heatmap_color_range=[0,1], confusion_color_range=[0,1], figures=FIGURES,
        input_sha256=before, plot_script_sha256=sha256(Path(__file__)),
    ))
    print(f"PASS five figures, matched controls, derived tables and result narrative -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
