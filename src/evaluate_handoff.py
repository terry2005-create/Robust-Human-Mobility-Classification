"""Part D: complete 29-condition real-test handoff evaluation (no training).

Run from the repository root with the verified environment:
    & "$env:USERPROFILE/.venv/Scripts/python.exe" -B ./src/evaluate_handoff.py

All generated files live in artifacts/part_d_full; smoke outputs stay untouched.
The first two conditions must reproduce all 10 smoke runs before proceeding.
"""

import ast
import hashlib
import importlib.util
import json
import platform
import sys
import traceback
import types
from time import perf_counter
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import config as C
from evaluate_demo import score_predictions
from sklearn.metrics import precision_recall_fscore_support

OUT = ROOT / "artifacts" / "part_d_full"
SMOKE = ROOT / "artifacts" / "part_d_smoke"
PART_B = ROOT / "partB"
PART_C = ROOT / "PartC_full"
CONDITIONS = {}
AUDITS = []
INPUTS = []
RUNS = []
HASHES = {}
PER_CLASS = []
FEATURE_CALLS = {}
REGRESSION_CONDITIONS = ("orig_n0", "s30_n0")


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")


def digest(path):
    path = Path(path)
    if str(path) not in HASHES:
        with path.open("rb") as stream:
            HASHES[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    return HASHES[str(path)]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    if Path(module.__file__).resolve() != path.resolve():
        raise RuntimeError(f"Wrong module loaded: {module.__file__}, expected {path}")
    return module


def save_table(rows, name):
    frame = pd.DataFrame(rows)
    for column in ("interval_s", "seed"):
        if column in frame:
            frame[column] = pd.array(frame[column], dtype="Int64")
    frame.to_csv(OUT / name, index=False)
    return frame


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def c_literals(names):
    parsed = ast.parse((PART_C / "code" / "config.py").read_text(encoding="utf-8"))
    values = {}
    for node in parsed.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    values[target.id] = ast.literal_eval(node.value)
    if set(values) != set(names):
        raise ValueError(f"Missing C configuration constants: {set(names) - set(values)}")
    return values


def condition_key(interval_s, noise_m, dropout_p, outlier):
    return (None if pd.isna(interval_s) else int(interval_s), int(noise_m), float(dropout_p), bool(outlier))


def validate_manifest(manifest, settings):
    required = {"file", "interval_s", "noise_m", "dropout_p", "outlier"}
    if set(manifest.columns) != required:
        raise ValueError(f"Unexpected manifest columns: {list(manifest.columns)}")
    if manifest[list(required - {"interval_s"})].isna().any().any():
        raise ValueError("Null manifest parameters or filenames")
    if not manifest.outlier.map(lambda value: isinstance(value, (bool, np.bool_))).all():
        raise ValueError("Manifest outlier flags must be booleans")
    if not (manifest.noise_m % 1 == 0).all() or not (manifest.interval_s.dropna() % 1 == 0).all():
        raise ValueError("Manifest intervals/noise must be whole numbers")
    duplicated_files = manifest.loc[manifest.file.duplicated(False), "file"].tolist()
    keys = [condition_key(row.interval_s, row.noise_m, row.dropout_p, row.outlier)
            for row in manifest.itertuples()]
    duplicated_keys = [key for key in set(keys) if keys.count(key) > 1]
    expected = {(iv, noise, 0.0, False)
                for iv in settings["SAMPLING_INTERVALS_S"] for noise in settings["NOISE_SIGMAS_M"]}
    expected.update((30, 0, p, False) for p in settings["DROPOUT_PROBS"])
    expected.add((30, 0, 0.0, True))
    missing = expected - set(keys)
    extra = set(keys) - expected
    if len(expected) != 29 or len(manifest) != 29 or duplicated_files or duplicated_keys or missing or extra:
        raise ValueError(f"Invalid condition manifest: rows={len(manifest)}, "
                         f"duplicate_files={duplicated_files}, duplicate_conditions={duplicated_keys}, "
                         f"missing={sorted(missing, key=str)}, extra={sorted(extra, key=str)}")
    conditions = {}
    for row, key in zip(manifest.itertuples(), keys):
        iv, noise, dropout, outlier = key
        tag = "orig" if iv is None else f"s{iv}"
        suffix = f"_drop{int(round(dropout * 10))}" if dropout else "_outlier" if outlier else ""
        expected_file = f"points_test_{tag}_n{noise}{suffix}.csv"
        if row.file != expected_file:
            raise ValueError(f"Filename/parameter mismatch: {row.file}, expected {expected_file}")
        condition = row.file.removeprefix("points_test_").removesuffix(".csv")
        conditions[condition] = dict(interval_s=iv, noise_m=noise, dropout_p=dropout, outlier=outlier)
    return conditions


def load_conditions():
    manifest_path = PART_C / "perturbed" / "manifest.csv"
    manifest = pd.read_csv(manifest_path)
    other = pd.read_csv(PART_C / "results" / "manifest.csv")
    pd.testing.assert_frame_equal(manifest.sort_values("file").reset_index(drop=True),
                                  other.sort_values("file").reset_index(drop=True), obj="C manifests")
    settings = c_literals(("SAMPLING_INTERVALS_S", "NOISE_SIGMAS_M", "DROPOUT_PROBS"))
    conditions = validate_manifest(manifest, settings)
    expected_files = set(manifest.file)
    actual_files = {path.name for path in (PART_C / "perturbed").glob("points_test_*.csv")}
    if expected_files != actual_files:
        raise ValueError(f"Point inventory mismatch: missing={sorted(expected_files - actual_files)}, "
                         f"unexpected={sorted(actual_files - expected_files)}")
    conditions = {key: conditions[key] for key in
                  [*REGRESSION_CONDITIONS, *(key for key in conditions if key not in REGRESSION_CONDITIONS)]}
    save_table([dict(condition=key, file=f"points_test_{key}.csv", **value)
                for key, value in conditions.items()], "condition_manifest.csv")
    write_json("condition_checks.json", dict(n_conditions=29, n_sampling_noise=25, n_dropout=3,
               n_outlier=1, missing=[], duplicates=[], extra=[], manifests_equal=True,
               point_files_complete=True, passed=True))
    print("PASS condition inventory: 25 sampling/noise + 3 dropout + 1 outlier; no missing/duplicate conditions", flush=True)
    return conditions


def audit_ids(frame, expected, context, source, id_column="segment_id"):
    actual = pd.Index(frame[id_column])
    expected = pd.Index(expected)
    duplicates = actual[actual.duplicated()].unique().tolist()
    missing = expected.difference(actual).tolist()
    extra = actual.difference(expected).tolist()
    nulls = int(actual.isna().sum())
    record = dict(context=context, source=str(source), n_rows=len(frame),
                  n_unique=actual.nunique(), expected=len(expected), null_ids=nulls,
                  duplicate_ids=json.dumps(duplicates), missing_ids=json.dumps(missing),
                  extra_ids=json.dumps(extra), passed=not (duplicates or missing or extra or nulls))
    AUDITS.append(record)
    save_table(AUDITS, "id_checks.csv")
    if not record["passed"]:
        raise ValueError(f"{context} | {source}: {record}")


def score(truth, predictions, context, source):
    audit_ids(predictions, truth.segment_id, context, source)
    for col in ("y_true", "y_pred"):
        invalid = predictions.loc[~predictions[col].isin(C.MODES), ["segment_id", col]]
        if not invalid.empty:
            raise ValueError(f"{context} | {source}: unknown/null classes: {invalid.to_dict('records')}")
    aligned = predictions.set_index("segment_id").loc[truth.segment_id]
    wrong = aligned.y_true.to_numpy() != truth.label.to_numpy()
    if wrong.any():
        details = aligned.loc[wrong, ["y_true", "y_pred"]].reset_index().to_dict("records")
        raise ValueError(f"{context} | {source}: y_true differs from frozen truth: {details}")
    metrics = score_predictions(truth, predictions, labels=C.MODES)
    shuffled = score_predictions(
        truth, predictions.sample(frac=1, random_state=C.SEED), labels=C.MODES
    )
    if metrics != shuffled:
        raise AssertionError(f"{context}: scores changed after prediction row shuffle")
    return metrics


def load_truth():
    a_path = ROOT / "artifacts" / "user_split.csv"
    c_path = PART_C / "data" / "user_split.csv"
    a = pd.read_csv(a_path)
    c = pd.read_csv(c_path)
    for source, split in ((a_path, a), (c_path, c)):
        if split.user_id.duplicated().any() or split.isna().any().any():
            raise ValueError(f"Ambiguous/null user assignments: {source}")
        if set(split.split) != {"train", "dev", "test"}:
            raise ValueError(f"Unexpected split names: {source}")
    pd.testing.assert_frame_equal(
        a.sort_values("user_id").reset_index(drop=True),
        c.sort_values("user_id").reset_index(drop=True), obj="A/C frozen user splits",
    )
    segments = pd.read_csv(PART_C / "data" / "segments.csv")
    if segments.segment_id.duplicated().any() or not segments.label.isin(C.MODES).all():
        raise ValueError("C segments contains duplicate IDs or unknown labels")
    if set(segments.user_id) != set(a.user_id):
        raise ValueError("Segments and user split do not contain the same users")
    truth = segments.loc[segments.user_id.isin(a.loc[a.split == "test", "user_id"]),
                         ["segment_id", "user_id", "label"]].sort_values("segment_id")
    truth = truth.reset_index(drop=True)
    if len(truth) != 1155 or truth.segment_id.nunique() != 1155:
        raise ValueError(f"Expected 1155 unique test segments, got {len(truth)}")
    truth.to_csv(OUT / "truth_test.csv", index=False)
    truth.label.value_counts().reindex(C.MODES).rename_axis("label").rename("support").reset_index().to_csv(
        OUT / "class_support.csv", index=False)
    print(f"PASS frozen A/C splits: {len(a)} users, {truth.user_id.nunique()} test users, "
          f"{len(truth)} unique test IDs", flush=True)
    return truth


def load_points(condition, truth):
    source = PART_C / "perturbed" / f"points_test_{condition}.csv"
    points = pd.read_csv(source)
    required = ["segment_id", "orig_segment_id", "idx", "lat", "lon", "t"]
    if set(required).difference(points.columns):
        raise ValueError(f"Missing point columns: {source}")
    if points[["segment_id", "orig_segment_id", "idx"]].isna().any().any():
        raise ValueError(f"Null point keys: {source}")
    mapping = points[["segment_id", "orig_segment_id"]].drop_duplicates()
    if mapping.segment_id.duplicated().any() or mapping.orig_segment_id.duplicated().any():
        raise ValueError(f"Mapping is not one-to-one: {source}: {mapping.to_dict('records')}")
    audit_ids(mapping, truth.segment_id, f"points/{condition}", relative(source), "orig_segment_id")
    if points.duplicated(["segment_id", "idx"]).any():
        raise ValueError(f"Duplicate (segment_id, idx) point keys: {source}")
    print(f"PASS {condition}: {len(points):,} points, {len(mapping)} mapped test IDs", flush=True)
    return points, mapping.set_index("segment_id").orig_segment_id, source


def global_predictions(local_ids, predicted_labels, mapping, truth):
    ids = pd.Series(local_ids).map(mapping)
    return pd.DataFrame({"segment_id": ids.to_numpy(),
                         "y_true": ids.map(truth.set_index("segment_id").label).to_numpy(),
                         "y_pred": predicted_labels})


def reference_predictions(condition, mapping):
    source = PART_C / "predictions" / f"pred_lstm_{condition}.csv"
    frame = pd.read_csv(source)
    audit_ids(frame, mapping.index, f"C-handoff-local/{condition}", relative(source))
    frame["segment_id"] = frame.segment_id.map(mapping)
    return frame, source


def c_inference_module(checkpoint_config):
    # C's source imports a module named config. Use its actual literal settings,
    # without executing config.py's directory-creation side effects in the handoff.
    values = c_literals(("MODES", "SEQ_LEN", "SEQ_RESAMPLE"))
    if values["MODES"] != C.MODES or values["SEQ_LEN"] != checkpoint_config["seq_len"]:
        raise ValueError("C config, root class mapping, and checkpoint disagree")
    settings = types.ModuleType("config")
    settings.__dict__.update(vars(C))
    settings.__dict__.update(values)
    with patch.dict(sys.modules, {"config": settings}):
        sequence = load_module("_part_d_c_train_lstm", PART_C / "code" / "src" / "train_lstm.py")
        # predict_proba is reused verbatim; its train_lstm import must resolve to C.
        with patch.dict(sys.modules, {"train_lstm": sequence}):
            predictor = load_module("_part_d_c_predict_lstm", PART_C / "code" / "src" / "predict_lstm.py")
    if sequence.CHANNEL_VERSION != checkpoint_config["channels"]:
        raise ValueError("C sequence code and checkpoint channels disagree")
    return sequence, predictor


def record_run(model, condition, seed, metrics, prediction_file, source, checkpoint=None, code=None):
    common = dict(model=model, condition=condition, **CONDITIONS[condition], seed=seed, n_samples=1155)
    RUNS.append({**common, **metrics, "prediction_file": relative(prediction_file)})
    save_table(RUNS, "results_per_run.csv")
    paths = {"points_file": source, "code_file": code}
    if checkpoint is not None:
        paths["checkpoint_file"] = checkpoint
    INPUTS.append({**common, "prediction_file": relative(prediction_file),
                   **{key: relative(path) for key, path in paths.items()},
                   **{key + "_sha256": digest(path) for key, path in paths.items()}})
    save_table(INPUTS, "input_manifest.csv")
    predictions = pd.read_csv(prediction_file)
    precision, recall, f1, support = precision_recall_fscore_support(
        predictions.y_true, predictions.y_pred, labels=C.MODES, zero_division=0)
    PER_CLASS.extend({**common, "label": label, "precision": float(p), "recall": float(r),
                      "f1": float(f), "support": int(n)}
                     for label, p, r, f, n in zip(C.MODES, precision, recall, f1, support))
    save_table(PER_CLASS, "per_class_per_run.csv")
    print(f"SCORE {condition} {model} seed={seed}: F1={metrics['macro_f1']:.9f}, "
          f"accuracy={metrics['accuracy']:.9f}", flush=True)


def lstm_inference(seed, condition, points, mapping, source, truth, sequence, predictor, checkpoint, arrays=None):
    import torch

    checkpoint_path = PART_C / "models" / f"lstm_inv_s{seed}.pt"
    cfg = checkpoint["config"]
    if cfg["seed"] != seed or cfg["modes"] != C.MODES or cfg["channels"] != sequence.CHANNEL_VERSION:
        raise ValueError(f"Checkpoint metadata mismatch: {checkpoint_path}: {cfg}")
    if cfg["seq_len"] != sequence.L or cfg["resample"] != "even":
        raise ValueError(f"Sequence settings mismatch: {checkpoint_path}: {cfg}")
    ids = np.sort(points.segment_id.unique())
    if arrays is None:
        arrays = sequence.build_sequences(points, ids, cfg["resample"])
    X, mask, _ = arrays
    mu = np.asarray(checkpoint["mu"], dtype=np.float32)
    sd = np.asarray(checkpoint["sd"], dtype=np.float32)
    if not np.isfinite(mu).all() or not np.isfinite(sd).all() or (sd <= 0).any():
        raise ValueError(f"Invalid stored train normalization: {checkpoint_path}")
    normalized = ((X - mu) / sd).astype(np.float32)
    if not np.isfinite(normalized).all():
        raise ValueError(f"Nonfinite normalized sequence: {condition}/{seed}")
    model = sequence.LSTMNet()
    model.load_state_dict(checkpoint["state"], strict=True)
    model.eval()
    # Use C's official default batch size as well as its exact inference function.
    probabilities = predictor.predict_proba([model], normalized, mask, "cpu", batch=512)
    pred = global_predictions(ids, np.asarray(cfg["modes"])[probabilities.argmax(1)], mapping, truth)
    destination = OUT / f"pred_lstm_s{seed}_{condition}.csv"
    pred.to_csv(destination, index=False)
    metrics = score(truth, pred, f"lstm/{condition}/seed={seed}", relative(destination))
    record_run("lstm", condition, seed, metrics, destination, source, checkpoint_path,
               PART_C / "code" / "src" / "train_lstm.py")
    return pred, metrics, probabilities


def seed13_gate(condition, predictions, metrics, mapping, truth, probabilities=None):
    reference, source = reference_predictions(condition, mapping)
    ref_metrics = score(truth, reference, f"C-handoff/{condition}", relative(source))
    left = predictions.set_index("segment_id").loc[truth.segment_id]
    right = reference.set_index("segment_id").loc[truth.segment_id]
    mismatch = (left.y_true != right.y_true) | (left.y_pred != right.y_pred)
    record = dict(condition=condition, seed=13, n_samples=len(predictions),
                  reference_file=relative(source), n_different=int(mismatch.sum()),
                  macro_f1=metrics["macro_f1"], reference_macro_f1=ref_metrics["macro_f1"],
                  macro_f1_delta=metrics["macro_f1"] - ref_metrics["macro_f1"],
                  accuracy_delta=metrics["accuracy"] - ref_metrics["accuracy"])
    if mismatch.any():
        differences = left.loc[mismatch].copy()
        differences["handoff_y_pred"] = right.loc[mismatch, "y_pred"]
        if probabilities is not None:
            order = pd.Index(predictions.segment_id).get_indexer(differences.index)
            for column, label in enumerate(C.MODES):
                differences[f"probability_{label}"] = probabilities[order, column]
            sorted_p = np.sort(probabilities[order], axis=1)
            differences["top_two_probability_margin"] = sorted_p[:, -1] - sorted_p[:, -2]
        differences.to_csv(OUT / f"seed13_differences_{condition}.csv")
    if condition == "orig_n0":
        # C also supplies clean predictions in original A IDs and its cached input.
        clean_path = PART_C / "predictions" / "pred_lstm_test_orig_n0.csv"
        clean = pd.read_csv(clean_path)
        score(truth, clean, "C-clean-original-IDs", relative(clean_path))
        clean = clean.set_index("segment_id").loc[truth.segment_id]
        record["clean_csv_n_different"] = int((left.y_pred != clean.y_pred).sum())
        if abs(metrics["macro_f1"] - 0.432522) > 0.0000005:
            raise ValueError(f"seed 13 did not reproduce rounded clean F1=0.432522: {record}")
    return record


def compare_clean_sequences(points, mapping, sequence):
    # Verify the official orig_n0 points actually reproduce C's clean input cache.
    cache_path = PART_C / "seq" / "seq_test.npz"
    local_ids = np.sort(points.segment_id.unique())
    X, mask, _ = sequence.build_sequences(points, local_ids, "even")
    with np.load(cache_path) as cache:
        original_ids = mapping.loc[local_ids].to_numpy()
        audit_ids(pd.DataFrame({"segment_id": cache["segment_ids"]}), original_ids,
                  "C-clean-sequence-cache", relative(cache_path))
        order = pd.Index(cache["segment_ids"]).get_indexer(original_ids)
        np.testing.assert_array_equal(mask, cache["mask"][order])
        np.testing.assert_allclose(X, cache["X"][order], rtol=1e-6, atol=1e-6)
        labels = np.asarray(C.MODES)[cache["y"][order]]
        return dict(cache_file=relative(cache_path), n_samples=len(local_ids),
                    max_abs_X_difference=float(np.max(np.abs(X - cache["X"][order]))),
                    masks_equal=True, labels=labels)


def diagnose_reference_difference(condition, predictions, probabilities, arrays, checkpoint,
                                  sequence, predictor):
    """Record reproducible evidence without substituting any handoff predictions."""
    import torch

    differences = pd.read_csv(OUT / f"seed13_differences_{condition}.csv")
    order = pd.Index(predictions.segment_id).get_indexer(differences.segment_id)
    X, mask, _ = arrays
    normalized = ((X - np.asarray(checkpoint["mu"], dtype=np.float32)) /
                  np.asarray(checkpoint["sd"], dtype=np.float32)).astype(np.float32)
    model = sequence.LSTMNet()
    model.load_state_dict(checkpoint["state"], strict=True)
    model.eval()
    batch128 = predictor.predict_proba([model], normalized, mask, "cpu", batch=128)
    previous = torch.backends.mkldnn.enabled
    try:
        torch.backends.mkldnn.enabled = False
        native = predictor.predict_proba([model], normalized[order], mask[order], "cpu", batch=128)
    finally:
        torch.backends.mkldnn.enabled = previous
    records = []
    for position, (row, local) in enumerate(zip(differences.itertuples(), order)):
        records.append(dict(
            segment_id=int(row.segment_id), y_true=row.y_true, handoff_y_pred=row.handoff_y_pred,
            cpu_batch512_prediction=C.MODES[int(probabilities[local].argmax())],
            cpu_batch128_prediction=C.MODES[int(batch128[local].argmax())],
            cpu_native_prediction=C.MODES[int(native[position].argmax())],
            cpu_batch512_probabilities=dict(zip(C.MODES, probabilities[local].astype(float).tolist())),
            cpu_native_probabilities=dict(zip(C.MODES, native[position].astype(float).tolist())),
            normalized_input_max_abs=float(np.abs(normalized[local]).max()),
            top_two_probability_margin=float(np.sort(probabilities[local])[-1] - np.sort(probabilities[local])[-2]),
        ))
    write_json(f"reference_diagnostic_{condition}.json", dict(
        condition=condition, seed=13, device="cpu", torch_version=torch.__version__,
        cuda_available=torch.cuda.is_available(),
        batch128_vs512_different_predictions=int((batch128.argmax(1) != probabilities.argmax(1)).sum()),
        observations=records,
        interpretation="Current CPU inference is stable under batch-size and CPU-backend changes. "
                       "The handoff class differs on these boundary samples. C documents GPU inference; "
                       "its per-sample logits and exact prediction-generation environment were not supplied, "
                       "so device/version numerical differences are a hypothesis, not a verified cause.",
    ))


def baseline_runs(condition, points, mapping, source, truth, b_features, models):
    FEATURE_CALLS[condition] = FEATURE_CALLS.get(condition, 0) + 1
    if FEATURE_CALLS[condition] != 1:
        raise RuntimeError(f"B features must be computed exactly once: {condition}")
    values = [b_features.segment_features(group) for _, group in points.groupby("segment_id", sort=True)]
    ids = np.sort(points.segment_id.unique())
    frame = pd.DataFrame(values, columns=b_features.FEATS, index=ids)
    frame.index = mapping.loc[frame.index].to_numpy()
    frame.index.name = "segment_id"
    audit_ids(frame.reset_index(), truth.segment_id, f"features/{condition}", str(source))
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"Nonfinite B features: {source}")
    frame.to_csv(OUT / f"features_{condition}.csv")
    if condition == "orig_n0":
        reference_path = PART_B / "artifacts" / "features_test.csv"
        reference = pd.read_csv(reference_path).set_index("segment_id")
        audit_ids(reference.reset_index(), truth.segment_id, "B-clean-feature-reference", relative(reference_path))
        expected = reference.loc[frame.index, b_features.FEATS].to_numpy(dtype=float)
        np.testing.assert_allclose(frame.to_numpy(), expected, rtol=1e-8, atol=1e-8)
        write_json("b_feature_check.json", dict(
            reference=relative(reference_path), n_samples=len(frame),
            feature_order=b_features.FEATS, rtol=1e-8, atol=1e-8,
            max_abs_difference=float(np.max(np.abs(frame.to_numpy() - expected))), passed=True,
        ))
        print("PASS B clean features: all 1155 x 12 values match handoff CSV", flush=True)
    for name, model in models.items():
        X = frame[b_features.FEATS].to_numpy(dtype=float)
        labels = model.predict(X)
        predictions = pd.DataFrame({"segment_id": frame.index.to_numpy(),
                                    "y_true": frame.index.map(truth.set_index("segment_id").label),
                                    "y_pred": labels})
        if condition == "orig_n0":
            reference_X = reference.loc[frame.index, b_features.FEATS].to_numpy(dtype=float)
            np.testing.assert_array_equal(labels, model.predict(reference_X))
        destination = OUT / f"pred_{name}_{condition}.csv"
        predictions.to_csv(destination, index=False)
        metrics = score(truth, predictions, f"{name}/{condition}", relative(destination))
        record_run(name, condition, None, metrics, destination, source,
                   PART_B / "models" / f"{name}_clean.joblib", PART_B / "src" / "features.py")


def regression_check(truth):
    reference_path = SMOKE / "results_per_run.csv"
    expected = pd.read_csv(reference_path)
    current = pd.DataFrame(RUNS)
    keys = ["condition", "model", "seed_key"]
    for frame in (expected, current):
        frame["seed_key"] = frame.seed.fillna(-1).astype(int)
        if frame.duplicated(keys).any():
            raise ValueError("Duplicate runs in smoke regression inputs")
    merged = expected.merge(current, on=keys, suffixes=("_smoke", "_full"),
                            how="outer", validate="one_to_one", indicator=True)
    if len(merged) != 10 or not merged._merge.eq("both").all():
        raise ValueError(f"Smoke regression must match exactly 10 runs: {merged.to_dict('records')}")
    comparisons = []
    for row in merged.itertuples():
        left = pd.read_csv(ROOT / row.prediction_file_smoke).set_index("segment_id").loc[truth.segment_id]
        right = pd.read_csv(ROOT / row.prediction_file_full).set_index("segment_id").loc[truth.segment_id]
        differences = int(((left.y_true != right.y_true) | (left.y_pred != right.y_pred)).sum())
        record = dict(condition=row.condition, model=row.model,
                      seed=None if row.seed_key == -1 else row.seed_key,
                      n_samples=row.n_samples_full, reference_file=relative(reference_path),
                      macro_f1_delta=row.macro_f1_full - row.macro_f1_smoke,
                      accuracy_delta=row.accuracy_full - row.accuracy_smoke,
                      n_prediction_differences=differences)
        record["passed"] = (abs(record["macro_f1_delta"]) < 1e-12 and
                            abs(record["accuracy_delta"]) < 1e-12 and differences == 0 and
                            row.n_samples_full == row.n_samples_smoke == 1155)
        comparisons.append(record)
    save_table(comparisons, "smoke_regression.csv")
    if not all(row["passed"] for row in comparisons):
        raise ValueError(f"Smoke regression failed: {comparisons}")
    print("PASS SMOKE REGRESSION: all 10 runs, zero metric/prediction differences", flush=True)


def add_baseline_drops(summary):
    clean = summary[summary.condition == "orig_n0"].set_index("model").macro_f1_mean
    if set(clean.index) != {"rf", "xgb", "lstm"} or not clean.index.is_unique:
        raise ValueError("Exactly one clean baseline per model is required")
    summary["clean_macro_f1"] = summary.model.map(clean)
    # Signed difference in score units, not a percentage. Keep improvements negative.
    summary["macro_f1_drop"] = summary.clean_macro_f1 - summary.macro_f1_mean
    return summary


def summarize():
    runs = pd.read_csv(OUT / "results_per_run.csv")
    if len(runs) != 145:
        raise ValueError(f"Expected 145 per-run results, got {len(runs)}")
    records = []
    for condition, parameters in CONDITIONS.items():
        for model, expected in (("rf", 1), ("xgb", 1), ("lstm", 3)):
            group = runs[(runs.condition == condition) & (runs.model == model)]
            if len(group) != expected or set(group.n_samples) != {1155}:
                raise ValueError(f"Incomplete results: {condition}/{model}")
            if model == "lstm" and set(group.seed) != {42, 7, 13}:
                raise ValueError(f"Wrong LSTM seeds: {condition}")
            records.append(dict(
                model=model, condition=condition, **parameters, n_samples=1155, n_runs=expected,
                seeds="42,7,13" if model == "lstm" else "",
                macro_f1_mean=group.macro_f1.mean(), macro_f1_std=group.macro_f1.std(ddof=1),
                accuracy_mean=group.accuracy.mean(), accuracy_std=group.accuracy.std(ddof=1),
                std_ddof=1 if model == "lstm" else None,
            ))
    summary = add_baseline_drops(pd.DataFrame(records))
    summary = save_table(summary, "results_summary.csv")
    per_class = pd.read_csv(OUT / "per_class_per_run.csv")
    if len(per_class) != 145 * len(C.MODES):
        raise ValueError(f"Expected 1015 per-class run rows, got {len(per_class)}")
    class_rows = []
    for row in summary.to_dict("records"):
        group = per_class[(per_class.condition == row["condition"]) & (per_class.model == row["model"])]
        for label in C.MODES:
            data = group[group.label == label]
            if len(data) != row["n_runs"] or data.support.nunique() != 1:
                raise ValueError(f"Inconsistent per-class support: {row['condition']}/{row['model']}/{label}")
            class_rows.append(dict(
                model=row["model"], condition=row["condition"], **CONDITIONS[row["condition"]],
                label=label, support=int(data.support.iloc[0]), n_runs=row["n_runs"],
                f1_mean=data.f1.mean(), f1_std=data.f1.std(ddof=1),
                precision_mean=data.precision.mean(), recall_mean=data.recall.mean(),
                std_ddof=row["std_ddof"],
            ))
    save_table(class_rows, "per_class_summary.csv")

    reference_path = PART_C / "results" / "results_lstm_3seed.csv"
    reported = pd.read_csv(reference_path)
    ref_keys = [condition_key(row.interval_s, row.noise_m, row.dropout_p, row.outlier)
                for row in reported.itertuples()]
    expected_keys = {condition_key(**parameters) for parameters in CONDITIONS.values()}
    if len(ref_keys) != 29 or len(set(ref_keys)) != 29 or set(ref_keys) != expected_keys:
        raise ValueError("C report has missing, duplicate, or unexpected conditions")
    reported["condition_key"] = ref_keys
    comparisons = []
    for condition, parameters in CONDITIONS.items():
        ours = summary[(summary.condition == condition) & (summary.model == "lstm")].iloc[0]
        key = condition_key(**parameters)
        ref = reported.loc[reported.condition_key.map(lambda value: value == key)].iloc[0]
        comparison = dict(condition=condition, reference_file=relative(reference_path), std_ddof=1,
                          requested_spot_check=condition in ("s120_n0", "orig_n50", "s120_n50"))
        metrics = ("macro_f1_mean", "macro_f1_std", "accuracy_mean", "accuracy_std")
        for metric in metrics:
            comparison[metric] = float(ours[metric])
            comparison["c_" + metric] = float(ref[metric])
            comparison[metric + "_delta"] = float(ours[metric] - ref[metric])
        comparison["passed"] = all(abs(comparison[m + "_delta"]) < 1e-10 for m in metrics)
        comparisons.append(comparison)
    save_table(comparisons, "c_report_comparison.csv")
    differences = [row for row in comparisons if not row["passed"]]
    if differences:
        print(f"REFERENCE DIFFERENCES ({len(differences)} conditions): {differences}", flush=True)
    else:
        print("PASS C report cross-check: all 29 conditions, including s120_n0/orig_n50/s120_n50", flush=True)
    print("PASS 145 runs / 87 summary rows / 1015 per-class run rows / 609 per-class summary rows", flush=True)
    return summary


def plot_sampling():
    import matplotlib.pyplot as plt

    # Read the finalized, exported summary, rather than plotting in-memory runs.
    summary = pd.read_csv(OUT / "results_summary.csv")
    selected = summary[summary.noise_m.eq(0) & summary.dropout_p.eq(0) & summary.outlier.eq(False)]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for model, name in (("rf", "Random Forest"), ("xgb", "XGBoost"), ("lstm", "LSTM mean ± SD (3 seeds)")):
        data = selected[selected.model == model].copy()
        data["sampling_order"] = data.interval_s.fillna(-1)
        data = data.sort_values("sampling_order")
        if len(data) != 5 or data.sampling_order.tolist() != [-1, 10, 30, 60, 120]:
            raise ValueError(f"Plot requires exactly five zero-noise sampling conditions: {model}")
        means = data.macro_f1_mean.to_numpy()
        if model == "lstm":
            std = data.macro_f1_std.to_numpy()
            ax.errorbar(range(5), means, yerr=std, marker="o", capsize=5, linewidth=2, label=name)
            for i, (mean, error) in enumerate(zip(means, std)):
                ax.annotate(f"{mean:.3f} ± {error:.3f}", (i, mean - error),
                            xytext=(0, -16), textcoords="offset points", ha="center", fontsize=9)
        else:
            ax.plot(range(5), means, marker="o", linewidth=2, label=name)
    ax.set_xticks(range(5), ["Original", "10 s", "30 s", "60 s", "120 s"])
    ax.set_xlabel("Sampling interval")
    ax.set_ylabel("Macro-F1 (fixed seven classes)")
    ax.set_title("Part D: macro-F1 vs sampling (noise = 0 m; test n = 1,155)")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    destination = OUT / "macro_f1_vs_sampling_n0.png"
    fig.savefig(destination, dpi=200)
    plt.close(fig)
    pixels = plt.imread(destination)
    print(f"PASS plot from results_summary.csv: {pixels.shape[1]} x {pixels.shape[0]} -> {destination.name}", flush=True)


def main():
    global CONDITIONS
    import sklearn
    import torch
    import xgboost

    started = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    write_json("status.json", dict(status="running", completed_conditions=0, completed_runs=0))
    CONDITIONS = load_conditions()
    protected = [PART_C / "data" / "segments.csv", PART_C / "data" / "user_split.csv",
                 ROOT / "artifacts" / "user_split.csv", PART_C / "seq" / "seq_test.npz",
                 PART_B / "src" / "features.py", PART_B / "src" / "baseline_models.py",
                 PART_B / "src" / "train_baselines.py", PART_B / "artifacts" / "features_test.csv",
                 PART_C / "code" / "config.py", PART_C / "code" / "src" / "train_lstm.py",
                 PART_C / "code" / "src" / "predict_lstm.py",
                 PART_C / "perturbed" / "manifest.csv", PART_C / "results" / "manifest.csv"]
    protected += [PART_C / "models" / f"lstm_inv_s{seed}.pt" for seed in (13, 42, 7)]
    protected += [PART_B / "models" / f"{model}_clean.joblib" for model in ("rf", "xgb")]
    protected += [PART_C / folder / f"{prefix}_{condition}.csv"
                  for folder, prefix in (("perturbed", "points_test"), ("predictions", "pred_lstm"))
                  for condition in CONDITIONS]
    protected += [PART_C / "predictions" / "pred_lstm_test_orig_n0.csv",
                  PART_C / "results" / "results_lstm_3seed.csv"]
    protected += sorted(path for path in SMOKE.rglob("*") if path.is_file())
    if not (SMOKE / "results_per_run.csv").is_file():
        raise FileNotFoundError(f"Required smoke regression reference missing: {SMOKE / 'results_per_run.csv'}")
    before = {relative(path): digest(path) for path in protected}
    torch.set_num_threads(4)
    truth = load_truth()
    baseline_module = load_module("baseline_models", PART_B / "src" / "baseline_models.py")
    b_features = load_module("_part_d_b_features", PART_B / "src" / "features.py")
    print(f"B feature source: {b_features.__file__}", flush=True)
    models = {name: joblib.load(PART_B / "models" / f"{name}_clean.joblib") for name in ("rf", "xgb")}
    if type(models["xgb"]) is not baseline_module.ModeXGBClassifier:
        raise TypeError("XGB handoff is not B's ModeXGBClassifier")
    for name, model in models.items():
        if set(model.classes_) != set(C.MODES):
            raise ValueError(f"Model class mapping differs from project modes: {name}")
    checkpoints = {seed: torch.load(PART_C / "models" / f"lstm_inv_s{seed}.pt",
                                   map_location="cpu", weights_only=False) for seed in (13, 42, 7)}
    sequence, predictor = c_inference_module(checkpoints[13]["config"])
    gates = []
    timings = []
    for index, condition in enumerate(CONDITIONS, start=1):
        begin = perf_counter()
        print(f"\n[{index:02d}/29] START {condition}: {CONDITIONS[condition]}", flush=True)
        points, mapping, source = load_points(condition, truth)
        ids = np.sort(points.segment_id.unique())
        arrays = sequence.build_sequences(points, ids, "even")
        if condition == "orig_n0":
            clean_check = compare_clean_sequences(points, mapping, sequence)
            expected_labels = mapping.loc[ids].map(truth.set_index("segment_id").label).to_numpy()
            np.testing.assert_array_equal(clean_check.pop("labels"), expected_labels)
            write_json("c_clean_input_check.json", {**clean_check, "passed": True})
            print("PASS C clean input: official orig_n0 points reproduce seq_test.npz", flush=True)
        predictions, metrics, probabilities = lstm_inference(13, condition, points, mapping, source,
                                             truth, sequence, predictor, checkpoints[13], arrays)
        gate = seed13_gate(condition, predictions, metrics, mapping, truth, probabilities)
        gates.append(gate)
        save_table(gates, "seed13_comparison.csv")
        if (gate["n_different"] or gate.get("clean_csv_n_different", 0) or
                abs(gate["macro_f1_delta"]) > 1e-12 or abs(gate["accuracy_delta"]) > 1e-12):
            if condition in REGRESSION_CONDITIONS:
                raise ValueError(f"Seed-13 regression handoff comparison failed: {gate}")
            if gate["n_different"]:
                diagnose_reference_difference(condition, predictions, probabilities, arrays,
                                              checkpoints[13], sequence, predictor)
            print(f"REFERENCE DIFFERENCE retained for investigation (no IDs/labels changed): {gate}", flush=True)
        for seed in (42, 7):
            lstm_inference(seed, condition, points, mapping, source, truth, sequence,
                           predictor, checkpoints[seed], arrays)
        baseline_runs(condition, points, mapping, source, truth, b_features, models)
        elapsed = perf_counter() - begin
        timings.append(dict(condition=condition, seconds=elapsed,
                            n_points=len(points), n_samples=1155, feature_extractions=FEATURE_CALLS[condition]))
        save_table(timings, "condition_timings.csv")
        print(f"[{index:02d}/29] DONE {condition}: 5 runs; {elapsed:.1f} s; total {len(RUNS)}/145", flush=True)
        write_json("status.json", dict(status="running", completed_conditions=index, completed_runs=len(RUNS)))
        if index == 2:
            regression_check(truth)
        del points, arrays, predictions, probabilities
    summary = summarize()
    plot_sampling()
    for path in protected:
        with path.open("rb") as stream:
            after = hashlib.file_digest(stream, "sha256").hexdigest()
        if after != before[relative(path)]:
            raise RuntimeError(f"Protected handoff/smoke input changed: {path}")
    versions = {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
                "pandas": pd.__version__, "sklearn": sklearn.__version__, "joblib": joblib.__version__,
                "torch": torch.__version__, "xgboost": xgboost.__version__, "device": "cpu"}
    if set(FEATURE_CALLS) != set(CONDITIONS) or set(FEATURE_CALLS.values()) != {1}:
        raise AssertionError("B features were not computed exactly once per condition")
    reference_checks = pd.read_csv(OUT / "c_report_comparison.csv")
    reference_matches = bool(reference_checks.passed.all())
    final_status = "passed" if reference_matches else "completed_with_reference_differences"
    write_json("validation.json", dict(
        status=final_status, expected_test_segments=1155, classes=C.MODES, environment=versions,
        n_conditions=29, n_runs=145, n_summary_rows=87, n_per_class_run_rows=1015,
        n_per_class_summary_rows=609, total_seconds=perf_counter() - started,
        std_definition="sample standard deviation across seeds; ddof=1",
        rf_xgb_std="blank: one run per condition", id_checks_passed=all(row["passed"] for row in AUDITS),
        predictions_use="original A segment_id; C local IDs mapped through orig_segment_id",
        seed13_gate=dict(n_exact_matches=sum(row["n_different"] == 0 for row in gates),
                         total_conditions=29, total_prediction_differences=sum(row["n_different"] for row in gates)),
        c_report_all_match=reference_matches,
        smoke_regression="10 runs, zero prediction/metric differences",
        shuffle_check="all scored predictions invariant under row permutation",
        macro_f1_drop_definition="each model clean macro_f1_mean minus current macro_f1_mean; signed, not clipped",
        feature_extractions=FEATURE_CALLS, handoff_and_smoke_inputs_unchanged=True,
        handoff_and_smoke_input_sha256=before,
        evaluator_sha256=digest(Path(__file__)), scoring_sha256=digest(ROOT / "src" / "evaluate_demo.py"),
    ))
    readme = """# Part D complete real-data evaluation

Run from the repository root (PowerShell):

```powershell
& "$env:USERPROFILE/.venv/Scripts/python.exe" -B ./src/evaluate_handoff.py
```

29 conditions are read from C's manifest and checked against both C manifests,
C config and the point-file inventory: 25 sampling/noise, 3 dropout, 1 outlier.
Each condition uses the same 1,155 frozen A test segments and seven config.MODES.
All generated prediction CSVs use original A segment_id, y_true, y_pred.

RF/XGB use B's models and actual partB/src/features.py; exactly one feature
extraction per condition is shared by both models. Clean features/predictions
are checked against B's features_test.csv. LSTM uses C's actual build_sequences
and predict_proba, invariant-v2/even, each seed's saved train mu/sd, and CPU.
Seed 13 is compared with C's handoff predictions for every condition.
Regressions must match exactly; other reference differences are preserved and
reported rather than replacing predictions or preventing full evaluation.
The first two conditions must exactly reproduce all ten smoke runs before the
remaining 27 conditions start. All C three-seed results are cross-checked.

results_per_run.csv: 145 rows. results_summary.csv: 87 rows.
per_class_per_run.csv: 1015 rows. per_class_summary.csv: 609 rows.
class_support.csv: seven class counts. input_manifest.csv: 145 input/model records.
LSTM standard deviations are sample std (ddof=1); RF/XGB std cells are empty.
macro_f1_drop = each model's own orig_n0 mean macro-F1 minus the current mean;
negative improvements are retained, with no clipping and no percentage conversion.

macro_f1_vs_sampling_n0.png is plotted from the exported results_summary.csv,
using the five zero-noise sampling conditions with dropout/outlier off;
LSTM markers/error bars and annotations show mean ± sample SD across three seeds.

See condition_checks.json, smoke_regression.csv, seed13_comparison.csv,
c_report_comparison.csv, id_checks.csv, input_manifest.csv, condition_timings.csv,
and validation.json for checks, provenance hashes and environment details.
All handoff inputs and every existing smoke file were hashed before/after;
their contents remain unchanged. No training, Git commit or push was performed.

Zero-noise sampling results:

```text
"""
    clean_sampling = summary[summary.noise_m.eq(0) & summary.dropout_p.eq(0) & summary.outlier.eq(False)]
    readme += clean_sampling.to_string(index=False) + "\n```\n"
    (OUT / "README.md").write_text(readme, encoding="utf-8")
    write_json("status.json", dict(status=final_status, completed_conditions=29, completed_runs=145,
                                    total_seconds=perf_counter() - started))
    print(f"PASS completed 29 conditions -> {OUT}; elapsed {perf_counter() - started:.1f} s", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        OUT.mkdir(parents=True, exist_ok=True)
        failure = dict(status="failed", error=str(exc), traceback=traceback.format_exc(),
                       completed_runs=len(RUNS), last_id_checks=AUDITS[-3:])
        write_json("status.json", failure)
        raise
