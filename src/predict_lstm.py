# -*- coding: utf-8 -*-
"""Part C — 用训练好的 LSTM 对 clean test 与 perturbed/ 下所有条件做预测。

支持多种子集成：--ckpt a.pt,b.pt,c.pt 时对 softmax 概率取平均（通常比单模型稳 1–3 个点）。

产出（INTERFACE §7）：
  artifacts/pred_lstm_<condition>.csv    每段 segment_id / y_true / y_pred
  artifacts/results_lstm.csv             每条件 macro-F1 / accuracy
用法：
  python src/predict_lstm.py --ckpt models/lstm_inv_s42.pt
  python src/predict_lstm.py --ckpt models/lstm_inv_s42.pt,models/lstm_inv_s7.pt,models/lstm_inv_s13.pt
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from train_lstm import LSTMNet, build_sequences

PATTERN = re.compile(r"points_test_(?P<itag>orig|s\d+)_n(?P<sigma>\d+)(?P<extra>.*)\.csv")


def parse_condition(name: str) -> dict:
    m = PATTERN.match(name)
    if not m:
        raise ValueError(f"无法解析扰动文件名: {name}")
    cond = {"interval_s": None if m["itag"] == "orig" else int(m["itag"][1:]),
            "noise_m": int(m["sigma"]), "dropout_p": 0.0, "outlier": False}
    extra = m["extra"]
    if "drop" in extra:
        cond["dropout_p"] = float(extra.split("drop")[1]) / 10.0
    if "outlier" in extra:
        cond["outlier"] = True
    return cond


def predict_proba(models, X, mask, device, batch=512):
    import torch
    total = None
    with torch.no_grad():
        for model in models:
            outs = []
            for i in range(0, len(X), batch):
                xb = torch.from_numpy(X[i:i + batch]).to(device)
                mb = torch.from_numpy(mask[i:i + batch]).to(device)
                outs.append(torch.softmax(model(xb, mb), dim=1).cpu().numpy())
            p = np.concatenate(outs) if outs else np.zeros((0, len(C.MODES)), dtype=np.float32)
            total = p if total is None else total + p
    return total / max(len(models), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="models/lstm_even_w.pt",
                    help="逗号分隔的多个 checkpoint 表示集成")
    ap.add_argument("--only", default=None, help="只跑匹配该正则的条件（调试用）")
    args = ap.parse_args()

    import torch
    paths = [p.strip() for p in args.ckpt.split(",") if p.strip()]
    ckpts = [torch.load(C.ROOT / p, map_location="cpu", weights_only=False) for p in paths]
    cfg = ckpts[0]["config"]
    mu, sd = np.asarray(ckpts[0]["mu"], dtype=np.float32), np.asarray(ckpts[0]["sd"], dtype=np.float32)
    device = C.DEVICE if torch.cuda.is_available() else "cpu"

    models = []
    for ck in ckpts:
        m = LSTMNet()
        m.load_state_dict(ck["state"])
        models.append(m.to(device).eval())
    print(f"{len(models)} 个模型集成: {[Path(p).name for p in paths]}")
    print(f"resample={cfg['resample']}  L={cfg['seq_len']}  channels={cfg.get('channels')}  device={device}")

    segs = pd.read_csv(C.ARTIFACTS / "segments.csv").set_index("segment_id")
    files = sorted(f for f in (C.ARTIFACTS / "perturbed").glob("*.csv") if PATTERN.match(f.name))
    if args.only:
        files = [f for f in files if re.search(args.only, f.name)]
    print(f"{len(files)} 个条件")

    rows = []
    for f in files:
        cond = parse_condition(f.name)
        pts = pd.read_csv(f)
        ids = np.sort(pts.segment_id.unique())
        X, mask, n_steps = build_sequences(pts, ids, cfg["resample"])
        Xn = ((X - mu) / sd).astype(np.float32)
        proba = predict_proba(models, Xn, mask, device)
        pred = proba.argmax(1) if len(proba) else np.zeros(0, dtype=int)

        orig = pts.drop_duplicates("segment_id").set_index("segment_id").orig_segment_id
        y_true = np.array([C.MODES.index(segs.loc[orig[sid], "label"]) for sid in ids])

        from sklearn.metrics import accuracy_score, f1_score
        f1 = f1_score(y_true, pred, average="macro", zero_division=0)
        acc = accuracy_score(y_true, pred)
        rows.append({**cond, "model": "lstm", "macro_f1": f1, "accuracy": acc,
                     "n_segments": len(ids)})
        pd.DataFrame({"segment_id": ids,
                      "y_true": [C.MODES[i] for i in y_true],
                      "y_pred": [C.MODES[i] for i in pred]}).to_csv(
            C.ARTIFACTS / f"pred_lstm_{f.stem.replace('points_test_', '')}.csv", index=False)
        print(f"  {f.name:<40} F1={f1:.4f} acc={acc:.4f} n={len(ids)}", flush=True)

    out = pd.DataFrame(rows).sort_values(["interval_s", "noise_m", "dropout_p", "outlier"],
                                         na_position="first")
    out.to_csv(C.ARTIFACTS / "results_lstm.csv", index=False)
    print(f"\n-> {C.ARTIFACTS / 'results_lstm.csv'}")
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
