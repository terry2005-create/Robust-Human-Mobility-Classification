# -*- coding: utf-8 -*-
"""Part C — Day 9-10：序列化数据集 + M3 LSTM 训练（Proposal Section 3）。

清洗规则与 Part B（features.py::segment_features）完全一致：
  1) 只保留 lat∈[-90,90]、lon∈[-180,180]、t 有限的点；
  2) 同一时间戳只保留 idx 最小的点（去重）；
  3) 去重后有效点 < 2 的段整段补零（mask 全 False）。

每步 3 维：[speed_kmh, |Δheading|/s, step_dist_m]；长度 L=config.SEQ_LEN，
短段 0 填充并用 mask 标记；长段按 config.SEQ_RESAMPLE 采样。

用法：
  python src/train_lstm.py                                  # 默认 even、不加权
  python src/train_lstm.py --resample head --tag head
  python src/train_lstm.py --weighted --tag even_w
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from build_segments import haversine_vec

L = C.SEQ_LEN
DIM = 3
CHANNEL_VERSION = "invariant-v2"   # [speed, turn_per_step, accel]；改动需同步 seq 缓存


# --------------------------------------------------------------------------- #
# 清洗 + 单段序列
# --------------------------------------------------------------------------- #
def clean_segment(g: pd.DataFrame) -> pd.DataFrame:
    """与 Part B 完全一致的点级清洗（见 features.py::segment_features）。"""
    valid = g.lat.between(-90, 90) & g.lon.between(-180, 180) & np.isfinite(g.t)
    return g.loc[valid].sort_values(["t", "idx"]).drop_duplicates("t")


def step_arrays(g: pd.DataFrame):
    """返回 (speed_kmh, turn_rad_per_step, accel_mps2)，长度均为 len(g)-1。

    三个通道都**对采样间隔不变**（这是应力测试成立的前提）：
      - speed：速度，与间隔无关；
      - turn：每一步转过的角度（弧度，按步而非按秒），量纲与间隔无关；
      - accel：速度差分 / 时间，m/s²。
    旧版用 [speed, Δheading/Δt, step_dist]：后两者分别随间隔缩小 64 倍/放大 64 倍，
    导致 30/120 s 条件下模型输入严重越界（实测 macro-F1 从 0.44 崩到 0.03）。
    """
    lat = g.lat.to_numpy(dtype=float)
    lon = g.lon.to_numpy(dtype=float)
    t = g.t.to_numpy(dtype=float)
    if len(g) < 2:
        z = np.zeros(0, dtype=np.float64)
        return z, z, z

    dist = haversine_vec(lat[:-1], lon[:-1], lat[1:], lon[1:])   # len n-1
    dt = np.diff(t)                                             # len n-1
    speed = dist / dt * 3.6                                     # km/h

    delta_lon = (np.diff(lon) + 180.0) % 360.0 - 180.0          # 处理跨 180° 经线
    heading = np.arctan2(delta_lon * np.cos(np.radians(lat[:-1])), np.diff(lat))
    turn = np.abs(np.diff(heading))
    turn = np.minimum(turn, 2 * np.pi - turn)
    turn = np.concatenate(([0.0], turn))                        # 第一步无转向
    accel = np.concatenate(([0.0], np.diff(speed) / dt[1:] / 3.6))
    return speed, turn, accel


def sample_steps(speed, dh, dist, resample: str):
    """把步数压到 L。even=全段均匀采样（覆盖整段）；head=只取前 L 步。"""
    n = len(speed)
    if n <= L:
        return speed, dh, dist
    if resample == "head":
        idx = np.arange(L)
    elif resample == "even":
        idx = np.linspace(0, n - 1, L).round().astype(int)
    else:
        raise ValueError(f"unknown resample mode: {resample}")
    return speed[idx], dh[idx], dist[idx]


def build_sequences(pts: pd.DataFrame, ids, resample: str):
    """把任意点表（原始或扰动后）转成 (X, mask, n_steps)。

    X: (N, L, 3) float32；mask: (N, L) bool；n_steps: (N,) int
    """
    groups = {sid: g for sid, g in pts.groupby("segment_id", sort=False)}
    X = np.zeros((len(ids), L, DIM), dtype=np.float32)
    mask = np.zeros((len(ids), L), dtype=bool)
    n_steps = np.zeros(len(ids), dtype=int)

    for r, sid in enumerate(ids):
        g = groups.get(sid)
        if g is None:
            continue
        g = clean_segment(g)
        speed, dh, dist = step_arrays(g)
        if len(speed) == 0:
            continue
        speed, dh, dist = sample_steps(speed, dh, dist, resample)
        k = len(speed)
        X[r, :k, 0] = speed
        X[r, :k, 1] = dh
        X[r, :k, 2] = dist
        mask[r, :k] = True
        n_steps[r] = k
    return X, mask, n_steps


# --------------------------------------------------------------------------- #
# 构建三个 split
# --------------------------------------------------------------------------- #
def build_all(resample: str = None, force: bool = False) -> dict:
    resample = resample or C.SEQ_RESAMPLE
    meta_path = C.ARTIFACTS / "seq_meta.json"
    if not force and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (meta.get("resample") == resample and meta.get("seq_len") == L
                and meta.get("channels") == CHANNEL_VERSION
                and all((C.ARTIFACTS / f"seq_{s}.npz").exists() for s in ("train", "dev", "test"))):
            print(f"复用已有序列缓存（resample={resample}, L={L}）")
            cached = {}
            for s in ("train", "dev", "test"):
                z = np.load(C.ARTIFACTS / f"seq_{s}.npz")
                cached[s] = dict(X=z["X"], mask=z["mask"], y=z["y"],
                                 ids=z["segment_ids"], n_steps=z["mask"].sum(1))
            return cached

    segs = pd.read_csv(C.ARTIFACTS / "segments.csv")
    split = pd.read_csv(C.ARTIFACTS / "user_split.csv")
    pts = pd.read_csv(C.ARTIFACTS / "points.csv")
    label_of = segs.set_index("segment_id")["label"]

    out = {}
    for s in ("train", "dev", "test"):
        ids = segs.loc[segs.user_id.isin(split.loc[split.split == s, "user_id"]),
                       "segment_id"].to_numpy()
        X, mask, n_steps = build_sequences(pts[pts.segment_id.isin(ids)], ids, resample)
        y = np.array([C.MODES.index(label_of[sid]) for sid in ids], dtype=np.int64)
        np.savez_compressed(C.ARTIFACTS / f"seq_{s}.npz",
                            X=X, mask=mask, y=y, segment_ids=ids)
        out[s] = dict(X=X, mask=mask, y=y, ids=ids, n_steps=n_steps)
        print(f"seq_{s}.npz: X={X.shape}  有效步数 median={np.median(n_steps[n_steps > 0]):.0f} "
              f"min={n_steps.min()}  空段={int((n_steps == 0).sum())}")
    meta_path.write_text(json.dumps({"resample": resample, "seq_len": L,
                                     "channels": CHANNEL_VERSION}), encoding="utf-8")
    return out


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #
def make_net():
    import torch.nn as nn

    class LSTMNet(nn.Module):
        """2 层 LSTM(hidden=64) + 显式 Dropout + 线性头。

        说明：Windows + NVIDIA 555.99 驱动下，cuDNN 的 LSTM dropout 内核会让进程在
        退出时返回 0xC0000409。拆成两层单层 LSTM 中间夹 Dropout 与
        num_layers=2, dropout=0.2 数学等价，且退出码正常（见 README 已知问题）。
        """

        def __init__(self):
            super().__init__()
            self.lstm1 = nn.LSTM(DIM, 64, batch_first=True)
            self.drop = nn.Dropout(0.2)
            self.lstm2 = nn.LSTM(64, 64, batch_first=True)
            self.head = nn.Linear(64, len(C.MODES))

        def forward(self, x, mask):
            out, _ = self.lstm1(x)
            out = self.drop(out)
            out, _ = self.lstm2(out)
            idx = mask.sum(1).clamp(min=1) - 1
            return self.head(out[torch.arange(len(x)), idx])

    return LSTMNet


# 模块级别名，便于 evaluate.py 直接 import
try:
    import torch  # noqa: F401
    LSTMNet = make_net()
except Exception:  # pragma: no cover - 无 torch 环境下仍可 import 本模块的其他函数
    LSTMNet = None


def normalize(train_arrays, others):
    m = train_arrays["X"][train_arrays["mask"]].mean(0).astype(np.float32)
    sd = (train_arrays["X"][train_arrays["mask"]].std(0) + 1e-6).astype(np.float32)
    out = {name: ((a["X"] - m) / sd).astype(np.float32) for name, a in others.items()}
    return ((train_arrays["X"] - m) / sd).astype(np.float32), out, m, sd


def macro_f1(y_true, y_pred):
    from sklearn.metrics import f1_score
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def train_model(data, weighted=False, epochs=40, patience=10, batch_size=128, lr=1e-3, seed=None):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    seed = C.SEED if seed is None else seed
    device = C.DEVICE if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"device={device}  seed={seed}")

    Xtr, others, mu, sd = normalize(data["train"], {"dev": data["dev"], "test": data["test"]})
    Xdv = others["dev"]
    mdv = data["dev"]["mask"]

    weights = None
    if weighted:
        counts = np.bincount(data["train"]["y"], minlength=len(C.MODES)).astype(float)
        w = len(data["train"]["y"]) / (len(C.MODES) * np.maximum(counts, 1))
        w = np.minimum(w, 10.0)                       # 防止极稀有类权重过大导致训练不稳
        weights = torch.tensor(w, dtype=torch.float32, device=device)
        print("class weights:", dict(zip(C.MODES, np.round(w, 2))))

    model = LSTMNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    lossf = nn.CrossEntropyLoss(weight=weights)
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(data["train"]["mask"]),
                                      torch.from_numpy(data["train"]["y"])),
                        batch_size=batch_size, shuffle=True, generator=g)

    Xdv_t = torch.from_numpy(Xdv).to(device)
    mdv_t = torch.from_numpy(mdv).to(device)
    ydv = data["dev"]["y"]

    best = {"f1": -1.0, "acc": 0.0, "epoch": -1, "state": None}
    history = []
    wait = 0
    import time
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        total = 0.0
        nb = 0
        for xb, mb, yb in loader:
            xb, mb, yb = xb.to(device), mb.to(device), yb.to(device).long()
            opt.zero_grad()
            loss = lossf(model(xb, mb), yb)
            loss.backward()
            opt.step()
            total += float(loss.detach())
            nb += 1
        model.eval()
        with torch.no_grad():
            pred = model(Xdv_t, mdv_t).argmax(1).cpu().numpy()
        f1 = macro_f1(ydv, pred)
        acc = float((pred == ydv).mean())
        history.append({"epoch": epoch, "train_loss": round(total / max(nb, 1), 4),
                        "dev_macro_f1": round(float(f1), 4), "dev_acc": round(acc, 4)})
        print(f"epoch {epoch:02d} | loss={total / max(nb, 1):.4f} | dev macro-F1={f1:.4f} "
              f"acc={acc:.4f} | lr={opt.param_groups[0]['lr']:.1e} | {time.time() - t0:.1f}s", flush=True)
        sched.step(f1)
        if f1 > best["f1"] or (f1 == best["f1"] and acc > best["acc"]):
            best = {"f1": float(f1), "acc": acc, "epoch": epoch,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"early stop at epoch {epoch} (best epoch {best['epoch']})", flush=True)
                break

    model.load_state_dict(best["state"])
    model.eval()
    return model, mu, sd, best, history, device


def predict(model, X, mask, device, batch_size=512):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i:i + batch_size]).to(device)
            mb = torch.from_numpy(mask[i:i + batch_size]).to(device)
            out.append(model(xb, mb).argmax(1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=int)


def evaluate_split(model, data, split, mu, sd, device):
    X = ((data[split]["X"] - mu) / sd).astype(np.float32)
    pred = predict(model, X, data[split]["mask"], device)
    y = data[split]["y"]
    from sklearn.metrics import classification_report, accuracy_score
    print(f"\n=== {split} ===")
    print(classification_report(y, pred, labels=list(range(len(C.MODES))),
                                target_names=C.MODES, digits=3, zero_division=0))
    return pred, macro_f1(y, pred), float(accuracy_score(y, pred))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resample", choices=["even", "head"], default=C.SEQ_RESAMPLE)
    ap.add_argument("--weighted", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=7e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    print(f"resample={args.resample}  weighted={args.weighted}  L={L}  lr={args.lr}  seed={args.seed}")
    data = build_all(args.resample)
    model, mu, sd, best, history, device = train_model(
        data, weighted=args.weighted, epochs=args.epochs, lr=args.lr,
        batch_size=args.batch_size, seed=args.seed)

    tag = args.tag or (args.resample + ("_w" if args.weighted else ""))
    C.MODELS.mkdir(parents=True, exist_ok=True)
    torch_save = {
        "state": best["state"], "mu": mu, "sd": sd,
        "config": {"seq_len": L, "resample": args.resample, "weighted": args.weighted,
                   "channels": CHANNEL_VERSION, "hidden": 64, "dropout": 0.2,
                   "seed": args.seed, "modes": C.MODES},
        "dev": {"macro_f1": best["f1"], "acc": best["acc"], "epoch": best["epoch"]},
    }
    import torch
    torch.save(torch_save, C.MODELS / f"lstm_{tag}.pt")
    (C.ARTIFACTS / f"lstm_history_{tag}.json").write_text(
        json.dumps({"tag": tag, "dev": torch_save["dev"], "history": history}, indent=2),
        encoding="utf-8")

    dev_pred, dev_f1, dev_acc = evaluate_split(model, data, "dev", mu, sd, device)
    test_pred, test_f1, test_acc = evaluate_split(model, data, "test", mu, sd, device)

    pd.DataFrame({"segment_id": data["dev"]["ids"], "y_true": [C.MODES[i] for i in data["dev"]["y"]],
                  "y_pred": [C.MODES[i] for i in dev_pred]}).to_csv(
        C.ARTIFACTS / "pred_lstm_orig_n0.csv", index=False)
    pd.DataFrame({"segment_id": data["test"]["ids"], "y_true": [C.MODES[i] for i in data["test"]["y"]],
                  "y_pred": [C.MODES[i] for i in test_pred]}).to_csv(
        C.ARTIFACTS / "pred_lstm_test_orig_n0.csv", index=False)

    summary = {"tag": tag, "resample": args.resample, "weighted": args.weighted,
               "seed": args.seed,
               "dev": {"macro_f1": dev_f1, "acc": dev_acc},
               "test": {"macro_f1": test_f1, "acc": test_acc},
               "best_epoch": best["epoch"]}
    (C.ARTIFACTS / f"lstm_summary_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n{tag}: dev macro-F1={dev_f1:.4f} acc={dev_acc:.4f} | test macro-F1={test_f1:.4f} acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
