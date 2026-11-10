# -*- coding: utf-8 -*-
"""Part C — Day 9-10：序列化数据集 + M3 LSTM 训练（Proposal Section 3）。
用法：python src/train_lstm.py
"""
import sys, math
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from build_segments import haversine_m

L = 200                      # 统一序列长度（截断 / 0 填充）
DIM = 3                      # [speed_kmh, d_heading, step_dist_m]


def build_split(split):
    segs = pd.read_csv(C.ARTIFACTS / "segments.csv")
    split_df = pd.read_csv(C.ARTIFACTS / "user_split.csv")
    ids = segs.loc[segs.user_id.isin(split_df.loc[split_df.split == split, "user_id"]), "segment_id"].values
    pts = pd.read_csv(C.ARTIFACTS / "points.csv")
    X = np.zeros((len(ids), L, DIM), dtype=np.float32)
    mask = np.zeros((len(ids), L), dtype=bool)
    y = np.zeros(len(ids), dtype=int)
    for r, sid in enumerate(ids):
        g = pts[pts.segment_id == sid].sort_values("idx")
        lat, lon, t = g.lat.values, g.lon.values, g.t.values.astype(float)
        d = np.array([haversine_m(lat[i], lon[i], lat[i+1], lon[i+1]) for i in range(len(g)-1)])
        dt = np.diff(t); dt[dt <= 0] = np.nan
        speed = d / dt * 3.6
        hdg = np.arctan2(np.diff(lon) * np.cos(np.radians(lat[:-1])), np.diff(lat))
        dh = np.abs(np.diff(hdg)); dh = np.minimum(dh, 2 * np.pi - dh)
        n = min(len(speed) - 1, L)
        X[r, :n, 0] = np.nan_to_num(speed[:n], nan=0.0)
        X[r, :n, 1] = np.nan_to_num(dh[:n], nan=0.0)
        X[r, :n, 2] = np.nan_to_num(d[:n], nan=0.0)
        mask[r, :n] = True
        y[r] = C.MODES.index(segs.set_index("segment_id").loc[sid, "label"])
    np.savez_compressed(C.ARTIFACTS / f"seq_{split}.npz", X=X, mask=mask, y=y, segment_ids=ids)
    print(f"seq_{split}: {X.shape}")


def train():
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    device = C.DEVICE if torch.cuda.is_available() else "cpu"
    data = {s: np.load(C.ARTIFACTS / f"seq_{s}.npz") for s in ("train", "dev")}

    def norm(X, m=None, sd=None):
        m = X[data["train"]["mask"].astype(bool)].mean(0) if m is None else m
        sd = X[data["train"]["mask"].astype(bool)].std(0) + 1e-6 if sd is None else sd
        return (X - m) / sd, m, sd
    Xtr, mu, sd = norm(data["train"]["X"].astype(np.float32))
    Xdv, _, _ = norm(data["dev"]["X"].astype(np.float32), mu, sd)

    class LSTMNet(nn.Module):
        # 兼容性说明：Windows + NVIDIA 555.99 驱动下，cuDNN 的 LSTM dropout 内核会在进程退出时
        # 触发 0xC0000409（训练本身正常，模型也保存成功）。这里拆成两层单层 LSTM + 显式 Dropout，
        # 与 num_layers=2, dropout=0.2 数学等价，且退出码正常。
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

    torch.manual_seed(C.SEED)
    model = LSTMNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(data["train"]["mask"]),
                                      torch.from_numpy(data["train"]["y"])), batch_size=128, shuffle=True)
    Xdv_t = torch.from_numpy(Xdv).to(device)
    mdv_t = torch.from_numpy(data["dev"]["mask"]).to(device)
    ydv = data["dev"]["y"]

    best_f1, best_state, patience = 0, None, 0
    for epoch in range(60):
        model.train()
        for xb, mb, yb in loader:
            xb, mb, yb = xb.to(device), mb.to(device), yb.to(device).long()
            opt.zero_grad(); loss = lossf(model(xb, mb), yb); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(Xdv_t, mdv_t).argmax(1).cpu().numpy()
        f1 = f1_score_cpu(ydv, pred)
        print(f"epoch {epoch:02d} | dev macro-F1 = {f1:.4f}")
        if f1 > best_f1:
            best_f1, best_state, patience = f1, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 8:
                break
    torch.save({"state": best_state, "mu": mu, "sd": sd}, C.MODELS / "lstm_clean.pt")
    pd.DataFrame({"segment_id": data["dev"]["segment_ids"],
                  "y_true": [C.MODES[i] for i in ydv],
                  "y_pred": [C.MODES[i] for i in model(Xdv_t, mdv_t).argmax(1).cpu().numpy()]}).to_csv(
        C.ARTIFACTS / "pred_lstm_orig_n0.csv", index=False)
    print(f"best dev macro-F1 = {best_f1:.4f}  -> models/lstm_clean.pt")


def f1_score_cpu(y_true, y_pred):
    from sklearn.metrics import f1_score
    return f1_score(y_true, y_pred, average="macro")


if __name__ == "__main__":
    for s in ("train", "dev", "test"):
        build_split(s)
    train()
