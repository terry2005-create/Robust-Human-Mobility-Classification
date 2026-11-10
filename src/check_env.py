# -*- coding: utf-8 -*-
"""Day 0 environment self-check: verify the 7 packages import, CUDA is usable,
and an LSTM can run forward+backward on the current device.
Usage: python src/check_env.py
"""
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C          # importing creates artifacts/ figures/ models/

if hasattr(sys.stdout, "reconfigure"):      # keep output readable on Windows consoles
    sys.stdout.reconfigure(encoding="utf-8")


def main():
    import numpy as np, pandas as pd, sklearn, joblib, matplotlib
    import xgboost, torch

    print(f"python       {sys.version.split()[0]}")
    print(f"numpy        {np.__version__}")
    print(f"pandas       {pd.__version__}")
    print(f"scikit-learn {sklearn.__version__}")
    print(f"xgboost      {xgboost.__version__}")
    print(f"matplotlib   {matplotlib.__version__}")
    print(f"joblib       {joblib.__version__}")
    print(f"torch        {torch.__version__}")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print()
    print(f"cuda available = {torch.cuda.is_available()}")
    if dev == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"gpu            = {torch.cuda.get_device_name(0)}  "
              f"capability={torch.cuda.get_device_capability(0)}  "
              f"{props.total_memory / 1024**3:.1f} GB")
    print(f"device used    = {dev}  (config.DEVICE={C.DEVICE}; train_lstm falls back to cpu)")

    # same shape as Part C: two single-layer LSTM(hidden=64) with dropout between them + linear head.
    # (not num_layers=2/dropout=0.2: that cuDNN path makes Windows + driver 555.99 exit with 0xC0000409)
    torch.manual_seed(C.SEED)
    net1 = torch.nn.LSTM(3, 64, batch_first=True).to(dev)
    drop = torch.nn.Dropout(0.2)
    net2 = torch.nn.LSTM(64, 64, batch_first=True).to(dev)
    head = torch.nn.Linear(64, len(C.MODES)).to(dev)
    x = torch.randn(64, 200, 3, device=dev)
    t0 = time.time()
    out, _ = net1(x)
    out, _ = net2(drop(out))
    head(out[:, -1]).mean().backward()
    if dev == "cuda":
        torch.cuda.synchronize()
    print(f"LSTM fwd+bwd   = ok, {(time.time() - t0) * 1000:.0f} ms "
          f"(64 segments x L=200 x 3 dims)")

    print("\npaths:")
    for name in ("GEOLIFE_ROOT", "ARTIFACTS", "FIGURES", "MODELS"):
        p = getattr(C, name)
        print(f"  {name:<14} {'ok' if p.exists() else 'MISSING'}  {p}")

    print("\nenvironment ready.")


if __name__ == "__main__":
    main()
