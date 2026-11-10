# -*- coding: utf-8 -*-
"""一键复现：python src/run_all.py（最终 ZIP 中 README 指明的命令）。"""
import subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["build_segments.py", "make_split.py", "features.py",
         "train_baselines.py", "train_lstm.py", "perturb.py", "evaluate.py"]

for s in STEPS:
    print("=" * 20, s, "=" * 20)
    r = subprocess.run([sys.executable, str(HERE / s)])
    if r.returncode != 0:
        raise SystemExit(f"FAILED at {s}")
print("ALL DONE.")
