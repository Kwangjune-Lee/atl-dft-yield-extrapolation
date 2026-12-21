"""Mean ± std over seeds per split for one public-split model (logs/<model>/public/<model>_s<seed>.stdout);
writes analysis/public_<model>_runs.csv.  Usage: python codes/aggregate/public_runs.py <model>"""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
V6 = Path(__file__).resolve().parents[2]
model = sys.argv[1]
HEAD = re.compile(r"^===== split (\S+) \| lambda_qm (\S+) \| seed (\d+) =====$")
TEST = re.compile(r"^\s*test yield  R2 (\S+) \| RMSE (\S+) \| MAE (\S+)$")
rows = []
for p in sorted((V6 / "logs" / model / "public").glob(f"{model}_s[0-9]*.stdout")):
    split = seed = None
    for line in p.read_text(errors="ignore").splitlines():
        h = HEAD.match(line)
        if h: split, seed = h.group(1), int(h.group(3)); continue
        t = TEST.match(line)
        if t and split: rows.append((model, split, seed, *(float(t.group(i)) for i in (1, 2, 3)))); split = None
df = pd.DataFrame(rows, columns=["model", "split", "seed", "r2", "rmse", "mae"])
df.to_csv(V6 / "analysis" / f"public_{model}_runs.csv", index=False)
s = df.groupby("split").agg(n=("seed", "nunique"), r2=("r2", "mean"), r2_std=("r2", "std"), rmse=("rmse", "mean"), mae=("mae", "mean"))
print(f"== {model}"); print(s.round(4).to_string())
if len(s) == 4: print(f"macro R2 {s.r2.mean():.4f}")
