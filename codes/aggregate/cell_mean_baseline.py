"""Cell-mean baseline (cell_mean, model-free): each test reaction is predicted by the mean yield of the TRAIN + VALIDATION rows (all
non-test reactions, i.e. every yield the trained models see) with the same (reactant_1, reactant_2, base, solvent) cell
(other ligands), with "no base" as its own base option; a cell absent from them falls back to their overall mean (none is
absent in Test1-4). The cell mean is not trained, so it has no use for a validation set, and the train + validation union
is the same for every seed, so the baseline does not vary by seed.
Per split and seed, R2 / RMSE / MAE on the test rows; mean ± std over seeds. Output: analysis/public_cell_mean.csv"""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]   # repository root (self-contained)
rows = []
for split in ("SM_Test1", "SM_Test2", "SM_Test3", "SM_Test4"):
    for seed in range(40, 50):
        d = ROOT / "data/splits" / split / f"seed{seed}"
        tr = pd.concat([pd.read_csv(d / "train.csv"), pd.read_csv(d / "validation.csv")], ignore_index=True)   # train + validation
        te = pd.read_csv(d / "test.csv")
        key = ["reactant_1", "reactant_2", "base", "solvent"]
        cm = tr.groupby(key, dropna=False)["YIELD"].mean().rename("pred").reset_index()   # dropna=False: "no base" is its own base option; the default dropped these cells
        p = te.merge(cm, on=key, how="left")
        n_missing = int(p["pred"].isna().sum()); p["pred"] = p["pred"].fillna(tr["YIELD"].mean())
        y, yhat = p["YIELD"].to_numpy(), p["pred"].to_numpy()
        r2 = 1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        rows.append((split, seed, len(te), n_missing, r2, np.sqrt(((y - yhat) ** 2).mean()), np.abs(y - yhat).mean()))
df = pd.DataFrame(rows, columns=["split", "seed", "n_test", "n_cell_missing", "r2", "rmse", "mae"])
df.to_csv(ROOT / "analysis/public_cell_mean.csv", index=False)
s = df.groupby("split").agg(r2_mean=("r2", "mean"), r2_std=("r2", "std"), rmse=("rmse", "mean"), mae=("mae", "mean"), missing=("n_cell_missing", "max"))
print(s.round(4).to_string()); print("macro R2 %.4f" % s.r2_mean.mean())
