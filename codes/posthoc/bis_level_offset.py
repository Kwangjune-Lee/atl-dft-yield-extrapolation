"""Yield level of the held-out bisphosphines on the public splits (Fig. S2c): Xantphos in Test1, dppf and dtbpf in Test3.
For each model (single-task, concerted with shuffled targets, concerted with matched targets at lambda_qm* = 0.01) and seed (40-49),
over the ligand's 480 test reactions with measured yields t and predictions p (in %):
  measured_mean, pred_mean,
  r2_loss_total  = 1 - R2 = sum (p - t)^2 / sum (t - mean t)^2,
  r2_loss_offset = (mean p - mean t)^2 / var t  (var with ddof 0), the part of 1 - R2 due to the offset of the mean,
  r2_loss_rest   = r2_loss_total - r2_loss_offset, offset_share = r2_loss_offset / r2_loss_total, r2 = 1 - r2_loss_total.
Predictions from predictions/<model>/public/[lam0.01/]<split>_s<seed>.npz, measured yields from data/splits/<split>/seed<seed>/test.csv.
Writes analysis/bis_level_offset.csv.
Usage: python codes/posthoc/bis_level_offset.py [--out-dir DIR]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
V6 = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[sys.argv.index("--out-dir") + 1]) if "--out-dir" in sys.argv else V6 / "analysis"
MODELS = ("single_task", "concerted_shuffled", "concerted_matched")

def prediction_file(model, split, seed):
    """The one prediction file of a run, in predictions/<model>/public/ or in its lam0.01/ folder."""
    hits = [p for d in ("", "lam0.01/") if (p := V6 / f"predictions/{model}/public/{d}{split}_s{seed}.npz").exists()]
    assert len(hits) == 1, (model, split, seed, hits)
    return hits[0]


rows = []
for split, lig in (("SM_Test1", "Xantphos"), ("SM_Test3", "dppf"), ("SM_Test3", "dtbpf")):
    for seed in range(40, 50):
        te = pd.read_csv(V6 / f"data/splits/{split}/seed{seed}/test.csv", keep_default_na=False)
        for model in MODELS:
            d = np.load(prediction_file(model, split, seed), allow_pickle=True)
            assert len(te) == len(d["pred"]) and np.allclose(te.YIELD.astype(float).values, d["true"], atol=1e-3)
            sel = np.array([str(x) == lig for x in d["ligand"]]); assert sel.sum() == 480
            t = te.YIELD.astype(float).values[sel]; p = d["pred"].astype(float)[sel]
            total = float(np.sum((p - t) ** 2) / np.sum((t - t.mean()) ** 2)); offset = float((p.mean() - t.mean()) ** 2 / t.var())
            rows.append(dict(split=split, ligand=lig, model=model, seed=seed, measured_mean=t.mean(), pred_mean=p.mean(),
                             offset_share=offset / total, r2=1 - total, r2_loss_total=total, r2_loss_offset=offset, r2_loss_rest=total - offset))
out = pd.DataFrame(rows)
out.to_csv(OUT / "bis_level_offset.csv", index=False)
print(out.groupby(["ligand", "model"])[["measured_mean", "pred_mean", "offset_share"]].mean().round(3).to_string())
