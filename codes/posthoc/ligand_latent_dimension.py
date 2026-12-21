"""Effective dimension (participation ratio PR and PC1 share) of the ligand latent on the public splits (Section 2.2, Fig. S3).
For every (model, split, seed) in analysis/ligand_latents.npz (codes/posthoc/ligand_latents.py) and each descriptor corpus
(corpus_mono: 1,531 monophosphines through the monophosphine ligand MLP; corpus_bis: 547 bisphosphines through the bisphosphine
ligand MLP): participation ratio PR = (sum l)^2 / sum l^2 and pc1 = l_1 / sum l, where l are the eigenvalues of the covariance of
the 64-d outputs, taken as the squared singular values of the centred float32 matrix.
Writes analysis/ligand_latent_dimension.csv (group, model, split, seed, pr, pc1).
Usage: python codes/posthoc/ligand_latent_dimension.py [--out-dir DIR]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
V6 = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[sys.argv.index("--out-dir") + 1]) if "--out-dir" in sys.argv else V6 / "analysis"
MODELS = ("single_task", "concerted_shuffled", "concerted_matched")
SPLITS = ("SM_Test1", "SM_Test2", "SM_Test3", "SM_Test4")

z = np.load(V6 / "analysis/ligand_latents.npz")
rows = []
for group in ("corpus_mono", "corpus_bis"):
    for model in MODELS:
        for split in SPLITS:
            for seed in range(40, 50):
                x = z[f"{model}|{split}|s{seed}|{group}"]
                assert x.dtype == np.float32 and x.shape[1] == 64 and not np.isnan(x).any()
                lam = np.linalg.svd(x - x.mean(0), compute_uv=False) ** 2
                rows.append(dict(group=group, model=model, split=split, seed=seed, pr=lam.sum() ** 2 / (lam ** 2).sum(), pc1=lam[0] / lam.sum()))
out = pd.DataFrame(rows)
out.to_csv(OUT / "ligand_latent_dimension.csv", index=False)
print(out.groupby(["group", "model"]).pr.mean().round(1).to_string())
