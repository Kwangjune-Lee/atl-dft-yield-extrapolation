"""Which measured yields the predictions for a held-out ligand follow, on the public splits (Fig. S2b).
For each split, seed (40-49), held-out ligand of the split's test set and model (single-task, concerted with shuffled targets,
concerted with matched targets at lambda_qm* = 0.01): over the ligand's 480 test reactions,
  r_own  = Pearson r between the predictions and the ligand's own measured yields,
  r2_own = R2 of the predictions against those yields,
  r_<L>  = Pearson r between the predictions and the measured yields of ligand option L under the same conditions
           (substrate pair, base, solvent), for every ligand option L in the training data of the split.
Predictions from predictions/<model>/public/[lam0.01/]<split>_s<seed>.npz; measured yields from data/splits (test.csv rows match the npz rows;
the full table is train + validation + test of SM_Test1 seed 40).
Writes analysis/heldout_prediction_tracking.csv.
Usage: python codes/posthoc/heldout_prediction_tracking.py [--out-dir DIR]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
V6 = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[sys.argv.index("--out-dir") + 1]) if "--out-dir" in sys.argv else V6 / "analysis"
TEST_LIGANDS = {"SM_Test1": ["AmPhos", "CataCXium A", "Xantphos"], "SM_Test2": ["P(Ph)3", "P(Cy)3", "P(o-Tol)3"],
                "SM_Test3": ["P(tBu)3", "dppf", "dtbpf"], "SM_Test4": ["SPhos", "XPhos", "None"]}
MODELS = ("single_task", "concerted_shuffled", "concerted_matched")
KEY = ["reactant_1", "reactant_2", "base", "solvent"]


def prediction_file(model, split, seed):
    """The one prediction file of a run, in predictions/<model>/public/ or in its lam0.01/ folder."""
    hits = [p for d in ("", "lam0.01/") if (p := V6 / f"predictions/{model}/public/{d}{split}_s{seed}.npz").exists()]
    assert len(hits) == 1, (model, split, seed, hits)
    return hits[0]


def read(path): return pd.read_csv(path, keep_default_na=False)


def run(split, seed, model):
    """Predictions (npz) and the matching test.csv rows of one run; ligand names from the npz."""
    d = np.load(prediction_file(model, split, seed), allow_pickle=True)
    te = read(V6 / f"data/splits/{split}/seed{seed}/test.csv")
    assert len(te) == len(d["pred"]) and np.allclose(te.YIELD.astype(float).values, d["true"], atol=1e-3)
    te["name"] = [str(x) for x in d["ligand"]]; te["pred"] = d["pred"].astype(float)
    return te


name = {}                                  # ligand SMILES -> name, from the four test sets (every ligand option is in one of them)
for split in TEST_LIGANDS:
    te = run(split, 40, "single_task"); name.update(dict(zip(te.ligand, te.name)))
full = pd.concat([read(V6 / f"data/splits/SM_Test1/seed40/{f}.csv") for f in ("train", "validation", "test")], ignore_index=True)
full["name"] = full.ligand.map(name)
measured = full.pivot_table(index=KEY, columns="name", values="YIELD", aggfunc="mean")
assert measured.shape == (480, 12), measured.shape

rows = []
for split, ligands in TEST_LIGANDS.items():
    train_options = [o for o in measured.columns if o not in ligands]
    for seed in range(40, 50):
        runs = {model: run(split, seed, model) for model in MODELS}
        for lig in ligands:
            for model in MODELS:
                te = runs[model]; te = te[te.name == lig]; assert len(te) == 480
                t = te.YIELD.astype(float).values; p = te.pred.values
                row = dict(split=split, seed=seed, ligand=lig, model=model, r_own=float(np.corrcoef(p, t)[0, 1]),
                           r2_own=float(1 - np.sum((t - p) ** 2) / np.sum((t - t.mean()) ** 2)))
                other = measured.loc[list(map(tuple, te[KEY].values))]
                for o in train_options: row[f"r_{o}"] = float(np.corrcoef(p, other[o].values)[0, 1])
                rows.append(row)
out = pd.DataFrame(rows)
out.to_csv(OUT / "heldout_prediction_tracking.csv", index=False)
print(out.groupby(["split", "ligand", "model"]).r_own.mean().round(3).to_string())
