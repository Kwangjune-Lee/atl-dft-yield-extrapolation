"""Public-split table: every model per split (mean ± std over seeds 40-49), macro, and paired contrasts by (split, seed).
Reads analysis/public_cell_mean.csv and analysis/public_<model>_runs.csv; writes analysis/public_all_runs.csv,
analysis/public_table.csv, analysis/public_contrasts.csv and prints markdown."""
import pandas as pd, numpy as np
from pathlib import Path
V6 = Path(__file__).resolve().parents[2]; A = V6 / "analysis"
SPL = ["SM_Test1", "SM_Test2", "SM_Test3", "SM_Test4"]
LABEL = {"cell_mean": "cell_mean", "single_task": "single_task λ=0", "concerted_matched": "concerted_matched λ*=0.01",
         "concerted_shuffled": "concerted_shuffled λ*", "input_feature": "input_feature",
         "concerted_bis_only": "concerted_bis_only", "concerted_mono_only": "concerted_mono_only"}
runs = {"cell_mean": pd.read_csv(A / "public_cell_mean.csv").assign(model="cell_mean")[["model", "split", "seed", "r2", "rmse", "mae"]]}
for a in LABEL:
    if a != "cell_mean": runs[a] = pd.read_csv(A / f"public_{a}_runs.csv")
df = pd.concat(runs.values(), ignore_index=True); df.to_csv(A / "public_all_runs.csv", index=False)
g = df.groupby(["model", "split"]).r2.agg(["mean", "std"]).unstack("split")
rows = []
for a in LABEL:
    cells = [f"{g.loc[a, ('mean', s)]:.3f} ± {g.loc[a, ('std', s)]:.3f}" for s in SPL]
    macro = np.mean([g.loc[a, ('mean', s)] for s in SPL]); rows.append((LABEL[a], *cells, f"{macro:.3f}"))
tab = pd.DataFrame(rows, columns=["model", *SPL, "macro"]); tab.to_csv(A / "public_table.csv", index=False)
md = "| model | Test1 | Test2 | Test3 | Test4 | macro |\n|---|---|---|---|---|---|\n" + "\n".join("| " + " | ".join(r) + " |" for r in tab.values)
print(md)
# paired contrasts by (split, seed)
piv = df.pivot_table(index=["split", "seed"], columns="model", values="r2")
con = []
for a, b, name in [("concerted_matched", "single_task", "concerted_matched−single_task total gain"),
                   ("concerted_matched", "concerted_shuffled", "concerted_matched−concerted_shuffled matched-descriptor component"),
                   ("concerted_shuffled", "single_task", "concerted_shuffled−single_task descriptor-task component"),
                   ("concerted_matched", "input_feature", "concerted_matched−input_feature"),
                   ("concerted_bis_only", "single_task", "concerted_bis_only−single_task"),
                   ("concerted_mono_only", "single_task", "concerted_mono_only−single_task"),
                   ("single_task", "cell_mean", "single_task−cell_mean model vs cell mean")]:
    d = piv[a] - piv[b]
    per = d.groupby(level="split").mean()
    con.append((name, *[f"{per[s]:+.3f}" for s in SPL], f"{d.mean():+.3f}", f"{int((d > 0).sum())}/{len(d)}"))
ct = pd.DataFrame(con, columns=["contrast", *SPL, "macro Δ", "(split,seed) pairs > 0"]); ct.to_csv(A / "public_contrasts.csv", index=False)
print("\n| contrast | Test1 | Test2 | Test3 | Test4 | macro Δ | pairs > 0 |\n|---|---|---|---|---|---|---|\n" + "\n".join("| " + " | ".join(r) + " |" for r in ct.values))
