"""input_feature_molformer aggregation: analysis/public_input_feature_molformer_runs.csv and
public_input_feature_molformer_by_ligand_runs.csv from logs/input_feature_molformer/public/input_feature_molformer_s<seed>.stdout."""
import re
from pathlib import Path
import pandas as pd
V6 = Path(__file__).resolve().parents[2]
A = V6 / "analysis"
HEAD = re.compile(r"^===== split (\S+) \| lambda_qm (\S+) \| seed (\d+) =====$")
TEST = re.compile(r"^\s*test yield  R2 (\S+) \| RMSE (\S+) \| MAE (\S+)$")
LIG = re.compile(r"^\s+(.+?)\s+n=\s*(\d+)\s+R2 (\S+) \| RMSE (\S+) \| MAE (\S+)$")
runs, lig = [], []
for p in sorted((V6 / "logs/input_feature_molformer/public").glob("input_feature_molformer_s[0-9]*.stdout")):
    split = seed = tsplit = None; inblock = False
    for line in p.read_text(errors="ignore").splitlines():
        h = HEAD.match(line)
        if h: split = tsplit = h.group(1); seed = int(h.group(3)); inblock = False; continue
        t = TEST.match(line)
        if t and tsplit: runs.append(("input_feature_molformer", tsplit, seed, *(float(t.group(i)) for i in (1, 2, 3)))); tsplit = None
        if line.startswith("test by ligand:"): inblock = True; continue
        if inblock:
            g = LIG.match(line)
            if g and split: lig.append(("input_feature_molformer", split, seed, g.group(1).strip(), int(g.group(2)), float(g.group(3)), float(g.group(4)))); continue
            inblock = False
runs = pd.DataFrame(runs, columns=["model", "split", "seed", "r2", "rmse", "mae"]).sort_values(["seed", "split"])
lig = pd.DataFrame(lig, columns=["model", "split", "seed", "ligand", "n", "r2", "rmse"]).sort_values(["seed", "split", "ligand"])
for name, df in (("public_input_feature_molformer_runs.csv", runs), ("public_input_feature_molformer_by_ligand_runs.csv", lig)):
    df.to_csv(A / name, index=False)
