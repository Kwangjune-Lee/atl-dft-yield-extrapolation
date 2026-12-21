"""Write the input files of the Ahneman C-N coupling data from the original files data/ahneman_CN/ahneman_cn_ord.csv and
data/aryl_halide/gao_aryl_halide_autoqchem.csv.

data/ahneman_CN/ahneman_cn_canonicalized.csv   4,312 reactions (Ahneman et al., Science 2018, 360, 186; Open Reaction Database dataset 46ff9a32)
                                    = 15 aryl halides x 4 ligands x 3 bases x 24 additive options (DMSO = no additive) minus 8 missing.
                                    p-Toluidine is the amine of every reaction. Yields are in percent.
data/aryl_halide/aryl_halide_descriptors.csv   DFT descriptors of 762 aryl halides (Gao et al., substrate scope contrastive learning;
                                    github.com/wenhao-gao/substrate_scope_contrastive_learning, data/ah_selected_autoqchem.csv):
                                    16 carbon_* columns (the carbon atom bonded to the halogen) and 21 global_* columns (the molecule).
                                    Left out: atom indices, coordinates, labels, and local_NMR_pred (not a DFT value).
data/splits/ArylHalide_<name>/seed<40-49>/{train,validation,test}.csv   test = every reaction of the held-out aryl halide,
                                    validation = a seeded random 10 % of the other reactions (seed + 61000, the rule of Mono-LOLO).

A file that exists is only compared byte for byte with the table built here, as codes/data/prepare_data.py does (--overwrite
writes it again).

    python codes/data/prepare_data_cn_coupling.py [--overwrite]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]   # repository root
DATA = ROOT / "data"
COLUMNS = ["aryl_halide", "amine", "ligand", "base", "additive", "YIELD"]
RINGS = {"CF3": "FC(F)(F)c1ccc({X})cc1", "OMe": "COc1ccc({X})cc1", "Et": "CCc1ccc({X})cc1",
         "2Py": "{X}c1ccccn1", "3Py": "{X}c1cccnc1"}
XPHOS = "CC(C)c1cc(C(C)C)c(-c2ccccc2P(C2CCCCC2)C2CCCCC2)c(C(C)C)c1"
OVERWRITE = "--overwrite" in sys.argv
COUNT = {"identical": 0, "written": 0}
NOT_DESCRIPTORS = {"smiles", "c_index", "x_index", "global_charge", "global_multiplicity", "global_stoichiometry", "global_converged",
                   "local_X", "local_Y", "local_Z", "local_NMR_pred", "from_cas", "from_hammett", "from_informer", "Halide"}


def write(frame: pd.DataFrame, path: Path) -> None:
    """Write frame to path. A file that exists is only compared byte for byte (--overwrite writes it again)."""
    if path.exists() and not OVERWRITE:
        assert path.read_bytes() == frame.to_csv(index=False).encode(), f"{path} differs from the table built here (--overwrite writes it again)"
        COUNT["identical"] += 1
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    COUNT["written"] += 1


def canonical(smiles: str) -> str:
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles), canonical=True, isomericSmiles=True)


def free_ligand(precatalyst: str) -> str:
    """The phosphine of a palladacycle precatalyst: remove Pd and keep the fragment with phosphorus."""
    mol = Chem.RWMol(Chem.MolFromSmiles(precatalyst))
    for atom in sorted((a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "Pd"), reverse=True):
        mol.RemoveAtom(atom)
    parts = Chem.GetMolFrags(mol.GetMol(), asMols=True, sanitizeFrags=False)
    phosphine = [p for p in parts if any(a.GetSymbol() == "P" for a in p.GetAtoms())]
    assert len(phosphine) == 1
    Chem.SanitizeMol(phosphine[0])
    return canonical(Chem.MolToSmiles(phosphine[0]))


# ---- yield data
source = pd.read_csv(DATA / "ahneman_CN" / "ahneman_cn_ord.csv")
NAME = {canonical(ring.format(X=x)): f"{name}_{x}" for name, ring in RINGS.items() for x in ("Cl", "Br", "I")}
ligand = {smi: free_ligand(smi) for smi in source["catalyst"].unique()}
rows = pd.DataFrame({
    "aryl_halide": source["aryl_halide"].map(canonical), "amine": source["amine"].map(canonical), "ligand": source["catalyst"].map(ligand),
    "base": source["base"].map(canonical), "additive": source["additive"].map(canonical), "YIELD": pd.to_numeric(source["YIELD"]),
    "ligand_name": source["catalyst_name"], "base_name": source["base_name"],
})
rows["aryl_halide_name"] = rows["aryl_halide"].map(NAME)
assert len(rows) == 4312 and rows.notna().all().all() and rows["YIELD"].between(0, 100).all()
assert [rows[c].nunique() for c in COLUMNS[:5]] == [15, 1, 4, 3, 24]
assert not rows.duplicated(COLUMNS[:5]).any()
assert rows.loc[rows.ligand_name == "XPhos", "ligand"].unique().tolist() == [canonical(XPHOS)]
assert rows.groupby("ligand_name")["ligand"].nunique().eq(1).all()
write(rows, DATA / "ahneman_CN" / "ahneman_cn_canonicalized.csv")

# ---- descriptor table
gao = pd.read_csv(DATA / "aryl_halide" / "gao_aryl_halide_autoqchem.csv")
columns = [c for c in gao.columns if c not in NOT_DESCRIPTORS]
table = gao[columns].rename(columns=lambda c: c.replace("local_", "carbon_")).astype(float)
table.insert(0, "smiles", gao["smiles"].map(canonical))
n_carbon, n_global = (sum(c.startswith(p) for c in table) for p in ("carbon_", "global_"))
assert len(table) == table["smiles"].nunique() == 762 and (n_carbon, n_global) == (16, 21) and np.isfinite(table.iloc[:, 1:]).all().all()
assert set(NAME) <= set(table["smiles"])
write(table, DATA / "aryl_halide" / "aryl_halide_descriptors.csv")

# ---- leave-one-aryl-halide-out splits
for name in rows["aryl_halide_name"].unique():
    held = (rows["aryl_halide_name"] == name).to_numpy()
    test, pool = rows.loc[held, COLUMNS], rows.loc[~held, COLUMNS].reset_index(drop=True)
    for seed in range(40, 50):
        order = np.random.default_rng(seed + 61_000).permutation(len(pool))
        n = int(round(0.1 * len(pool)))
        folder = DATA / "splits" / f"ArylHalide_{name}" / f"seed{seed}"
        write(pool.iloc[np.sort(order[n:])], folder / "train.csv")
        write(pool.iloc[np.sort(order[:n])], folder / "validation.csv")
        write(test, folder / "test.csv")
    print(f"{name:7s} test {len(test)} | train {len(pool) - n} | validation {n}")
print(f"{len(rows):,} reactions | {rows['aryl_halide_name'].nunique()} folds x 10 seeds | descriptor table {len(table)} aryl halides x "
      f"{n_carbon} carbon + {n_global} global")
print(f"{COUNT['identical']} existing files identical to the tables built here, {COUNT['written']} files written")
