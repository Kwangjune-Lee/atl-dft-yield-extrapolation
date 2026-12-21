"""Build every input table of the paper from the original files in data/.

Writes (paths relative to the repository root):
    data/monophosphine/monophosphine_canonicalized.csv     <- data/monophosphine/ligand_kraken_original.xlsx
    data/bisphosphine/bisphosphine_canonicalized.csv       <- data/bisphosphine/multiobjective_optimization_original.xlsx
    data/perera_SM/suzuki_perera_canonicalized.csv         <- data/perera_SM/suzuki_perera_original.xlsx
    data/splits/<split>/seed<seed>/{train,validation,test}.csv for seeds 40-49 and the splits
        SM_Test1 ... SM_Test4          public splits: three Perera ligands held out per split (PERERA_TEST_LIGANDS);
                                       validation = a seeded 10 % draw from the remaining reactions
        SM_MonoLOLO_<ligand>           Mono-LOLO, 8 folds: test = every reaction with one monophosphine;
                                       train/validation = the reactions with the other seven monophosphines
    For Mono-LOLO the reactions are the full Perera table (train + validation + test of SM_Test1,
    seed 40), and validation is 10 % of the remaining reactions drawn with numpy default_rng(seed + 61000).

An output that already exists is compared byte for byte with the rebuilt one and never overwritten: the run stops
with an error that lists every file that differs (pass --overwrite to replace them). A missing output is written.

The SMILES canonicalisation, descriptor-table readers and split reader are those of codes/models/model.py, so the
tables are exactly what the models read.

    python codes/data/prepare_data.py              (cwd anywhere; paths are resolved from this file)
    python codes/data/prepare_data.py --overwrite
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

HERE = Path(__file__).resolve().parent                     # codes/data/
ROOT = HERE.parents[1]                                     # repository root
MODEL_PATH = HERE.parent / "models" / "model.py"


def _load_model():
    """codes/models/model.py with its default options (it reads its options from sys.argv on import)."""
    argv = sys.argv
    sys.argv = [str(MODEL_PATH)]
    try:
        spec = importlib.util.spec_from_file_location("prepare_data_model", MODEL_PATH)
        module = importlib.util.module_from_spec(spec)
        sys.modules["prepare_data_model"] = module
        spec.loader.exec_module(module)
    finally:
        sys.argv = argv
    return module


M = _load_model()
from prepare_data_model import (  # noqa: E402
    BIDENTATE_QM_SOURCE,
    COMPONENT_COLS,
    MONO_QM_SOURCE,
    PERERA_ALL,
    PERERA_LIGAND_SMILES_TO_NAME,
    QM_TABLES,
    TABLE_QM_SOURCES,
    cached_canonical_smiles,
    canonical_perera_ligand_names,
    clean_smiles,
    complete_unique_descriptor_rows,
    dft_descriptor_columns,
    is_bidentate_ligand,
    ligand_display_name,
    qm_cfg,
    qm_table_label,
    read_qm_table,
    selected_descriptor_columns,
    smiles_inchikey14,
    split_slug,
    to_canonical_smiles,
    _require_columns,
    _smiles_col,
)

PERERA_SOURCE = ROOT / "data/perera_SM/suzuki_perera_canonicalized.csv"
PERERA_XLSX = ROOT / "data/perera_SM/suzuki_perera_original.xlsx"
LIGAND_KRAKEN_XLSX = ROOT / "data/monophosphine/ligand_kraken_original.xlsx"
LIGAND_KRAKEN_SHEET = "DFT_data"
LIGAND_MONOPHOSPHINE_CSV = QM_TABLES[MONO_QM_SOURCE].csv
BISPHOSPHINE_XLSX = ROOT / "data/bisphosphine/multiobjective_optimization_original.xlsx"
BISPHOSPHINE_XLSX_DATA_SHEET = "all_C2v"
BISPHOSPHINE_XLSX_NAME_SHEET = "Formulas_SMILES"
LIGAND_BISPHOSPHINE_CSV = QM_TABLES[BIDENTATE_QM_SOURCE].csv
SPLIT_SEEDS = (40, 41, 42, 43, 44, 45, 46, 47, 48, 49)
VAL_RATIO = 0.1

# Leave-one-ligand-out splits (same rule as ensure_lolo_splits in codes/models/model_mono_lolo.py).
LOLO_SOURCE_SPLIT, LOLO_SOURCE_SEED = "SM_Test1", 40   # train + validation + test = the full Perera table
LOLO_SEED_OFFSET = 61_000
LOLO_VALIDATION_FRACTION = 0.1
MONO_LOLO_LIGANDS = (("PtBu3", "P(tBu)3"), ("PPh3", "P(Ph)3"), ("AmPhos", "AmPhos"), ("PCy3", "P(Cy)3"),
                     ("PoTol3", "P(o-Tol)3"), ("CataCXiumA", "CataCXium A"), ("SPhos", "SPhos"), ("XPhos", "XPhos"))
PERERA_LIGAND_NAME_TO_SMILES = {
    name: smiles
    for smiles, name in PERERA_LIGAND_SMILES_TO_NAME.items()
    if smiles
}
PERERA_PRODUCT = "Cc1ccc2c(cnn2C2CCCCO2)c1-c1ccc2ncccc2c1"
BIDENTATE_LIGANDS = ("Xantphos", "dppf", "dtbpf")
_ENANTIOMER_ID_RE = re.compile(r"_1$")
PERERA_TEST_LIGANDS = {
    1: ("AmPhos", "CataCXium A", "Xantphos"),
    2: ("P(Ph)3", "P(Cy)3", "P(o-Tol)3"),
    3: ("P(tBu)3", "dtbpf", "dppf"),
    4: ("None", "SPhos", "XPhos"),
}
PERERA_XLSX_SHEET = "Sheet1"
PERERA_NAME_TO_SMILES = {
    "reactant_1": {
        "6-Bromoquinoline": "Brc1ccc2ncccc2c1",
        "6-Iodoquinoline": "Ic1ccc2ncccc2c1",
        "6-Quinolineboronic acid pinacol ester": "CC1(C)OB(c2ccc3ncccc3c2)OC1(C)C",
        "6-chloroquinoline": "Clc1ccc2ncccc2c1",
        "6-quinoline-boronic acid hydrochloride": "OB(O)c1ccc2ncccc2c1",
        "6-triflatequinoline": "O=S(=O)(Oc1ccc2ncccc2c1)C(F)(F)F",
        "Potassium quinoline-6-trifluoroborate": "F[B-](F)(F)c1ccc2ncccc2c1.[K+]",
    },
    "reactant_2": {
        "2a, Boronic Acid": "Cc1ccc2c(cnn2C2CCCCO2)c1B(O)O",
        "2b, Boronic Ester": "Cc1ccc2c(cnn2C2CCCCO2)c1B1OC(C)(C)C(C)(C)O1",
        "2c, Trifluoroborate": "Cc1ccc2c(cnn2C2CCCCO2)c1[B-](F)(F)F.[K+]",
        "2d, Bromide": "Cc1ccc2c(cnn2C2CCCCO2)c1Br",
    },
    "ligand": PERERA_LIGAND_NAME_TO_SMILES,
    "base": {
        "CsF": "[Cs+].[F-]",
        "Et3N": "CCN(CC)CC",
        "K3PO4": "O=P([O-])([O-])[O-].[K+].[K+].[K+]",
        "KOH": "[K+].[OH-]",
        "LiOtBu": "CC(C)(C)[O-].[Li+]",
        "NaHCO3": "O=C([O-])O.[Na+]",
        "NaOH": "[Na+].[OH-]",
    },
    "solvent": {
        "DMF": "CN(C)C=O.O",
        "MeCN": "CC#N.O",
        "MeOH": "CO.O",
        "MeOH/H2O_V2 9:1": "CO.O",
        "THF": "C1CCOC1.O",
        "THF_V2": "C1CCOC1.O",
    },
}
PERERA_XLSX_COLUMNS = {
    "reactant_1": "Reactant_1_Name",
    "reactant_2": "Reactant_2_Name",
    "ligand": "Ligand_Short_Hand",
    "base": "Reagent_1_Short_Hand",
    "solvent": "Solvent_1_Short_Hand",
}
QM_TABLE_SHA256 = {
    "monophosphine": "fa2092d4caa1fa3c0cd702228100f61284de3107a892e48c715f0a12f3e2a037",
    "bisphosphine": "d7f2c1f41e47fd55aa1504cf1ac2467c677c10b4dab1e3015aaa846b6fccde63",
}
QM_TABLE_SHA256_COLUMNS = {
    "monophosphine": (
        "vbur_vbur_min",
        "nbo_lp_P_occ_boltz",
        "nbo_lp_P_e_boltz",
        "fmo_e_homo_boltz",
        "vbur_vbur_delta",
        "vbur_max_delta_qvbur_boltz",
        "vbur_far_vbur_boltz",
        "sterimol_L_vburminconf",
    ),
    "bisphosphine": (
        "bite_angle",
        "P_Pd_bond_occ_avg",
        "NoPd_P_LP_eng_avg",
        "NoPd_P_LP_occ_avg",
        "Pd_NBO",
        "Vbur%_3.0_Ang",
    ),
}

# ============================================================================= outputs
OUTPUTS: dict[Path, bytes] = {}


def _write_csv(df: pd.DataFrame, path: Path) -> Path:
    """Queue a table; emit() writes it or compares it with the file on disk."""
    OUTPUTS[path] = df.to_csv(index=False).encode("utf-8")
    return path

def clean_perera_component(value) -> str:
    text = clean_smiles(value) or ""
    return "" if text.lower() == "none" else text

def validate_perera_source(df: pd.DataFrame) -> pd.Series:
    required = {"reactant_1", "reactant_2", "ligand", "base", "solvent", "yield"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Perera source is missing columns: {sorted(missing)}")
    ligand_key = df["ligand"].map(clean_perera_component)
    unknown = sorted(set(ligand_key).difference(PERERA_LIGAND_SMILES_TO_NAME))
    if unknown:
        raise ValueError(f"Unrecognized canonical ligand SMILES: {unknown}")
    for col in ("reactant_1", "reactant_2", "solvent"):
        if df[col].map(clean_perera_component).eq("").any():
            raise ValueError(f"Unexpected missing value in required column {col}")
    yields = pd.to_numeric(df["yield"], errors="coerce")
    if yields.isna().any() or (~yields.between(0, 100, inclusive="both")).any():
        raise ValueError(
            "Perera yield contains missing, non-numeric, or out-of-range values"
        )
    if Chem.MolFromSmiles(PERERA_PRODUCT) is None:
        raise ValueError("Constant Suzuki product SMILES is not RDKit-valid")
    return ligand_key.map(PERERA_LIGAND_SMILES_TO_NAME)

def split_train_val(df: pd.DataFrame, seed: int, val_ratio: float = VAL_RATIO):
    if len(df) < 2:
        raise ValueError("Need at least 2 rows to split train/validation.")
    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n_val = min(max(1, int(round(len(shuffled) * val_ratio))), len(shuffled) - 1)
    return shuffled.iloc[n_val:].reset_index(drop=True), shuffled.iloc[:n_val].reset_index(
        drop=True
    )

def parse_split_id(name: str) -> int:
    slug = split_slug(name)
    if not slug.startswith("SM_Test"):
        raise ValueError(f"Expected SM_TestN or {PERERA_ALL}, got {name}")
    test_id = int(slug[len("SM_Test") :])
    if test_id not in PERERA_TEST_LIGANDS:
        raise ValueError(f"Unknown Perera split {slug}")
    return test_id


def canonicalize_smiles_column(
    series: pd.Series, *, label: str
) -> tuple[pd.Series, pd.Series]:
    raw = series.fillna("").astype(str).str.strip()
    raw = raw.mask(raw.str.lower().eq("nan"), "")
    canon = raw.map(lambda s: cached_canonical_smiles(s) if s else None)
    empty = raw.eq("")
    failed = ~empty & canon.isna()
    n_fail = int(failed.sum())
    if n_fail:
        print(f"dropping {n_fail} {label} rows with RDKit-unparseable SMILES", flush=True)
        for smi in raw.loc[failed].tolist():
            print(f"  RDKit fail: {smi}", flush=True)
    print(
        f"{label} SMILES: {int((canon.notna() & (canon == raw)).sum())} already canonical, "
        f"{int((canon.notna() & (canon != raw)).sum())} rewritten, "
        f"{n_fail} unparseable dropped, {int(empty.sum())} empty dropped",
        flush=True,
    )
    return canon.fillna(""), canon.notna()

def canonicalize_component_frame(
    df: pd.DataFrame,
    *,
    label: str,
    stereo_free_cols: tuple[str, ...] = (),
) -> pd.DataFrame:
    out = df.copy()
    n_changed = 0
    optional = {"ligand", "base"}
    stereo_free = set(stereo_free_cols)
    for col in COMPONENT_COLS:
        values = []
        for raw in out[col].tolist():
            text = clean_smiles(raw) or ""
            canon = to_canonical_smiles(
                text,
                allow_empty=col in optional,
                isomeric=col not in stereo_free,
            )
            n_changed += int(bool(text) and canon != text)
            values.append(canon)
        out[col] = values
    if n_changed:
        print(f"canonicalized {n_changed} {label} component SMILES", flush=True)
    else:
        print(f"{label} component SMILES already canonical", flush=True)
    return out

def canonicalize_perera_frame(df: pd.DataFrame) -> pd.DataFrame:
    return canonicalize_component_frame(df, label="Perera")

def is_enantiomer_ligand_id(value) -> bool:
    return bool(_ENANTIOMER_ID_RE.search(str(value).strip()))

def _apply_canonical_smiles(table: pd.DataFrame, label: str) -> pd.DataFrame:
    out = table.copy()
    col = _smiles_col(out)
    canon, keep = canonicalize_smiles_column(out[col], label=label)
    out["smiles"] = canon
    if col != "smiles":
        out[col] = canon
    return out.loc[keep].reset_index(drop=True)

def build_monophosphine_canonicalized_csv(
    xlsx: Path = LIGAND_KRAKEN_XLSX,
    sheet: str = LIGAND_KRAKEN_SHEET,
    out_csv: Path = LIGAND_MONOPHOSPHINE_CSV,
) -> Path:
    if not xlsx.is_file():
        raise FileNotFoundError(f"Monophosphine xlsx not found: {xlsx}")
    table = pd.read_excel(xlsx, sheet_name=sheet)
    desc = dft_descriptor_columns(table)
    n_raw = len(table)
    out = _apply_canonical_smiles(table, "monophosphine canonicalized")
    keep_cols = [c for c in ("ID", "molecule_id", "smiles") if c in out.columns] + desc
    out = out.loc[:, keep_cols]
    _write_csv(out, out_csv)
    print(
        f"built {out_csv.relative_to(ROOT)} ({len(out)} ligands; {n_raw} descriptor rows, "
        f"{n_raw - len(out)} unparseable SMILES dropped)",
        flush=True,
    )
    return out_csv

def build_bisphosphine_canonicalized_csv(
    xlsx: Path = BISPHOSPHINE_XLSX,
    out_csv: Path = LIGAND_BISPHOSPHINE_CSV,
) -> Path:
    if not xlsx.is_file():
        raise FileNotFoundError(f"Bisphosphine xlsx not found: {xlsx}")
    data = pd.read_excel(xlsx, sheet_name=BISPHOSPHINE_XLSX_DATA_SHEET)
    names = pd.read_excel(xlsx, sheet_name=BISPHOSPHINE_XLSX_NAME_SHEET)
    _require_columns(names, ("Ligand ID", "Ligand", "SMILES"), f"{xlsx.name} [{BISPHOSPHINE_XLSX_NAME_SHEET}]")
    if data.empty or "X" not in data.columns:
        raise ValueError(f"{xlsx.name} [{BISPHOSPHINE_XLSX_DATA_SHEET}] has no X column")
    header = data.iloc[0]
    table = data.iloc[1:].copy()
    rename = {
        col: str(header[col]).strip()
        for col in table.columns
        if col not in ("X", "smiles")
    }
    if any(not name or name.lower() == "nan" for name in rename.values()):
        raise ValueError("Empty descriptor name in bisphosphine header row")
    table = table.rename(columns=rename)
    if len(set(table.columns)) != len(table.columns):
        raise ValueError(f"Duplicate descriptor names in {xlsx.name} [{BISPHOSPHINE_XLSX_DATA_SHEET}]")
    n_raw = len(table)
    enantiomer = table["X"].map(is_enantiomer_ligand_id)
    n_enantiomer = int(enantiomer.sum())
    table = table.loc[~enantiomer].copy()
    table["ligand_id"] = table["X"].astype(str).str.strip()
    names = names.copy()
    names["ligand_id"] = names["Ligand ID"].astype(str).str.strip()
    names["Ligand"] = names["Ligand"].fillna("").astype(str).str.strip()
    names["SMILES"] = names["SMILES"].fillna("").astype(str).str.strip()
    name_key = names.drop_duplicates("ligand_id", keep="first")[["ligand_id", "Ligand", "SMILES"]]
    n_before_join = len(table)
    table = table.merge(name_key, on="ligand_id", how="inner")
    n_unmatched = n_before_join - len(table)
    desc_cols = [c for c in table.columns if c not in {"X", "smiles", "ligand_id", "Ligand", "SMILES"}]
    n_joined = len(table)
    out = _apply_canonical_smiles(
        table.loc[:, ["ligand_id", "Ligand", "SMILES", *desc_cols]],
        "bisphosphine canonicalized",
    )
    n_unparseable = n_joined - len(out)
    if "smiles" in out.columns and "SMILES" in out.columns:
        out = out.drop(columns=["smiles"])
    _write_csv(out, out_csv)
    print(
        f"built {out_csv.relative_to(ROOT)} ({len(out)} ligands; {n_raw} descriptor rows, "
        f"{n_enantiomer} enantiomer ids *_1 dropped, {n_unmatched} unmatched "
        f"to {BISPHOSPHINE_XLSX_NAME_SHEET}, {n_unparseable} unparseable SMILES dropped)",
        flush=True,
    )
    return out_csv

@lru_cache(maxsize=1)
def load_canonical_perera() -> pd.DataFrame:
    if not PERERA_SOURCE.is_file():
        raise FileNotFoundError(f"Perera source CSV not found: {PERERA_SOURCE}")
    return canonicalize_perera_frame(pd.read_csv(PERERA_SOURCE))

def _ligands_in_source(wanted: set[str], source: str) -> set[str]:
    """Canonical query SMILES that have a complete descriptor row."""
    cfg = qm_cfg(source)
    table = read_qm_table(source)
    desc_cols = selected_descriptor_columns(table, source)
    complete, _, _ = complete_unique_descriptor_rows(table, desc_cols)
    present = set(complete["smiles"].tolist())
    found = wanted & present
    if not cfg.match_inchikey:
        return found
    by_key: dict[str, str] = {}
    for smiles in complete["smiles"].tolist():
        key = smiles_inchikey14(smiles)
        if key and key not in by_key:
            by_key[key] = smiles
    for query in wanted - found:
        key = smiles_inchikey14(query)
        if key and key in by_key:
            found.add(query)
    return found

def _report_ligand_coverage(
    ligand_smiles: list[str],
    found_by_source: dict[str, set[str]],
    label: str | None,
) -> None:
    title = label or "suzuki ligand"
    noun = label or "Suzuki ligand"
    unique = sorted(set(ligand_smiles), key=lambda smi: (ligand_display_name(smi), smi))
    for source, found in found_by_source.items():
        n_in = n_out = 0
        print(f"{title} vs {qm_table_label(source)}:", flush=True)
        for smiles in unique:
            name = ligand_display_name(smiles)
            if smiles and smiles in found:
                n_in += 1
                print(f"  IN  {name:14s}  {smiles}", flush=True)
            else:
                n_out += 1
                reason = "empty SMILES" if not smiles else "SMILES not in table or non-finite"
                print(f"  OUT {name:14s}  {reason}  {smiles!r}", flush=True)
        print(
            f"{source} coverage: {n_in} in / {n_out} out "
            f"(of {len(unique)} unique {noun}s)",
            flush=True,
        )

def qm_ligands_found(
    ligand_smi: list[str],
    sources: tuple[str, ...] | None = None,
    *,
    coverage_label: str | None = None,
    report: bool = True,
) -> tuple[set[str], dict[str, set[str]]]:
    sources = tuple(sources or TABLE_QM_SOURCES)
    wanted = {cached_canonical_smiles(smi) or smi for smi in ligand_smi if smi}
    wanted.discard("")
    found_by_source = {source: _ligands_in_source(wanted, source) for source in sources}
    found: set[str] = set()
    for source in sources:
        found.update(found_by_source[source])
    if report:
        _report_ligand_coverage(ligand_smi, found_by_source, coverage_label)
    return found, found_by_source

def load_perera_split(
    split_name: str,
    *,
    test_ligands: tuple[str, ...] | None = None,
    exclude_ligand_none: bool = False,
    split_label: str = "SM_Test",
) -> tuple[pd.DataFrame, pd.DataFrame, set[str], dict[str, set[str]]]:
    df = load_canonical_perera()
    ligand_names = validate_perera_source(df)
    holdout = (
        test_ligands
        if test_ligands is not None
        else PERERA_TEST_LIGANDS[parse_split_id(split_name)]
    )
    is_test = ligand_names.isin(holdout)
    ligand_smi = df["ligand"].map(lambda x: to_canonical_smiles(x, allow_empty=True))
    base_smi = df["base"].map(lambda x: to_canonical_smiles(x, allow_empty=True))
    found, found_by_source = qm_ligands_found(ligand_smi.tolist())
    is_ligand_none = ligand_names == "None"
    is_base_none = base_smi.eq("")
    is_bidentate = ligand_smi.map(is_bidentate_ligand)
    keep_row = ligand_smi.isin(found) | is_bidentate | is_ligand_none
    if exclude_ligand_none:
        print(
            f"excluding ligand None: {int(is_ligand_none.sum())} rows",
            flush=True,
        )
        keep_row = keep_row & ~is_ligand_none
    else:
        print(
            f"keeping ligand None in yield set: {int((is_ligand_none & keep_row).sum())} rows "
            f"(cdt uses m_l=0)",
            flush=True,
        )
    dropped = ligand_names.loc[~keep_row]
    print(
        f"keeping base None in yield set: {int((is_base_none & keep_row).sum())} rows "
        f"(cdt uses m_b=0)",
        flush=True,
    )
    print(
        "keeping P=2 ligands in yield set; those with bisphosphine descriptors "
        "use bidentate_ligand_mlp, P!=2 use mono_ligand_mlp, others are yield-only: "
        + ", ".join(BIDENTATE_LIGANDS),
        flush=True,
    )
    print(f"  P=2 rows kept: {int((is_bidentate & keep_row).sum())}")
    print("dropped yield rows by ligand:", flush=True)
    for name, n in dropped.value_counts().sort_index().items():
        print(f"  {name}: {n} rows")
    print(
        f"kept {int(keep_row.sum()):,} / {len(df):,} rows "
        f"(dropped {int((~keep_row).sum()):,})",
        flush=True,
    )
    keep = list(COMPONENT_COLS) + ["yield"]
    n_train_split = int((~is_test).sum())
    n_test_split = int(is_test.sum())
    train_df = df.loc[~is_test & keep_row, keep].reset_index(drop=True).rename(columns={"yield": "YIELD"})
    test_df = df.loc[is_test & keep_row, keep].reset_index(drop=True).rename(columns={"yield": "YIELD"})
    print(
        f"{split_label} split after filters | "
        f"train {len(train_df):,} (was {n_train_split:,}) | "
        f"test {len(test_df):,} (was {n_test_split:,})",
        flush=True,
    )
    if train_df.empty:
        raise ValueError("No training rows left after yield-set filters")
    if test_df.empty:
        raise ValueError(f"No test rows left for {split_name} after yield-set filters")
    return train_df, test_df, found, found_by_source

def _same_role_frame(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    columns = [*COMPONENT_COLS, "YIELD"]
    if list(left.columns) != columns:
        return False
    if list(right.columns) != list(left.columns) or len(left) != len(right):
        return False
    for col in COMPONENT_COLS:
        a = left[col].fillna("").astype(str).to_numpy()
        b = right[col].fillna("").astype(str).to_numpy()
        if not np.array_equal(a, b):
            return False
    return np.array_equal(
        left["YIELD"].to_numpy(dtype=np.float64),
        right["YIELD"].to_numpy(dtype=np.float64),
    )

def _qm_table_sha256(source: str) -> str:
    table = read_qm_table(source)
    desc = list(QM_TABLE_SHA256_COLUMNS[source])
    values = table.loc[:, desc].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
    smiles = "\n".join(table["smiles"].tolist()).encode()
    return hashlib.sha256(values.tobytes() + smiles).hexdigest()

def perera_frame_from_xlsx(xlsx: Path = PERERA_XLSX) -> pd.DataFrame:
    if not xlsx.is_file():
        raise FileNotFoundError(f"Perera xlsx not found: {xlsx}")
    original = pd.read_excel(xlsx, sheet_name=PERERA_XLSX_SHEET)
    frame = pd.DataFrame()
    for dest, source in PERERA_XLSX_COLUMNS.items():
        if source not in original.columns:
            raise ValueError(f"{xlsx.name} is missing {source}")
        names = original[source].map(lambda value: "" if pd.isna(value) else str(value).strip())
        unknown = sorted(set(names).difference(PERERA_NAME_TO_SMILES[dest]).difference({""}))
        if unknown:
            raise ValueError(f"Unmapped {source}: {unknown}")
        frame[dest] = names.map(lambda name: "" if name == "" else PERERA_NAME_TO_SMILES[dest][name])
    if "Product_Yield_PCT_Area_UV" not in original.columns:
        raise ValueError(f"{xlsx.name} is missing Product_Yield_PCT_Area_UV")
    frame["yield"] = pd.to_numeric(original["Product_Yield_PCT_Area_UV"], errors="coerce")
    if frame["yield"].isna().any():
        raise ValueError("Perera xlsx yield contains missing or non-numeric values")
    return canonicalize_perera_frame(frame)

def _perera_frames_equal(built: pd.DataFrame, current: pd.DataFrame) -> bool:
    if list(built.columns) != list(current.columns) or len(built) != len(current):
        return False
    for col in ("reactant_1", "reactant_2", "ligand", "base", "solvent"):
        left = built[col].map(lambda value: "" if pd.isna(value) else str(value))
        right = current[col].map(lambda value: "" if pd.isna(value) else str(value))
        if not left.equals(right):
            return False
    return np.array_equal(
        built["yield"].to_numpy(dtype=np.float64),
        current["yield"].to_numpy(dtype=np.float64),
    )

def _dataset_fields(frame: pd.DataFrame):
    dataset = M.make_role_dataset(frame)
    return (
        dataset.electrophiles,
        dataset.organoborons,
        dataset.ligands,
        dataset.bases,
        dataset.solvents,
        dataset.m_l,
        dataset.m_b,
        dataset.m_bi,
        dataset.yields,
    )

# ============================================================================= splits
def public_split(split: str) -> dict[int, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    full_train, test, _found, _by_source = load_perera_split(split)
    frames = {}
    for seed in SPLIT_SEEDS:
        train_df, val_df = split_train_val(full_train, seed=seed, val_ratio=VAL_RATIO)
        frames[seed] = (train_df, val_df, test)
    return frames


def lolo_split(held_out: str) -> dict[int, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """Test = every reaction with the held-out ligand. Mono-LOLO keeps only the other monophosphine reactions
    (no bisphosphine, no ligand-free rows). Validation = 10 % of the rest."""
    folder = M.prepared_split_dir(LOLO_SOURCE_SPLIT, LOLO_SOURCE_SEED)
    rows = pd.concat([M.read_prepared_role_csv(folder / f"{name}.csv") for name in ("train", "validation", "test")],
                     ignore_index=True)
    canonical = [to_canonical_smiles(value, allow_empty=True) for value in rows["ligand"]]
    names = [ligand_display_name(smi) if smi else "None" for smi in canonical]
    is_held_out = np.array([name == held_out for name in names])
    if not is_held_out.any():
        raise ValueError(f"No Perera reactions with ligand {held_out}")
    keep = ~is_held_out & np.array([M.smiles_phosphorus_count(smi) == 1 for smi in canonical])
    test, pool = rows[is_held_out], rows[keep].reset_index(drop=True)
    columns = [*COMPONENT_COLS, "YIELD"]
    frames = {}
    for seed in SPLIT_SEEDS:
        order = np.random.default_rng(seed + LOLO_SEED_OFFSET).permutation(len(pool))
        n_validation = int(round(LOLO_VALIDATION_FRACTION * len(pool)))
        frames[seed] = (pool.iloc[np.sort(order[n_validation:])].loc[:, columns],
                        pool.iloc[np.sort(order[:n_validation])].loc[:, columns],
                        test.loc[:, columns])
    return frames


def queue_split(split: str, frames) -> None:
    for seed, (train_df, val_df, test_df) in frames.items():
        folder = M.prepared_split_dir(split, seed)
        _write_csv(train_df, folder / "train.csv")
        _write_csv(val_df, folder / "validation.csv")
        _write_csv(test_df, folder / "test.csv")


def check_split(split: str, frames) -> None:
    """Round trip: the files on disk read back (with the model's reader) to the frames built here."""
    for seed, (train_df, val_df, test_df) in frames.items():
        loaded = M.load_prepared_role_split(split, seed)
        built = tuple(f.reset_index(drop=True) for f in (train_df, val_df, test_df))
        if not all(_same_role_frame(a, b) for a, b in zip(loaded, built)):
            raise RuntimeError(f"{split} seed {seed}: files on disk do not read back to the built split")
        if seed == SPLIT_SEEDS[0]:
            for label, a, b in zip(("train", "validation", "test"), built, loaded):
                if _dataset_fields(a) != _dataset_fields(b):
                    raise RuntimeError(f"{split} seed {seed} {label}: model rows differ")
    train_df, val_df, test_df = frames[SPLIT_SEEDS[0]]
    print(f"{split} | train {len(train_df)} | validation {len(val_df)} | test {len(test_df)} "
          f"| seeds {','.join(str(seed) for seed in SPLIT_SEEDS)}", flush=True)


# ============================================================================= write / compare
def emit(overwrite: bool) -> list[Path]:
    """Write queued tables that are missing; compare the others byte for byte. Returns the paths that differ."""
    differ = []
    counts = {"written": 0, "unchanged": 0, "replaced": 0}
    for path, content in OUTPUTS.items():
        if path.is_file():
            if path.read_bytes() == content:
                counts["unchanged"] += 1
                continue
            if not overwrite:
                differ.append(path)
                continue
            counts["replaced"] += 1
        else:
            counts["written"] += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.name}.tmp")
        temporary.write_bytes(content)
        temporary.replace(path)
    OUTPUTS.clear()
    print(f"files: {counts['unchanged']} identical to the rebuild, {counts['written']} written, "
          f"{counts['replaced']} replaced, {len(differ)} differ", flush=True)
    for path in differ:
        print(f"  DIFFERS (kept, not overwritten): {path.relative_to(ROOT)}", flush=True)
    return differ


def _clear_table_caches() -> None:
    for name in ("read_monophosphine_table", "read_bisphosphine_table"):
        reader = getattr(M, name, None)
        if hasattr(reader, "cache_clear"):
            reader.cache_clear()
    load_canonical_perera.cache_clear()


# ============================================================================= main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--overwrite", action="store_true", help="replace outputs that differ from the rebuild")
    overwrite = parser.parse_args().overwrite
    differ: list[Path] = []
    print("validation seeds: " + ", ".join(str(seed) for seed in SPLIT_SEEDS), flush=True)

    # 1. descriptor tables and the Perera reaction table
    build_monophosphine_canonicalized_csv()
    build_bisphosphine_canonicalized_csv()
    _write_csv(perera_frame_from_xlsx(), PERERA_SOURCE)
    differ += emit(overwrite)
    _clear_table_caches()
    for source, expected in QM_TABLE_SHA256.items():
        digest = _qm_table_sha256(source)
        if digest != expected:
            raise RuntimeError(f"{source} descriptor table changed: {digest}")
        print(f"{source} selected descriptors unchanged", flush=True)
    if not _perera_frames_equal(perera_frame_from_xlsx(), load_canonical_perera()):
        raise RuntimeError(f"{PERERA_SOURCE.name} does not match {PERERA_XLSX.name}")

    # 2. public splits (the Mono-LOLO splits are drawn from SM_Test1 seed 40, so these go to disk first)
    public = {f"SM_Test{i}": public_split(f"SM_Test{i}") for i in sorted(PERERA_TEST_LIGANDS)}
    for split, frames in public.items():
        queue_split(split, frames)
    differ += emit(overwrite)

    # 3. Mono-LOLO splits
    lolo = {}
    for slug, name in MONO_LOLO_LIGANDS:
        lolo[f"SM_MonoLOLO_{slug}"] = lolo_split(name)
    for split, frames in lolo.items():
        queue_split(split, frames)
    differ += emit(overwrite)

    if differ:
        raise SystemExit(f"{len(differ)} existing files differ from the rebuild (listed above); nothing was "
                         f"overwritten. Re-run with --overwrite to replace them.")
    for split, frames in {**public, **lolo}.items():
        check_split(split, frames)
    print(f"prepared splits: {M.PREPARED_SPLIT_DIR}", flush=True)


if __name__ == "__main__":
    main()
