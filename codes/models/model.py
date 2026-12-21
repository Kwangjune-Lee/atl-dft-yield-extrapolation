"""Yield model of the public splits (SM_Test1-4); run through codes/train_public.py, which imports this file by path and
patches it per model.

Model: frozen MoLFormer embeddings (masked mean over tokens, 768-d) of the five reaction components -> one MLP per
component (two ligand MLPs: monophosphine and bisphosphine; a ligand with exactly two P atoms uses the bisphosphine MLP)
-> reactant and condition vectors -> yield regressor. Each descriptor corpus has a linear descriptor head on the output
of its own ligand MLP.

Loss on a minibatch (--lambda-qm is required; 0 trains on the yield loss only):

    L = MSE(yield / 100) + lambda_qm * sum over corpora s of mean_j MSE_{s,j}

where MSE_{s,j} is the minibatch MSE of descriptor j of corpus s on targets z-scored with the corpus mean and standard
deviation (ddof 0). Every descriptor of a corpus has the same weight 1/n_s. Each yield batch is paired with one batch
of every active descriptor corpus; the descriptor batch size is chosen so that one yield epoch passes once over the
corpus. The corpora are the external Kraken (monophosphine) and Dotson (bisphosphine) tables without the Perera ligands.
--shuffle-qm-targets permutes the ligand -> descriptor rows within each corpus once per run (shuffled-target control);
--no-mono-qm / --no-bis-qm drop one corpus from the loss.

Checkpoint selection: the epoch with the lowest validation MSE (yield percentage points, strict improvement); every
epoch is trained.

Descriptor target set of each corpus (command line):

  --mono-targets  comma list of Kraken suffix sets: all (190), boltz (78), min (28), max (28), delta (28), vburminconf (28)
  --bis-targets   comma list of bisphosphine sets: min (53), max (53), avg (53), delta (53 derived max - min)
  --bis-other     also use the 22 bisphosphine columns that have no _min/_max/_avg variant (Pd_LP_*, bite, Vbur%_*, Homo,
                  Lumo, dipole, ...); --no-bis-other (default) leaves them out

The paper uses --mono-targets delta --bis-targets min,max,avg --bis-other (train_public.TARGETS: 28 + 181 columns).
Run name <RUN_NAME_BASE>_m<mono sets>_b<bis sets>[+other]; the head sizes follow the selected counts.

Example (from the repository root; standard runs go through codes/train_public.py):
    python codes/models/model.py SM_Test1 --mono-targets delta --bis-targets min,max,avg --bis-other --lambda-qm 0.01 --save 2
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import gc
import random
import re
from functools import lru_cache

import transformers
from rdkit import Chem, RDLogger
from torch.utils.data import Dataset
from transformers import AutoModel, AutoTokenizer

RDLogger.DisableLog("rdApp.*")


ROOT = Path(__file__).resolve().parents[2]  # repository root (this file lives in codes/models/)



CHECKPOINT_DIR = ROOT / "checkpoints"
LOG_DIR = ROOT / "logs"   # run log and summary csv; the training scripts set logs/<model>/<split family>/
RUN_NAME_BASE = "model"
RUN_NAME = RUN_NAME_BASE  # + target-set tag, set by _configure_all_descriptor_candidates()
PREPARED_SPLIT_DIR = ROOT / "data" / "splits"
COMPONENT_COLS = ("reactant_1", "reactant_2", "ligand", "base", "solvent")
ENCODER_NAME = "ibm/MoLFormer-XL-both-10pct"
D_MODEL = 768
D_COND = 64
D_RXN = 64
D_YIELD_IN = D_RXN * 4
YIELD_SCALE = 100.0
DROPOUT = 0.1
EPOCHS = int(os.environ.get("QM_EPOCHS", "100"))  # QM_EPOCHS overrides the number of training epochs
BATCH_SIZE = 32
LR = 1e-4
WEIGHT_DECAY = 0.01
EMPTY_SMILES = "*"
REPEAT_SEEDS = tuple(int(v) for v in os.environ.get("QM_SEEDS", "40,41,42,43,44,45,46,47,48,49").split(","))  # env override
PERERA_SPLITS = (
    "SM_Test1",
    "SM_Test2",
    "SM_Test3",
    "SM_Test4",
)
PERERA_ALL = "SM_All"
N_MONOPHOSPHINE_DFT = 190
_TRANSFORMERS_MAJOR = int(transformers.__version__.split(".")[0])
ENCODER_REVISION = (
    "361063d0ad524ef77cf39b08469f6be770dc550f"
    if _TRANSFORMERS_MAJOR >= 5
    else "7b12d946c181a37f6012b9dc3b002275de070314"
)
_BORON_ATOM_RE = re.compile(r"B(?!r)")
PERERA_LIGAND_SMILES_TO_NAME = {
    "CC(C)(C)P(C(C)(C)C)C(C)(C)C": "P(tBu)3",
    "c1ccc(P(c2ccccc2)c2ccccc2)cc1": "P(Ph)3",
    "CN(C)c1ccc(P(C(C)(C)C)C(C)(C)C)cc1": "AmPhos",
    "C1CCC(P(C2CCCCC2)C2CCCCC2)CC1": "P(Cy)3",
    "Cc1ccccc1P(c1ccccc1C)c1ccccc1C": "P(o-Tol)3",
    "CCCCP(C12CC3CC(CC(C3)C1)C2)C12CC3CC(CC(C3)C1)C2": "CataCXium A",
    "COc1cccc(OC)c1-c1ccccc1P(C1CCCCC1)C1CCCCC1": "SPhos",
    "CC(C)(C)P(c1cc[cH-]c1)C(C)(C)C.CC(C)(C)P(c1cc[cH-]c1)C(C)(C)C.[Fe+2]": "dtbpf",
    "CC(C)c1cc(C(C)C)c(-c2ccccc2P(C2CCCCC2)C2CCCCC2)c(C(C)C)c1": "XPhos",
    "[Fe+2].c1ccc(P(c2ccccc2)c2cc[cH-]c2)cc1.c1ccc(P(c2ccccc2)c2cc[cH-]c2)cc1": "dppf",
    "CC1(C)c2cccc(P(c3ccccc3)c3ccccc3)c2Oc2c(P(c3ccccc3)c3ccccc3)cccc21": "Xantphos",
    "": "None",
}



@dataclass(frozen=True)
class SplitFamily:
    """The Perera split family: its member splits and the alias that runs all of them."""

    key: str
    label: str
    splits: tuple[str, ...]
    all_name: str

    @property
    def qm_sources(self) -> tuple[str, ...]:
        return TABLE_QM_SOURCES


def perera_family() -> SplitFamily:
    return SplitFamily(key="perera", label="Perera", splits=tuple(PERERA_SPLITS), all_name=PERERA_ALL)



@dataclass(frozen=True)
class QmTable:
    name: str
    csv: Path
    label: str
    descriptors: tuple[str, ...]
    match_inchikey: bool = False
    require_p2: bool = False

    @property
    def n_desc(self) -> int:
        return len(self.descriptors)



MONO_QM_SOURCE = "monophosphine"



BIDENTATE_QM_SOURCE = "bisphosphine"



QM_TABLES = {
    MONO_QM_SOURCE: QmTable(
        name=MONO_QM_SOURCE,
        csv=ROOT / "data/monophosphine/monophosphine_canonicalized.csv",
        label="monophosphine/monophosphine_canonicalized.csv",
        descriptors=(),
    ),
    BIDENTATE_QM_SOURCE: QmTable(
        name=BIDENTATE_QM_SOURCE,
        csv=ROOT / "data/bisphosphine/bisphosphine_canonicalized.csv",
        label="bisphosphine/bisphosphine_canonicalized.csv",
        descriptors=(),
        match_inchikey=True,
        require_p2=True,
    ),
}



TABLE_QM_SOURCES = (MONO_QM_SOURCE, BIDENTATE_QM_SOURCE)



def qm_cfg(source: str) -> QmTable:
    try:
        return QM_TABLES[source]
    except KeyError as exc:
        raise ValueError(
            f"Unknown QM source {source!r}; expected one of {TABLE_QM_SOURCES}"
        ) from exc



def selected_descriptor_names(source: str) -> list[str]:
    return list(qm_cfg(source).descriptors)



def n_descriptors(source: str) -> int:
    return qm_cfg(source).n_desc



def qm_table_label(source: str) -> str:
    return qm_cfg(source).label



def canonicalize_smiles(value, *, isomeric: bool = True) -> str | None:
    mol = Chem.MolFromSmiles(str(value).strip())
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    try:
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=isomeric)
    except Exception:
        return None



def clean_smiles(value) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    return text



def environment_info() -> dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "transformers": str(transformers.__version__),
        "pandas": str(pd.__version__),
        "numpy": str(np.__version__),
    }



def get_device() -> torch.device:
    # QM_DEVICE=mps (default; the paper runs) or cpu.
    requested = os.environ.get("QM_DEVICE", "mps").strip().lower()
    if requested == "cpu":
        return torch.device("cpu")
    if requested != "mps":
        raise RuntimeError(f"QM_DEVICE must be mps or cpu, got {requested!r}")
    if not torch.backends.mps.is_available():
        raise RuntimeError("This script requires Apple MPS")
    return torch.device("mps")



def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def regression_metrics(preds, labels) -> dict[str, float | int]:
    """R² = 1 - SSE/SST, RMSE and MAE on the supplied pairs.

    Residuals are cast to float64 before reduction. SST uses the mean of these
    labels, not a training-set mean. ``n`` is the number of pairs. A
    zero-variance label set keeps the historical value: R² is 1 when the
    residual is also 0, and NaN otherwise.
    """
    if torch.is_tensor(preds):
        preds = preds.detach().cpu()
    if torch.is_tensor(labels):
        labels = labels.detach().cpu()
    preds = torch.as_tensor(preds, dtype=torch.float64).reshape(-1)
    labels = torch.as_tensor(labels, dtype=torch.float64).reshape(-1)
    diff = preds - labels
    mae = torch.mean(torch.abs(diff)).item()
    rmse = torch.sqrt(torch.mean(diff * diff)).item()
    ss_res = torch.sum(diff * diff)
    ss_tot = torch.sum((labels - labels.mean()) ** 2)
    if ss_tot.item() == 0:
        r2 = 1.0 if ss_res.item() == 0 else float("nan")
    else:
        r2 = (1.0 - ss_res / ss_tot).item()
    return {"r2": r2, "rmse": rmse, "mae": mae, "n": int(labels.numel())}



def prepared_split_dir(split: str, seed: int) -> Path:
    return PREPARED_SPLIT_DIR / split_slug(split) / f"seed{seed}"



def read_prepared_role_csv(path: Path) -> pd.DataFrame:
    """Load one prepared yield split without dropping rows.

    Empty ligand or base cells are absent components. A missing yield or an
    empty file is an error. Reactant and solvent cells are kept as stripped
    text and canonicalized later.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"Prepared split CSV not found: {path}. Run codes/data/prepare_data.py first."
        )
    df = pd.read_csv(path)
    _require_columns(df, (*COMPONENT_COLS, "YIELD"), str(path))
    out = pd.DataFrame()
    for col in COMPONENT_COLS:
        out[col] = [
            "" if pd.isna(value) else str(value).strip() for value in df[col].tolist()
        ]
    out["YIELD"] = pd.to_numeric(df["YIELD"], errors="coerce")
    if out.empty or out["YIELD"].isna().any():
        raise ValueError(f"{path} has no rows or a missing yield")
    return out



def load_prepared_role_split(
    split: str, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    folder = prepared_split_dir(split, seed)
    return (
        read_prepared_role_csv(folder / "train.csv"),
        read_prepared_role_csv(folder / "validation.csv"),
        read_prepared_role_csv(folder / "test.csv"),
    )


def split_slug(name: str) -> str:
    return name.strip("/").split("/")[-1]



def resolve_splits(name: str | None) -> tuple[SplitFamily, list[str]]:
    """Map the split argument to the split family and the splits to run: one member split, or the alias SM_All for
    every member."""
    family = perera_family()
    expected = f"{family.all_name} or one of {', '.join(family.splits)}"
    if name is None:
        raise ValueError(f"split is required: {expected}")
    slug = split_slug(name)
    if slug in family.splits:
        return family, [slug]
    if slug.lower() == family.all_name.lower():
        return family, list(family.splits)
    raise ValueError(f"Unknown split {name}. Expected {expected}")



@lru_cache(maxsize=None)
def cached_canonical_smiles(smiles: str, isomeric: bool = True) -> str | None:
    if not smiles:
        return ""
    return canonicalize_smiles(smiles, isomeric=isomeric)



def to_canonical_smiles(
    value, *, allow_empty: bool = False, isomeric: bool = True
) -> str:
    text = clean_smiles(value) or ""
    if not text:
        if allow_empty:
            return ""
        raise ValueError("empty SMILES")
    canon = cached_canonical_smiles(text, isomeric)
    if not canon:
        raise ValueError(f"RDKit cannot canonicalize SMILES: {text!r}")
    return canon



@lru_cache(maxsize=1)
def canonical_perera_ligand_names() -> dict[str, str]:
    out: dict[str, str] = {}
    for smi, name in PERERA_LIGAND_SMILES_TO_NAME.items():
        out[smi] = name
        if smi:
            out[cached_canonical_smiles(smi) or smi] = name
    return out



def ligand_display_name(smiles: str) -> str:
    names = canonical_perera_ligand_names()
    if not smiles:
        return names.get("", "None")
    for key in (cached_canonical_smiles(smiles) or smiles, smiles):
        if key in names:
            return names[key]
    return smiles



def _ckpt_num(value: float | int) -> str:
    if isinstance(value, bool):
        raise TypeError("boolean is not a checkpoint numeric tag")
    if isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
        return str(int(value))
    return f"{value:g}".replace("+", "")


def _print_family_yield_summary(
    family: SplitFamily,
    lam_label: str,
    seeds: list[int],
    all_split_results: list[tuple[str, list[dict]]],
) -> None:
    """Print the test-yield mean ± std block used at the end of a multi-split run."""
    if len(all_split_results) <= 1:
        return
    print(
        f"===== {family.label} | lambda_qm {lam_label} "
        f"all splits yield summary ({len(seeds)} seeds, mean ± std) =====",
        flush=True,
    )
    for split, results in all_split_results:
        _print_split_performance(split, results)



def perera_smiles_set() -> set[str]:
    return {cached_canonical_smiles(smi) or smi for smi in PERERA_LIGAND_SMILES_TO_NAME if smi}



@lru_cache(maxsize=None)
def smiles_inchikey14(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        key = Chem.MolToInchiKey(mol)
    except Exception:
        return ""
    return key[:14] if key else ""



def perera_inchikey14_set() -> set[str]:
    return {key for smi in perera_smiles_set() if (key := smiles_inchikey14(smi))}



@lru_cache(maxsize=None)
def smiles_phosphorus_count(smiles: str) -> int:
    if not smiles:
        return 0
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0
    return sum(atom.GetAtomicNum() == 15 for atom in mol.GetAtoms())



def is_bidentate_ligand(smiles: str) -> bool:
    return smiles_phosphorus_count(smiles) == 2



def _smiles_col(table: pd.DataFrame) -> str:
    if "SMILES" in table.columns:
        return "SMILES"
    if "smiles" in table.columns:
        return "smiles"
    raise ValueError("Expected a SMILES column")



def _require_columns(table: pd.DataFrame, names: list[str] | tuple[str, ...], label: str) -> None:
    missing = [c for c in names if c not in table.columns]
    if missing:
        raise ValueError(f"{label} missing columns: {missing}")



def dft_descriptor_columns(table: pd.DataFrame) -> list[str]:
    id_cols = {"ID", "molecule_id", "smiles", "SMILES"}
    desc = [c for c in table.columns if c not in id_cols]
    if len(desc) != N_MONOPHOSPHINE_DFT:
        raise ValueError(
            f"Expected {N_MONOPHOSPHINE_DFT} DFT descriptor columns, got {len(desc)}"
        )
    return desc



def selected_descriptor_columns(table: pd.DataFrame, source: str) -> list[str]:
    names = selected_descriptor_names(source)
    _require_columns(table, names, qm_table_label(source))
    if source == MONO_QM_SOURCE:
        dft_descriptor_columns(table)
    return names



def _read_ligand_csv(path: Path, label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"{label} CSV not found: {path}. Run codes/data/prepare_data.py first."
        )
    table = pd.read_csv(path, encoding="utf-8-sig")
    if table.empty:
        raise ValueError(f"Empty {label} table: {path}")
    table = table.copy()
    table["smiles"] = table[_smiles_col(table)].fillna("").astype(str).str.strip()
    keep = table["smiles"].ne("")
    return table.loc[keep].reset_index(drop=True)



@lru_cache(maxsize=2)
def read_monophosphine_table(path: str) -> pd.DataFrame:
    table = _read_ligand_csv(Path(path), "monophosphine")
    selected_descriptor_columns(table, MONO_QM_SOURCE)
    return table



@lru_cache(maxsize=2)
def read_bisphosphine_table(path: str) -> pd.DataFrame:
    table = _read_ligand_csv(Path(path), "bisphosphine")
    _require_columns(table, ("quadrants_7.0_Ang_max", "quadrants_7.0_Ang_min"), str(path))
    table["quadrants_7.0_Ang_max - quadrants_7.0_Ang_min"] = pd.to_numeric(
        table["quadrants_7.0_Ang_max"], errors="coerce"
    ) - pd.to_numeric(table["quadrants_7.0_Ang_min"], errors="coerce")
    # conformer-range targets, <stem>_delta = <stem>_max - <stem>_min.
    for stem in bisphosphine_delta_stems():
        table[f"{stem}_delta"] = (pd.to_numeric(table[f"{stem}_max"], errors="coerce")
                                  - pd.to_numeric(table[f"{stem}_min"], errors="coerce"))
    selected_descriptor_columns(table, BIDENTATE_QM_SOURCE)
    return table


def bisphosphine_delta_stems() -> list[str]:
    """Descriptor stems of the bisphosphine table that carry _min and _max variants (53), in table order."""
    names = set(ALL_BISPHOSPHINE_DESCRIPTORS)
    return [n[:-4] for n in ALL_BISPHOSPHINE_DESCRIPTORS if n.endswith("_min") and n[:-4] + "_max" in names]



def read_qm_table(source: str) -> pd.DataFrame:
    cfg = qm_cfg(source)
    if source == MONO_QM_SOURCE:
        return read_monophosphine_table(str(cfg.csv))
    return read_bisphosphine_table(str(cfg.csv))



def _ordered_complete_descriptor_rows(
    table: pd.DataFrame, desc_cols: list[str]
) -> tuple[pd.DataFrame, int]:
    """Order valid labels independently of CSV order and training seed.

    Prefer the smallest original ID (numeric order, then text), using ID,
    ligand_id and molecule_id in that priority order when available. Missing
    IDs sort last. SMILES and a descriptor-content hash break remaining ties.
    This is a reproducibility rule, not a judgment of chemical label quality.
    """
    numeric = table.loc[:, desc_cols].apply(pd.to_numeric, errors="coerce")
    finite = np.isfinite(numeric.to_numpy(dtype=np.float64, copy=False)).all(axis=1)
    id_cols = [name for name in ("ID", "ligand_id", "molecule_id") if name in table]
    complete = table.loc[finite, [*id_cols, "smiles"]].copy()
    complete.loc[:, desc_cols] = numeric.loc[finite, desc_cols]
    order = pd.DataFrame(index=complete.index)
    for name in id_cols:
        order[f"{name}_numeric"] = pd.to_numeric(complete[name], errors="coerce")
        order[f"{name}_text"] = complete[name].astype("string")
    order["smiles"] = complete["smiles"]
    values = numeric.loc[finite, desc_cols].to_numpy(dtype="<f8", copy=True)
    # Normalize signed zero so numerically identical rows have identical keys.
    values[values == 0] = 0
    order["content_sha256"] = [hashlib.sha256(row.tobytes()).hexdigest() for row in values]
    positions = order.reset_index(drop=True).sort_values(
        list(order.columns), kind="stable", na_position="last"
    ).index
    return complete.iloc[positions].reset_index(drop=True), int((~finite).sum())


def complete_unique_descriptor_rows(
    table: pd.DataFrame, desc_cols: list[str]
) -> tuple[pd.DataFrame, int, int]:
    complete, n_dropped = _ordered_complete_descriptor_rows(table, desc_cols)
    n_duplicate = int(complete["smiles"].duplicated().sum())
    complete = complete.drop_duplicates("smiles", keep="first").loc[
        :, ["smiles", *desc_cols]
    ].reset_index(drop=True)
    return complete, n_dropped, n_duplicate



def perera_table_matches(table: pd.DataFrame, source: str) -> list[tuple[str, str, str]]:
    cfg = qm_cfg(source)
    perera_smiles = perera_smiles_set()
    perera_keys = perera_inchikey14_set() if cfg.match_inchikey else set()
    name_by_smi = dict(PERERA_LIGAND_SMILES_TO_NAME)
    name_by_key = {
        smiles_inchikey14(smi): name
        for smi, name in name_by_smi.items()
        if smi and smiles_inchikey14(smi)
    }
    seen: set[str] = set()
    matches: list[tuple[str, str, str]] = []
    for smi in table["smiles"].tolist():
        kind = name = ""
        if smi in perera_smiles:
            kind, name = "smiles", name_by_smi.get(smi, smi)
        elif cfg.match_inchikey:
            ik = smiles_inchikey14(smi)
            if ik and ik in perera_keys:
                kind, name = "inchikey14", name_by_key.get(ik, smi)
        if not kind or name in seen:
            continue
        seen.add(name)
        matches.append((name, smi, kind))
    matches.sort()
    return matches



def report_perera_qm_overlap(table: pd.DataFrame, source: str) -> None:
    matches = perera_table_matches(table, source)
    print(
        f"Perera overlap with {qm_table_label(source)} "
        f"(removed from the descriptor corpus): {len(matches)}",
        flush=True,
    )
    if not matches:
        print("  (none)", flush=True)
        return
    for name, smi, kind in matches:
        print(f"  {name:14s}  match={kind:11s}  {smi}", flush=True)



def external_qm_ligand_matrix(
    source: str = MONO_QM_SOURCE,
) -> tuple[list[str], np.ndarray]:
    cfg = qm_cfg(source)
    table = read_qm_table(source)
    desc_cols = selected_descriptor_columns(table, source)
    report_perera_qm_overlap(table, source)
    keep = ~table["smiles"].isin(perera_smiles_set()) & table["smiles"].ne("")
    if cfg.match_inchikey:
        keep &= ~table["smiles"].map(smiles_inchikey14).isin(perera_inchikey14_set())
    if cfg.require_p2:
        keep &= table["smiles"].map(is_bidentate_ligand)
    complete, n_dropped, n_duplicate = complete_unique_descriptor_rows(
        table.loc[keep], desc_cols
    )
    values = complete.loc[:, desc_cols].to_numpy(dtype=np.float64, copy=True)
    if values.shape[0] < 2:
        raise ValueError(
            f"Need at least two complete external DFT rows to fit scaler, got {values.shape[0]}"
        )
    print(
        f"external {source} auxiliary/scaler corpus: {values.shape[0]:,} complete "
        f"non-Perera ligands "
        f"from {qm_table_label(source)} ({n_dropped} incomplete rows and "
        f"{n_duplicate} duplicate SMILES dropped)",
        flush=True,
    )
    return complete["smiles"].tolist(), values



def external_descriptor_statistics(
    values: np.ndarray,
    source: str,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Population mean and standard deviation (ddof=0), then float32.

    A non-finite or near-zero standard deviation is replaced by 1 so a constant
    column remains defined and does not divide the z-score by zero. The fit
    uses only the auxiliary rows passed in, never yield-split labels.
    """
    n_desc = n_descriptors(source)
    if values.ndim != 2 or values.shape[1] != n_desc:
        raise ValueError(f"Expected {n_desc} selected descriptors, got {values.shape}")
    mean = values.mean(axis=0, dtype=np.float64)
    std = values.std(axis=0, dtype=np.float64)
    std = np.where(np.isfinite(std) & (std > 1e-12), std, 1.0)
    if not np.isfinite(mean).all():
        raise ValueError("External QM descriptor means contain non-finite values")
    return (
        torch.from_numpy(mean.astype(np.float32, copy=False)),
        torch.from_numpy(std.astype(np.float32, copy=False)),
        int(values.shape[0]),
    )


def yield_split_ligand_keys(
    frames: list[pd.DataFrame],
) -> tuple[set[str], set[str]]:
    """Canonical SMILES and InChIKey-14 of ligands in train, validation and test.

    Empty ligands are absent components, not structures. Ligands keep isomeric
    SMILES, matching the role dataset.
    """
    smiles: set[str] = set()
    for frame in frames:
        for raw in frame["ligand"].tolist():
            canonical = to_canonical_smiles(raw, allow_empty=True)
            if canonical:
                smiles.add(canonical)
    keys = {key for smi in smiles if (key := smiles_inchikey14(smi))}
    return smiles, keys


def assert_auxiliary_excludes_yield_ligands(
    qm_corpora: dict[str, dict],
    ligand_smiles: set[str],
    ligand_keys: set[str],
) -> None:
    """Refuse to train if an auxiliary row is a yield-split ligand.

    The fitted corpus is not edited. Current prepared splits already satisfy
    this check, so a passing call leaves every auxiliary matrix unchanged.
    """
    for source, bundle in qm_corpora.items():
        corpus = [str(smi) for smi in bundle["smiles"]]
        shared = sorted(set(corpus) & ligand_smiles)
        shared_keys = sorted(
            {
                smi
                for smi in corpus
                if smi not in ligand_smiles
                and (key := smiles_inchikey14(smi))
                and key in ligand_keys
            }
        )
        if shared or shared_keys:
            raise RuntimeError(
                f"{source} auxiliary corpus contains yield-split ligands "
                f"by SMILES {shared[:8]} or InChIKey-14 {shared_keys[:8]}"
            )



def has_boron(smiles: str) -> bool:
    return bool(_BORON_ATOM_RE.search(smiles or ""))



def assign_suzuki_roles(reactant_1: str, reactant_2: str) -> tuple[str, str]:
    b1 = has_boron(reactant_1)
    b2 = has_boron(reactant_2)
    if b1 == b2:
        raise ValueError(
            "Expected exactly one organoboron among reactant_1/reactant_2, "
            f"got {reactant_1!r} and {reactant_2!r}"
        )
    if b2:
        return reactant_1, reactant_2
    return reactant_2, reactant_1



class MLP(nn.Module):
    """Linear stack with GELU+Dropout after every hidden layer. No activation on the last Linear unless activate_last."""

    def __init__(self, sizes: list[int], dropout: float = 0.1, activate_last: bool = False):
        super().__init__()
        if len(sizes) < 2:
            raise ValueError("MLP needs at least input and output sizes")
        layers: list[nn.Module] = []
        n_linears = len(sizes) - 1
        for i in range(n_linears):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            is_output = i == n_linears - 1
            if not is_output or activate_last:
                layers.append(nn.GELU())
                layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)



class PereraRoleDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.yields = df["YIELD"].astype(float).tolist()
        r1 = [to_canonical_smiles(x) for x in df["reactant_1"]]
        r2 = [to_canonical_smiles(x) for x in df["reactant_2"]]
        ligands = [to_canonical_smiles(x, allow_empty=True) for x in df["ligand"]]
        bases = [to_canonical_smiles(x, allow_empty=True) for x in df["base"]]
        solvents = [to_canonical_smiles(x) for x in df["solvent"]]
        self.electrophiles, self.organoborons, self.ligands = [], [], []
        self.bases, self.solvents = [], []
        self.m_l, self.m_b, self.m_bi = [], [], []
        for a, b, ligand, base, solvent in zip(r1, r2, ligands, bases, solvents):
            electrophile, organoboron = assign_suzuki_roles(a, b)
            self.electrophiles.append(electrophile)
            self.organoborons.append(organoboron)
            self.ligands.append(ligand)
            self.bases.append(base)
            self.solvents.append(solvent)
            self.m_l.append(1.0 if ligand else 0.0)
            self.m_b.append(1.0 if base else 0.0)
            self.m_bi.append(1.0 if is_bidentate_ligand(ligand) else 0.0)

    def __len__(self) -> int:
        return len(self.yields)

    def __getitem__(self, idx: int):
        return (
            self.electrophiles[idx],
            self.organoborons[idx],
            self.ligands[idx],
            self.bases[idx],
            self.solvents[idx],
            self.m_l[idx],
            self.m_b[idx],
            self.m_bi[idx],
            self.yields[idx] / YIELD_SCALE,
        )



class QmLigandDataset(Dataset):
    """Unique external ligand SMILES paired with selected raw QM descriptors."""

    def __init__(self, smiles: list[str], descriptors: np.ndarray, n_desc: int | None = None):
        if descriptors.ndim != 2:
            raise ValueError(f"Expected QM descriptor matrix (*, n_desc), got {descriptors.shape}")
        if n_desc is None:
            n_desc = int(descriptors.shape[1])
        if len(smiles) != len(descriptors) or descriptors.shape[1] != n_desc:
            raise ValueError(
                f"Expected ({len(smiles)}, {n_desc}) descriptors, got {descriptors.shape}"
            )
        if len(set(smiles)) != len(smiles):
            raise ValueError("QM auxiliary dataset must contain unique SMILES")
        if not np.isfinite(descriptors).all():
            raise ValueError("QM auxiliary descriptors contain non-finite values")
        self.smiles = list(smiles)
        self.descriptors = torch.from_numpy(descriptors.astype(np.float32, copy=False)).contiguous()

    def __len__(self) -> int:
        return len(self.smiles)

    def __getitem__(self, idx: int):
        return self.smiles[idx], self.descriptors[idx]



def cache_key(smiles: str) -> str:
    return smiles if smiles else EMPTY_SMILES



def unique_smiles_from_datasets(*datasets: PereraRoleDataset) -> list[str]:
    seen: set[str] = set()
    for dataset in datasets:
        for values in (
            dataset.electrophiles,
            dataset.organoborons,
            dataset.ligands,
            dataset.bases,
            dataset.solvents,
        ):
            seen.update(cache_key(s) for s in values)
    return sorted(seen)



def _mean_std_text(values: list[float], digits: int = 4) -> str:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return "nan ± nan"
    mean = float(finite.mean())
    if finite.size == 1:
        return f"{mean:.{digits}f} ± nan"
    std = float(finite.std(ddof=1))
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _format_mean_std(values: list[float]) -> str:
    return _mean_std_text(values, 4)



@torch.inference_mode()
def build_encoder_cache(
    encoder: nn.Module,
    tokenizer,
    smiles: list[str],
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, torch.Tensor]:
    """Encode each unique SMILES once. Values are CPU masked-mean 768-d vectors."""
    encoder.eval()
    unique = list(dict.fromkeys(smiles))
    cache: dict[str, torch.Tensor] = {}
    n_tokens = 0
    for start in range(0, len(unique), batch_size):
        chunk = unique[start : start + batch_size]
        tokenized = tokenizer(
            chunk, padding=True, truncation=False, return_tensors="pt"
        )
        tokenized = {k: v.to(device) for k, v in tokenized.items()}
        hidden = encoder(**tokenized).last_hidden_state
        mask = tokenized["attention_mask"]
        for i, smi in enumerate(chunk):
            length = max(int(mask[i].sum().item()), 1)
            weights = mask[i : i + 1, :length].unsqueeze(-1).to(dtype=hidden.dtype)
            pooled = (hidden[i : i + 1, :length] * weights).sum(dim=1)
            pooled = pooled / weights.sum(dim=1).clamp(min=1.0)
            cache[smi] = pooled.squeeze(0).detach().cpu().contiguous()
            n_tokens += length
    nbytes = sum(vec.nbytes for vec in cache.values())
    print(
        f"encoder cache: {len(cache):,} unique SMILES | {n_tokens:,} tokens | "
        f"{nbytes / 1024**2:.1f} MB (CPU pooled {D_MODEL}-d)",
        flush=True,
    )
    return cache



class ReactionConditionModel(nn.Module):
    """Frozen encoder + role MLPs + yield head + per-source descriptor heads."""

    def __init__(
        self,
        dropout: float = 0.1,
        descriptor_stats: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        qm_sources: tuple[str, ...] = TABLE_QM_SOURCES,
        load_encoder: bool = True,
    ):
        super().__init__()
        sources = tuple(qm_sources)
        if not sources:
            raise ValueError("qm_sources must be non-empty")
        unknown = [src for src in sources if src not in TABLE_QM_SOURCES]
        if unknown:
            raise ValueError(
                f"Unknown QM table source {unknown!r}; expected one of {TABLE_QM_SOURCES}"
            )
        self.qm_sources = sources
        if load_encoder:
            self.encoder = AutoModel.from_pretrained(
                ENCODER_NAME,
                revision=ENCODER_REVISION,
                deterministic_eval=True,
                trust_remote_code=True,
            )
            for param in self.encoder.parameters():
                param.requires_grad = False
        else:
            self.encoder = None

        role_sizes = [D_MODEL, 128, D_COND]
        self.electrophile_mlp = MLP(role_sizes, dropout=dropout, activate_last=True)
        self.organoboron_mlp = MLP(role_sizes, dropout=dropout, activate_last=True)
        self.mono_ligand_mlp = MLP(role_sizes, dropout=dropout, activate_last=True)
        self.bidentate_ligand_mlp = MLP(role_sizes, dropout=dropout, activate_last=True)
        self.base_mlp = MLP(role_sizes, dropout=dropout, activate_last=True)
        self.solvent_mlp = MLP(role_sizes, dropout=dropout, activate_last=True)
        self.reactant_mlp = MLP(
            [D_COND * 4, 128, D_RXN], dropout=dropout, activate_last=True
        )
        self.yield_regressor = MLP(
            [D_YIELD_IN, 128, 1], dropout=dropout, activate_last=False
        )
        stats = dict(descriptor_stats or {})
        self.descriptor_heads = nn.ModuleDict()
        for src in sources:
            n_desc = n_descriptors(src)
            self.descriptor_heads[src] = nn.Linear(D_COND, n_desc)
            mean, std = stats.get(src, (torch.zeros(n_desc), torch.ones(n_desc)))
            mean = mean.float().reshape(-1)
            std = std.float().reshape(-1)
            if mean.numel() != n_desc or std.numel() != n_desc:
                raise ValueError(
                    f"{src} descriptor scaler dim {int(mean.numel())}/{int(std.numel())} "
                    f"does not match selected descriptor count ({n_desc})"
                )
            self.register_buffer(f"descriptor_mean_{src}", mean)
            self.register_buffer(f"descriptor_std_{src}", std)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.encoder is not None:
            self.encoder.eval()
        return self

    def release_encoder(self) -> None:
        self.encoder = None
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    def _resolve_qm_source(self, source: str | None) -> str:
        if source is None:
            return self.qm_sources[0]
        if source not in self.qm_sources:
            raise ValueError(
                f"QM source {source!r} is not configured; have {self.qm_sources}"
            )
        return source

    def descriptor_head_for(self, source: str | None = None) -> nn.Linear:
        return self.descriptor_heads[self._resolve_qm_source(source)]

    def descriptor_mean_for(self, source: str | None = None) -> torch.Tensor:
        key = self._resolve_qm_source(source)
        return getattr(self, f"descriptor_mean_{key}")

    def descriptor_std_for(self, source: str | None = None) -> torch.Tensor:
        key = self._resolve_qm_source(source)
        return getattr(self, f"descriptor_std_{key}")

    def ligand_mlp_for(self, source: str | None = None) -> MLP:
        src = self._resolve_qm_source(source)
        if src == BIDENTATE_QM_SOURCE:
            return self.bidentate_ligand_mlp
        return self.mono_ligand_mlp

    def encode_ligand(self, ligand_pooled: torch.Tensor, m_bi: torch.Tensor) -> torch.Tensor:
        z_mono = self.mono_ligand_mlp(ligand_pooled)
        z_bi = self.bidentate_ligand_mlp(ligand_pooled)
        gate = m_bi.reshape(-1, 1)
        return torch.where(gate > 0.5, z_bi, z_mono)

    def scale_descriptors(
        self, ligand_desc: torch.Tensor, source: str | None = None
    ) -> torch.Tensor:
        return (ligand_desc - self.descriptor_mean_for(source)) / self.descriptor_std_for(
            source
        )

    def fuse_cdt(
        self,
        z_l: torch.Tensor,
        z_b: torch.Tensor,
        z_s: torch.Tensor,
        m_l: torch.Tensor,
        m_b: torch.Tensor,
    ) -> torch.Tensor:
        return z_s + m_l * z_l + m_b * z_b

    def forward(
        self,
        electrophile_pooled: torch.Tensor,
        organoboron_pooled: torch.Tensor,
        ligand_pooled: torch.Tensor,
        base_pooled: torch.Tensor,
        solvent_pooled: torch.Tensor,
        m_l: torch.Tensor,
        m_b: torch.Tensor,
        m_bi: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_e = self.electrophile_mlp(electrophile_pooled)
        z_o = self.organoboron_mlp(organoboron_pooled)
        z_l = self.encode_ligand(ligand_pooled, m_bi)
        z_b = self.base_mlp(base_pooled)
        z_s = self.solvent_mlp(solvent_pooled)

        z_rxn = torch.cat([z_e, z_o, (z_e - z_o).abs(), z_e * z_o], dim=-1)
        rxn = self.reactant_mlp(z_rxn)
        m_l = m_l.reshape(-1, 1)
        m_b = m_b.reshape(-1, 1)
        cdt = self.fuse_cdt(z_l, z_b, z_s, m_l, m_b)

        head_in = torch.cat(
            [rxn, cdt, (rxn - cdt).abs(), rxn * cdt],
            dim=-1,
        )
        yield_pred = self.yield_regressor(head_in).squeeze(-1)
        return yield_pred, z_l

    def forward_ligand_descriptors(
        self,
        ligand_pooled: torch.Tensor,
        source: str | None = None,
    ) -> torch.Tensor:
        """Predict selected QM descriptors from an external ligand-only batch."""
        z_l = self.ligand_mlp_for(source)(ligand_pooled)
        return self.descriptor_head_for(source)(z_l)

    def trainable_checkpoint(self) -> dict:
        ckpt = {
            "qm_sources": list(self.qm_sources),
            "electrophile_mlp": self.electrophile_mlp.state_dict(),
            "organoboron_mlp": self.organoboron_mlp.state_dict(),
            "mono_ligand_mlp": self.mono_ligand_mlp.state_dict(),
            "bidentate_ligand_mlp": self.bidentate_ligand_mlp.state_dict(),
            "base_mlp": self.base_mlp.state_dict(),
            "solvent_mlp": self.solvent_mlp.state_dict(),
            "reactant_mlp": self.reactant_mlp.state_dict(),
            "yield_regressor": self.yield_regressor.state_dict(),
            "descriptor_heads": self.descriptor_heads.state_dict(),
        }
        for src in self.qm_sources:
            ckpt[f"descriptor_mean_{src}"] = self.descriptor_mean_for(src).detach().cpu()
            ckpt[f"descriptor_std_{src}"] = self.descriptor_std_for(src).detach().cpu()
        return ckpt

    def load_trainable_checkpoint(self, ckpt: dict) -> None:
        ckpt_sources = tuple(ckpt["qm_sources"])
        if ckpt_sources != self.qm_sources:
            raise ValueError(
                f"Checkpoint qm_sources={ckpt_sources!r} do not match model "
                f"{self.qm_sources!r}"
            )
        self.electrophile_mlp.load_state_dict(ckpt["electrophile_mlp"])
        self.organoboron_mlp.load_state_dict(ckpt["organoboron_mlp"])
        self.mono_ligand_mlp.load_state_dict(ckpt["mono_ligand_mlp"])
        self.bidentate_ligand_mlp.load_state_dict(ckpt["bidentate_ligand_mlp"])
        self.base_mlp.load_state_dict(ckpt["base_mlp"])
        self.solvent_mlp.load_state_dict(ckpt["solvent_mlp"])
        self.reactant_mlp.load_state_dict(ckpt["reactant_mlp"])
        self.yield_regressor.load_state_dict(ckpt["yield_regressor"])
        self.descriptor_heads.load_state_dict(ckpt["descriptor_heads"])
        for src in self.qm_sources:
            mean_buf = self.descriptor_mean_for(src)
            std_buf = self.descriptor_std_for(src)
            mean_buf.copy_(ckpt[f"descriptor_mean_{src}"].to(mean_buf.device))
            std_buf.copy_(ckpt[f"descriptor_std_{src}"].to(std_buf.device))



def _shared_embedding_table(
    cache: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, int]]:
    """One device-resident copy of the encoder cache, shared by every loader."""
    store: dict[tuple[int, str], tuple[torch.Tensor, dict[str, int]]] = (
        _shared_embedding_table.store
    )
    key = (id(cache), str(device))
    found = store.get(key)
    if found is not None:
        return found
    smiles = list(cache)
    index = {smi: i for i, smi in enumerate(smiles)}
    table = torch.stack([cache[smi] for smi in smiles], dim=0).to(device)
    store[key] = (table, index)
    return table, index



_shared_embedding_table.store = {}



def _smiles_rows(smiles: list[str], index: dict[str, int], device: torch.device) -> torch.Tensor:
    return torch.tensor(
        [index[cache_key(smi)] for smi in smiles],
        dtype=torch.long,
        device=device,
    )



class _ShuffleLoader:
    """Yield batches in DataLoader shuffle order without per-sample collation.

    ``shuffle=True`` follows ``DataLoader(..., shuffle=True)``. Each epoch draws
    one unused ``int64`` from the seeded generator, then uses one ``randperm``.
    PyTorch also draws and discards a second ``randperm`` when an iterator is fully
    exhausted. Keep that draw lazy so partially consumed QM iterators leave the
    generator in the same state as ``DataLoader``.
    """

    def __init__(
        self,
        n: int,
        batch_size: int,
        shuffle: bool,
        seed: int,
        fetch,
        device: torch.device,
    ):
        if n < 0:
            raise ValueError("n must be non-negative")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.n = n
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.fetch = fetch
        self.device = device
        self.generator = torch.Generator()
        self.generator.manual_seed(seed)

    def __len__(self) -> int:
        return (self.n + self.batch_size - 1) // self.batch_size

    def _order(self) -> torch.Tensor:
        if not self.shuffle:
            return torch.arange(self.n)
        torch.empty((), dtype=torch.int64).random_(generator=self.generator)
        return torch.randperm(self.n, generator=self.generator)

    def __iter__(self):
        order = self._order().to(self.device)
        for start in range(0, self.n, self.batch_size):
            yield self.fetch(order[start : start + self.batch_size])
        if self.shuffle and self.n > 0:
            torch.randperm(self.n, generator=self.generator)



def make_loader(
    dataset,
    cache,
    batch_size: int,
    shuffle: bool,
    seed: int,
    *,
    qm: bool = False,
    device: torch.device,
):
    table, index = _shared_embedding_table(cache, device)

    if qm:
        ligand_ids = _smiles_rows(dataset.smiles, index, table.device)
        descriptors = dataset.descriptors.to(device=device, dtype=torch.float32)

        def fetch(rows: torch.Tensor):
            return table[ligand_ids[rows]], descriptors[rows]

        return _ShuffleLoader(len(dataset), batch_size, shuffle, seed, fetch, table.device)

    role_ids = torch.stack(tuple(
        _smiles_rows(getattr(dataset, name), index, table.device)
        for name in ("electrophiles", "organoborons", "ligands", "bases", "solvents")
    ), dim=0)
    masks = torch.stack(tuple(
        torch.tensor(getattr(dataset, name), dtype=torch.float32, device=device)
        for name in ("m_l", "m_b", "m_bi")
    ), dim=0)
    labels = torch.tensor(
        [value / YIELD_SCALE for value in dataset.yields],
        dtype=torch.float32,
        device=device,
    )

    def fetch(rows: torch.Tensor):
        # Gather all five roles together instead of launching ten small gathers.
        # Role-first layout keeps each MLP's [batch, embedding] input contiguous.
        embeddings = table[role_ids[:, rows]]
        return embeddings.unbind(dim=0) + masks[:, rows].unbind(dim=0) + (labels[rows],)

    return _ShuffleLoader(len(dataset), batch_size, shuffle, seed, fetch, table.device)



def qm_batch_size_for_yield_epoch(n_qm: int, n_yield_steps: int) -> int:
    """Smallest QM batch size that covers all auxiliary ligands in one yield epoch."""
    if n_qm <= 0:
        raise ValueError("n_qm must be positive")
    if n_yield_steps <= 0:
        raise ValueError("n_yield_steps must be positive")
    return max(1, (n_qm + n_yield_steps - 1) // n_yield_steps)



def run_epoch(
    model,
    loader,
    device,
    optimizer=None,
    *,
    lambda_qm: dict[str, float] | None = None,
    qm_loaders: dict[str, _ShuffleLoader] | None = None,
):
    train_mode = optimizer is not None
    model.train(train_mode)
    sae_01 = torch.zeros((), device=device)
    sse_01 = torch.zeros((), device=device)
    qm_sum = torch.zeros((), device=device)
    n_samples = 0
    n_qm_samples = 0
    weights = {src: w for src, w in (lambda_qm or {}).items() if w > 0}
    loaders = dict(qm_loaders) if train_mode and qm_loaders else {}
    qm_iterators = {src: iter(src_loader) for src, src_loader in loaders.items()}

    for batch in loader:
        (
            electrophile,
            organoboron,
            ligand,
            base,
            solvent,
            m_l,
            m_b,
            m_bi,
            labels,
        ) = batch
        if train_mode:
            preds, _ = model(
                electrophile, organoboron, ligand, base, solvent, m_l, m_b, m_bi
            )
            yield_loss = nn.functional.mse_loss(preds, labels)
            qm_loss = None
            qm_batch_size = 0
            if weights:
                missing = [src for src in weights if src not in qm_iterators]
                if missing:
                    raise ValueError(
                        f"lambda_qm > 0 requires a QM loader for {missing}"
                    )
                unweighted = None
                weighted = None
                for src, w in weights.items():
                    try:
                        qm_batch = next(qm_iterators[src])
                    except StopIteration:
                        qm_iterators[src] = iter(loaders[src])
                        qm_batch = next(qm_iterators[src])
                    qm_ligand, qm_desc = qm_batch
                    desc_pred = model.forward_ligand_descriptors(qm_ligand, source=src)
                    desc_target = model.scale_descriptors(qm_desc, source=src)
                    src_loss = nn.functional.mse_loss(desc_pred, desc_target)
                    unweighted = src_loss if unweighted is None else unweighted + src_loss
                    term = w * src_loss
                    weighted = term if weighted is None else weighted + term
                    qm_batch_size += qm_desc.size(0)
                qm_loss = unweighted
                loss = yield_loss + weighted
            else:
                loss = yield_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            preds = preds.detach()
            qm_loss_val = qm_loss.detach() if qm_loss is not None else None
        else:
            with torch.no_grad():
                preds, _ = model(
                    electrophile, organoboron, ligand, base, solvent, m_l, m_b, m_bi
                )
            qm_loss_val = None
            qm_batch_size = 0

        diff = preds - labels
        sse_01 = sse_01 + diff.square().sum()
        sae_01 = sae_01 + diff.abs().sum()
        batch_size = labels.size(0)
        if qm_loss_val is not None:
            if len(loaders) > 1:
                qm_sum = qm_sum + qm_loss_val
                n_qm_samples += 1
            else:
                qm_sum = qm_sum + qm_loss_val * qm_batch_size
                n_qm_samples += qm_batch_size
        n_samples += batch_size
    sse, sae, qm_total = torch.stack([sse_01, sae_01, qm_sum]).tolist()
    qm_mse = qm_total / n_qm_samples if n_qm_samples else float("nan")
    return (
        sse * (YIELD_SCALE * YIELD_SCALE) / n_samples,
        sae * YIELD_SCALE / n_samples,
        sse / n_samples,
        qm_mse,
    )



def save_checkpoint(path: Path, model: ReactionConditionModel, epoch: int, val_mse: float, run_meta: dict | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch, "val_mse": val_mse, "run_meta": run_meta or {},
        **model.trainable_checkpoint(),
    }
    # Exclusive creation protects existing checkpoints, including concurrent writers.
    with path.open("xb") as handle:
        torch.save(payload, handle)




def load_checkpoint(path: Path, model: ReactionConditionModel, device: torch.device) -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_trainable_checkpoint(ckpt)
    return ckpt



def train_with_best_checkpoint(
    model,
    train_loader,
    val_loader,
    device,
    optimizer,
    epochs,
    ckpt_path,
    run_meta=None,
    lambda_qm: dict[str, float] | None = None,
    qm_loaders: dict[str, _ShuffleLoader] | None = None,
    save: bool = True,
) -> float:
    best_val_mse = float("inf")
    best_epoch = 0
    best_state = None
    for epoch in range(1, epochs + 1):
        train_mse, train_mae, train_y, train_qm = run_epoch(
            model,
            train_loader,
            device,
            optimizer,
            lambda_qm=lambda_qm,
            qm_loaders=qm_loaders,
        )
        val_mse, val_mae, val_y, _val_qm = run_epoch(
            model,
            val_loader,
            device,
            optimizer=None,
        )
        improved = val_mse < best_val_mse
        if improved:
            best_val_mse = val_mse
            best_epoch = epoch
            if best_state is None:
                best_state = {
                    k: v.detach().clone() for k, v in model.state_dict().items()
                }
            else:
                for key, value in model.state_dict().items():
                    best_state[key].copy_(value)
        marker = "  <- best" if improved else ""
        print(
            f"epoch [{epoch}] done | "
            f"train MSE {train_mse:.4f} MAE {train_mae:.4f} "
            f"yield {train_y:.4f} qm {train_qm:.4f} | "
            f"val MSE {val_mse:.4f} MAE {val_mae:.4f} "
            f"yield {val_y:.4f} qm n/a{marker}",
            flush=True,
        )
    if best_state is None:
        raise RuntimeError("Training produced no selected checkpoint")
    model.load_state_dict(best_state)
    if save:
        save_checkpoint(ckpt_path, model, best_epoch, best_val_mse, run_meta=run_meta)
    return best_val_mse



@torch.inference_mode()
def collect_predictions(model, loader):
    model.train(False)
    preds_all = []
    labels_all = []
    for batch in loader:
        electrophile, organoboron, ligand, base, solvent, m_l, m_b, m_bi, labels = batch
        preds, _desc_pred = model(
            electrophile, organoboron, ligand, base, solvent, m_l, m_b, m_bi
        )
        preds_all.append(preds)
        labels_all.append(labels)
    return torch.cat(preds_all), torch.cat(labels_all)


def _print_subset_metrics(
    label: str,
    preds_100: torch.Tensor,
    labels_100: torch.Tensor,
    idx: torch.Tensor,
    *,
    indent: str = "",
) -> dict[str, float] | None:
    n = int(idx.numel())
    if n == 0:
        print(f"{indent}{label} n={n:4d}")
        return None
    m = regression_metrics(preds_100[idx], labels_100[idx])
    print(
        f"{indent}{label} n={n:4d}  "
        f"R2 {m['r2']:.4f} | RMSE {m['rmse']:.4f} | MAE {m['mae']:.4f}"
    )
    return m



def evaluate_test(
    model,
    test_loader,
    test_set,
    device,
    ckpt_path: Path,
    load_ckpt: bool = True,
) -> tuple[dict, torch.Tensor, torch.Tensor]:
    if load_ckpt:
        load_checkpoint(ckpt_path, model, device)
        print(f"loaded best checkpoint: {ckpt_path}")
    else:
        print("using in-memory best weights")
    preds, labels = collect_predictions(model, test_loader)
    preds_100 = preds * YIELD_SCALE
    labels_100 = labels * YIELD_SCALE
    metrics = regression_metrics(preds_100, labels_100)
    print(f"test  R2 {metrics['r2']:.4f} | RMSE {metrics['rmse']:.4f} | MAE {metrics['mae']:.4f}")

    ligand_names = [ligand_display_name(smi) for smi in test_set.ligands]
    print("test by ligand:")
    by_ligand: dict[str, dict[str, float]] = {}
    for name in sorted(set(ligand_names)):
        ligand_mask = torch.tensor(
            [n == name for n in ligand_names],
            device=preds_100.device,
        )
        idx = ligand_mask.nonzero(as_tuple=False).squeeze(-1)
        ligand_metrics = _print_subset_metrics(
            f"{name:14s}", preds_100, labels_100, idx, indent="  "
        )
        if ligand_metrics is not None:
            by_ligand[name] = ligand_metrics

    metrics["by_ligand"] = by_ligand
    return metrics, labels_100, preds_100


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Perera Suzuki-Miyaura yield model: separate MoLFormer encodings of the reaction components; "
            "loss = yield MSE + lambda_qm * (monophosphine + bisphosphine descriptor MSE)."
        )
    )
    parser.add_argument(
        "split",
        nargs="?",
        default=None,
        help=(
            f"One split ({', '.join(PERERA_SPLITS)}) or {PERERA_ALL} for all of them. "
            "Reads data/splits/<split>/seed<seed>/{train,validation,test}.csv."
        ),
    )
    parser.add_argument(
        "--lambda-qm",
        type=float,
        required=True,
        help=(
            "Weight lambda_qm of the descriptor loss (sum over the monophosphine and bisphosphine corpora of the "
            "mean z-scored descriptor MSE). Required, no default; 0 trains on the yield loss only."
        ),
    )
    parser.add_argument(
        "--shuffle-qm-targets",
        action="store_true",
        help=(
            "Shuffled-target control: permute the ligand -> descriptor rows within each descriptor corpus, "
            "keeping the descriptor matrix itself (column distributions, correlations, z-score statistics, "
            "head architecture). The permutation is drawn once per run seed and fixed for the whole run."
        ),
    )
    parser.add_argument(
        "--no-mono-qm",
        action="store_true",
        help="Drop the monophosphine descriptor loss (the monophosphine ligand MLP stays).",
    )
    parser.add_argument(
        "--no-bis-qm",
        action="store_true",
        help="Drop the bisphosphine descriptor loss (the bisphosphine ligand MLP stays).",
    )
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument(
        "--save",
        type=int,
        choices=(0, 1, 2),
        default=2,
        help=(
            "What to write. "
            "0: nothing. "
            "1: log only. "
            "2: log, summary CSV, and the best checkpoint (default)."
        ),
    )
    args = parser.parse_args()
    return args



SHUFFLE_QM_SEED_BASE = 90_000


def _shuffled_descriptor_values(
    values: np.ndarray,
    *,
    source: str,
    seed: int,
    index: int,
) -> np.ndarray:
    """Shuffled-target control: permute the ligand -> descriptor rows of one corpus.

    The descriptor matrix is reused unchanged, so every column keeps its
    distribution and the columns keep their mutual correlations; the z-score
    statistics live in ``qm_corpora[source]["mean"/"std"]`` and are not
    touched here, so the descriptor loss starts at the same scale as with the
    matched targets. Only the correspondence between each ligand and its own
    descriptor values is removed.

    The permutation is drawn once per (run seed, source) from a dedicated
    generator, so it is fixed for the whole run, and it never consumes the
    global torch/numpy streams used for initialisation and shuffling.
    """
    rng = np.random.default_rng(SHUFFLE_QM_SEED_BASE + seed * 97 + index)
    perm = rng.permutation(len(values))
    moved = int((perm != np.arange(len(values))).sum())
    print(
        f"CONTROL shuffled QM targets | {source}: {len(values):,} rows permuted "
        f"({moved:,} moved) | descriptor columns, z-score statistics and initial "
        f"loss scale unchanged",
        flush=True,
    )
    return values[perm]


def lambda_qm_weights(args) -> dict[str, float]:
    weights: dict[str, float] = {}
    if not args.no_mono_qm:
        weights[MONO_QM_SOURCE] = args.lambda_qm
    if not args.no_bis_qm:
        weights[BIDENTATE_QM_SOURCE] = args.lambda_qm
    return weights



def _print_seed_metric_line(label: str, metrics: dict[str, float] | None) -> None:
    if metrics is None:
        print(f"  {label}: n/a")
        return
    print(
        f"  {label}  R2 {metrics['r2']:.4f} | RMSE {metrics['rmse']:.4f} | "
        f"MAE {metrics['mae']:.4f}",
        flush=True,
    )



def _print_mean_std_line(label: str, rows: list[dict[str, float] | None]) -> None:
    if any(row is None for row in rows):
        print(f"{label}  n/a", flush=True)
        return
    print(
        f"{label}  R2 {_format_mean_std([row['r2'] for row in rows])} | "
        f"RMSE {_format_mean_std([row['rmse'] for row in rows])} | "
        f"MAE {_format_mean_std([row['mae'] for row in rows])}",
        flush=True,
    )



def _ligand_metric_rows(
    results: list[dict],
) -> dict[str, list[dict[str, float]]]:
    by_name: dict[str, list[dict[str, float]]] = {}
    for row in results:
        yield_metrics = row.get("yield") or {}
        by_ligand = yield_metrics.get("by_ligand") or {}
        for name, metrics in by_ligand.items():
            by_name.setdefault(name, []).append(metrics)
    return by_name



def _print_split_performance(
    split: str,
    results: list[dict],
) -> None:
    print(f"{split}", flush=True)
    yield_rows = [row["yield"] for row in results]
    _print_mean_std_line("  test yield", yield_rows)
    for name, rows in _ligand_metric_rows(results).items():
        _print_mean_std_line(f"    {name:14s}", rows)



class _Tee:
    def __init__(self, stream, log_file):
        self.stream = stream
        self.log_file = log_file

    def write(self, data):
        self.stream.write(data)
        self.log_file.write(data)
        self.log_file.flush()
        return len(data)

    def flush(self):
        self.stream.flush()
        self.log_file.flush()

    def isatty(self):
        return self.stream.isatty()

    def fileno(self):
        return self.stream.fileno()



_LOG_STATE: dict = {"file": None, "path": None, "stdout": None, "stderr": None}



def _detach_run_log() -> None:
    log_file = _LOG_STATE["file"]
    if log_file is None:
        return
    sys.stdout = _LOG_STATE["stdout"]
    sys.stderr = _LOG_STATE["stderr"]
    log_file.close()
    _LOG_STATE["file"] = None



def _saves_log(save: int) -> bool:
    return save >= 1


def _saves_summary(save: int) -> bool:
    return save >= 2


def _saves_checkpoint(save: int) -> bool:
    return save >= 2


def _write_yield_summary_csv(
    summaries: list[tuple[float, list[tuple[str, list[dict]]]]],
    *,
    save: int,
) -> None:
    log_path = _LOG_STATE.get("path")
    if not _saves_summary(save) or log_path is None or not summaries:
        return
    csv_path = Path(log_path).with_suffix(".csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["lambda_qm", "test", "R2", "RMSE", "MAE"])
        for lam, all_split_results in summaries:
            for split, results in all_split_results:
                rows = [row["yield"] for row in results]
                if any(row is None for row in rows):
                    r2, rmse, mae = "n/a", "n/a", "n/a"
                else:
                    r2 = _format_mean_std([row["r2"] for row in rows])
                    rmse = _format_mean_std([row["rmse"] for row in rows])
                    mae = _format_mean_std([row["mae"] for row in rows])
                writer.writerow([f"{lam:g}", split, r2, rmse, mae])
    print(f"summary csv: {csv_path}", flush=True)


def _run_experiments() -> None:
    args = parse_args()
    log_path = _attach_run_log(args)
    try:
        _main(args)
    finally:
        if _LOG_STATE["file"] is not None:
            print(f"log written: {log_path}", flush=True)
        _detach_run_log()



def _release_embedding_cache(cache: dict[str, torch.Tensor]) -> None:
    cache_id = id(cache)
    _shared_embedding_table.store = {
        key: value
        for key, value in _shared_embedding_table.store.items()
        if key[0] != cache_id
    }
    gc.collect()
    torch.mps.empty_cache()



def _main(args) -> None:
    if args.lambda_qm < 0:
        raise ValueError("--lambda-qm must be non-negative")
    family, splits = resolve_splits(args.split)
    seeds = list(REPEAT_SEEDS)
    device = get_device()
    env = environment_info()
    tokenizer = AutoTokenizer.from_pretrained(
        ENCODER_NAME,
        revision=ENCODER_REVISION,
        trust_remote_code=True,
    )
    _write_yield_summary_csv(
        _run_family(args, family, splits, seeds, device, env, tokenizer),
        save=args.save,
    )



def _run_family(args, family: SplitFamily, splits, seeds, device, env, tokenizer):
    lam = args.lambda_qm
    lam_label = f"{lam:g}"
    seed_text = f"seeds: {', '.join(str(s) for s in seeds)}"
    split_text = ", ".join(splits) if len(splits) > 1 else splits[0]
    print(
        f"mode: basemodel | split: {split_text} | test: {family.label} | device: {device} | "
        f"{seed_text} | lambda_qm: {lam_label} | "
        f"qm: monophosphine + bisphosphine"
    )
    print("versions | " + " | ".join(f"{k} {v}" for k, v in env.items()), flush=True)
    print(
        f"role MLP {D_MODEL}->128->{D_COND} (e,o,l_mono,l_bi,b,s) | "
        f"reactant MLP {D_COND * 4}->128->{D_RXN} | "
        f"yield {D_YIELD_IN}->128->1 | cdt = z_s + m_l z_l + m_b z_b | "
        f"mono head {D_COND}->{n_descriptors(MONO_QM_SOURCE)} ({MONO_QM_SOURCE}) | "
        f"bidentate head {D_COND}->{n_descriptors(BIDENTATE_QM_SOURCE)} "
        f"({BIDENTATE_QM_SOURCE}) | "
        f"loss = {_loss_formula(args)}",
        flush=True,
    )

    qm_sources: tuple[str, ...] = family.qm_sources
    unique_smiles: set[str] = set()
    yield_frames: list[pd.DataFrame] = []
    for split in splits:
        train_df, val_df, test_df = load_prepared_role_split(split, seeds[0])
        yield_frames.extend((train_df, val_df, test_df))
        for seed in seeds[1:]:
            yield_frames.extend(load_prepared_role_split(split, seed))
        probe_train = make_role_dataset(train_df)
        probe_val = make_role_dataset(val_df)
        probe_test = make_role_dataset(test_df)
        unique_smiles.update(
            unique_smiles_from_datasets(probe_train, probe_val, probe_test)
        )
    qm_corpora: dict[str, dict] = {}
    for src in qm_sources:
        smiles, values = external_qm_ligand_matrix(src)
        mean, std, n_fit = external_descriptor_statistics(values, source=src)
        qm_corpora[src] = {
            "smiles": smiles,
            "values": values,
            "mean": mean,
            "std": std,
            "n": n_fit,
        }
        print(
            f"selected {n_descriptors(src)}-d {qm_table_label(src)} | z-score fitted on "
            f"{n_fit:,} non-Perera ligands (ddof=0, constant std->1)",
            flush=True,
        )
        print(
            f"selected {src} descriptors: "
            + ", ".join(selected_descriptor_names(src)),
            flush=True,
        )
        if lam > 0 and not args.eval_only:
            unique_smiles.update(smiles)
    ligand_smiles, ligand_keys = yield_split_ligand_keys(yield_frames)
    assert_auxiliary_excludes_yield_ligands(qm_corpora, ligand_smiles, ligand_keys)
    print(
        f"auxiliary exclusion: {len(ligand_smiles)} yield-split ligands and "
        f"{len(ligand_keys)} InChIKey-14 values are absent from every auxiliary corpus",
        flush=True,
    )
    descriptor_stats = {
        src: (bundle["mean"], bundle["std"]) for src, bundle in qm_corpora.items()
    }
    encoder_model = ReactionConditionModel(
        dropout=DROPOUT,
        descriptor_stats=descriptor_stats,
        qm_sources=qm_sources,
        load_encoder=True,
    ).to(device)
    cache = build_encoder_cache(
        encoder_model.encoder,
        tokenizer,
        sorted(unique_smiles),
        device,
        batch_size=BATCH_SIZE,
    )
    frozen_encoder_params = sum(p.numel() for p in encoder_model.encoder.parameters())
    encoder_model.release_encoder()
    del encoder_model

    print(
        f"===== lambda_qm {lam_label} | loss = {_loss_formula(args)} =====",
        flush=True,
    )
    all_split_results: list[tuple[str, list[dict]]] = []
    for split in splits:
        print(f"===== split {split} | lambda_qm {lam_label} =====", flush=True)
        results = []
        for seed in seeds:
            print(
                f"===== split {split} | lambda_qm {lam_label} | seed {seed} =====",
                flush=True,
            )
            train_df, val_df, test_df = load_prepared_role_split(split, seed)
            results.append(
                run_one_seed(
                    args,
                    seed,
                    split,
                    device=device,
                    env=env,
                    cache=cache,
                    train_df=train_df,
                    val_df=val_df,
                    test_df=test_df,
                    qm_sources=qm_sources,
                    qm_corpora=qm_corpora,
                    frozen_encoder_params=frozen_encoder_params,
                )
            )
        all_split_results.append((split, results))
        print(
            f"===== {split} | lambda_qm {lam_label} per-seed summary =====",
            flush=True,
        )
        for seed, row in zip(seeds, results):
            print(f"seed {seed}")
            _print_seed_metric_line("test yield", row["yield"])
        print(
            f"===== {split} | lambda_qm {lam_label} mean ± std over {len(seeds)} seeds =====",
            flush=True,
        )
        _print_mean_std_line("test yield", [row["yield"] for row in results])

    _print_family_yield_summary(family, lam_label, seeds, all_split_results)
    _release_embedding_cache(cache)
    return [(lam, all_split_results)]



ALL_MONOPHOSPHINE_DESCRIPTORS = (
    'vmin_vmin_boltz',
    'vmin_r_boltz',
    'fmo_e_homo_boltz',
    'fmo_e_lumo_boltz',
    'fmo_mu_boltz',
    'fmo_eta_boltz',
    'fmo_omega_boltz',
    'somo_ra_boltz',
    'somo_rc_boltz',
    'nbo_P_boltz',
    'nbo_P_ra_boltz',
    'spindens_P_ra_boltz',
    'nbo_P_rc_boltz',
    'spindens_P_rc_boltz',
    'nmr_P_boltz',
    'nmrtens_sxx_P_boltz',
    'nmrtens_syy_P_boltz',
    'nmrtens_szz_P_boltz',
    'efg_amp_P_boltz',
    'efgtens_xx_P_boltz',
    'efgtens_yy_P_boltz',
    'efgtens_zz_P_boltz',
    'nuesp_P_boltz',
    'E_solv_cds_boltz',
    'E_solv_total_boltz',
    'E_solv_elstat_boltz',
    'E_oxidation_boltz',
    'E_reduction_boltz',
    'fukui_p_boltz',
    'fukui_m_boltz',
    'Pint_P_int_boltz',
    'Pint_dP_boltz',
    'Pint_P_min_boltz',
    'Pint_P_max_boltz',
    'dipolemoment_boltz',
    'dipolemoment_min',
    'dipolemoment_max',
    'dipolemoment_delta',
    'dipolemoment_vburminconf',
    'qpole_amp_boltz',
    'qpole_amp_min',
    'qpole_amp_max',
    'qpole_amp_delta',
    'qpole_amp_vburminconf',
    'qpoletens_xx_boltz',
    'qpoletens_xx_min',
    'qpoletens_xx_max',
    'qpoletens_xx_delta',
    'qpoletens_xx_vburminconf',
    'qpoletens_yy_boltz',
    'qpoletens_yy_min',
    'qpoletens_yy_max',
    'qpoletens_yy_delta',
    'qpoletens_yy_vburminconf',
    'qpoletens_zz_boltz',
    'qpoletens_zz_min',
    'qpoletens_zz_max',
    'qpoletens_zz_delta',
    'qpoletens_zz_vburminconf',
    'nbo_lp_P_percent_s_boltz',
    'nbo_lp_P_occ_boltz',
    'nbo_lp_P_e_boltz',
    'nbo_bd_e_max_boltz',
    'nbo_bd_e_avg_boltz',
    'nbo_bds_e_min_boltz',
    'nbo_bds_e_avg_boltz',
    'nbo_bd_occ_min_boltz',
    'nbo_bd_occ_avg_boltz',
    'nbo_bds_occ_max_boltz',
    'nbo_bds_occ_avg_boltz',
    'volume_boltz',
    'surface_area_boltz',
    'sphericity_boltz',
    'pyr_P_boltz',
    'pyr_P_min',
    'pyr_P_max',
    'pyr_P_delta',
    'pyr_P_vburminconf',
    'pyr_alpha_boltz',
    'pyr_alpha_min',
    'pyr_alpha_max',
    'pyr_alpha_delta',
    'pyr_alpha_vburminconf',
    'vbur_vtot_boltz',
    'vbur_ratio_vbur_vtot_boltz',
    'vbur_vbur_boltz',
    'vbur_vbur_min',
    'vbur_vbur_max',
    'vbur_vbur_delta',
    'vbur_vbur_vburminconf',
    'vbur_qvbur_min_boltz',
    'vbur_qvbur_min_min',
    'vbur_qvbur_min_max',
    'vbur_qvbur_min_delta',
    'vbur_qvbur_min_vburminconf',
    'vbur_qvbur_max_boltz',
    'vbur_qvbur_max_min',
    'vbur_qvbur_max_max',
    'vbur_qvbur_max_delta',
    'vbur_qvbur_max_vburminconf',
    'vbur_qvtot_min_boltz',
    'vbur_qvtot_min_min',
    'vbur_qvtot_min_max',
    'vbur_qvtot_min_delta',
    'vbur_qvtot_min_vburminconf',
    'vbur_qvtot_max_boltz',
    'vbur_qvtot_max_min',
    'vbur_qvtot_max_max',
    'vbur_qvtot_max_delta',
    'vbur_qvtot_max_vburminconf',
    'vbur_max_delta_qvbur_boltz',
    'vbur_max_delta_qvbur_min',
    'vbur_max_delta_qvbur_max',
    'vbur_max_delta_qvbur_delta',
    'vbur_max_delta_qvbur_vburminconf',
    'vbur_max_delta_qvtot_boltz',
    'vbur_max_delta_qvtot_min',
    'vbur_max_delta_qvtot_max',
    'vbur_max_delta_qvtot_delta',
    'vbur_max_delta_qvtot_vburminconf',
    'vbur_ovbur_min_boltz',
    'vbur_ovbur_min_min',
    'vbur_ovbur_min_max',
    'vbur_ovbur_min_delta',
    'vbur_ovbur_min_vburminconf',
    'vbur_ovbur_max_boltz',
    'vbur_ovbur_max_min',
    'vbur_ovbur_max_max',
    'vbur_ovbur_max_delta',
    'vbur_ovbur_max_vburminconf',
    'vbur_ovtot_min_boltz',
    'vbur_ovtot_min_min',
    'vbur_ovtot_min_max',
    'vbur_ovtot_min_delta',
    'vbur_ovtot_min_vburminconf',
    'vbur_ovtot_max_boltz',
    'vbur_ovtot_max_min',
    'vbur_ovtot_max_max',
    'vbur_ovtot_max_delta',
    'vbur_ovtot_max_vburminconf',
    'vbur_near_vbur_boltz',
    'vbur_near_vbur_min',
    'vbur_near_vbur_max',
    'vbur_near_vbur_delta',
    'vbur_near_vbur_vburminconf',
    'vbur_far_vbur_boltz',
    'vbur_far_vbur_min',
    'vbur_far_vbur_max',
    'vbur_far_vbur_delta',
    'vbur_far_vbur_vburminconf',
    'vbur_near_vtot_boltz',
    'vbur_near_vtot_min',
    'vbur_near_vtot_max',
    'vbur_near_vtot_delta',
    'vbur_near_vtot_vburminconf',
    'vbur_far_vtot_boltz',
    'vbur_far_vtot_min',
    'vbur_far_vtot_max',
    'vbur_far_vtot_delta',
    'vbur_far_vtot_vburminconf',
    'sterimol_B1_boltz',
    'sterimol_B1_min',
    'sterimol_B1_max',
    'sterimol_B1_delta',
    'sterimol_B1_vburminconf',
    'sterimol_B5_boltz',
    'sterimol_B5_min',
    'sterimol_B5_max',
    'sterimol_B5_delta',
    'sterimol_B5_vburminconf',
    'sterimol_L_boltz',
    'sterimol_L_min',
    'sterimol_L_max',
    'sterimol_L_delta',
    'sterimol_L_vburminconf',
    'sterimol_burB1_boltz',
    'sterimol_burB1_min',
    'sterimol_burB1_max',
    'sterimol_burB1_delta',
    'sterimol_burB1_vburminconf',
    'sterimol_burB5_boltz',
    'sterimol_burB5_min',
    'sterimol_burB5_max',
    'sterimol_burB5_delta',
    'sterimol_burB5_vburminconf',
    'sterimol_burL_boltz',
    'sterimol_burL_min',
    'sterimol_burL_max',
    'sterimol_burL_delta',
    'sterimol_burL_vburminconf',
)

ALL_BISPHOSPHINE_DESCRIPTORS = (
    'R_NBO_min',
    'R_NBO_max',
    'R_NBO_avg',
    'RBack_NBO_min',
    'RBack_NBO_max',
    'RBack_NBO_avg',
    'P_NMR_min',
    'P_NMR_max',
    'P_NMR_avg',
    'aniso_P_NMR_min',
    'aniso_P_NMR_max',
    'aniso_P_NMR_avg',
    'P_NBO_min',
    'P_NBO_max',
    'P_NBO_avg',
    'Cl_NBO_min',
    'Cl_NBO_max',
    'Cl_NBO_avg',
    'NoPd_R_NBO_min',
    'NoPd_R_NBO_max',
    'NoPd_R_NBO_avg',
    'NoPd_Rback_NBO_min',
    'NoPd_Rback_NBO_max',
    'NoPd_Rback_NBO_avg',
    'NoPd_P_NMR_min',
    'NoPd_P_NMR_max',
    'NoPd_P_NMR_avg',
    'NoPd_aniso_P_NMR_min',
    'NoPd_aniso_P_NMR_max',
    'NoPd_aniso_P_NMR_avg',
    'NoPd_P_NBO_min',
    'NoPd_P_NBO_max',
    'NoPd_P_NBO_avg',
    'Homo',
    'Lumo',
    'dipole',
    'Pd_NBO',
    'NoPd_Homo',
    'NoPd_Lumo',
    'NoPd_dipole',
    'pol',
    'P_Pd_bond_occ_min',
    'P_Pd_bond_occ_max',
    'P_Pd_bond_occ_avg',
    'P_Pd_bond_eng_min',
    'P_Pd_bond_eng_max',
    'P_Pd_bond_eng_avg',
    'P_Pd_antibond_occ_min',
    'P_Pd_antibond_occ_max',
    'P_Pd_antibond_occ_avg',
    'P_Pd_antibond_eng_min',
    'P_Pd_antibond_eng_max',
    'P_Pd_antibond_eng_avg',
    'P_R_bond_occ_min',
    'P_R_bond_occ_max',
    'P_R_bond_occ_avg',
    'P_R_bond_eng_min',
    'P_R_bond_eng_max',
    'P_R_bond_eng_avg',
    'P_R_antibond_occ_min',
    'P_R_antibond_occ_max',
    'P_R_antibond_occ_avg',
    'P_R_antibond_eng_min',
    'P_R_antibond_eng_max',
    'P_R_antibond_eng_avg',
    'P_RBack_bond_occ_min',
    'P_RBack_bond_occ_max',
    'P_RBack_bond_occ_avg',
    'P_RBack_bond_eng_min',
    'P_RBack_bond_eng_max',
    'P_RBack_bond_eng_avg',
    'P_RBack_antibond_occ_min',
    'P_RBack_antibond_occ_max',
    'P_RBack_antibond_occ_avg',
    'P_RBack_antibond_eng_min',
    'P_RBack_antibond_eng_max',
    'P_RBack_antibond_eng_avg',
    'NoPd_P_LP_occ_min',
    'NoPd_P_LP_occ_max',
    'NoPd_P_LP_occ_avg',
    'NoPd_P_LP_eng_min',
    'NoPd_P_LP_eng_max',
    'NoPd_P_LP_eng_avg',
    'NoPd_P_R_bond_occ_min',
    'NoPd_P_R_bond_occ_max',
    'NoPd_P_R_bond_occ_avg',
    'NoPd_P_R_bond_eng_min',
    'NoPd_P_R_bond_eng_max',
    'NoPd_P_R_bond_eng_avg',
    'NoPd_P_R_antibond_occ_min',
    'NoPd_P_R_antibond_occ_max',
    'NoPd_P_R_antibond_occ_avg',
    'NoPd_P_R_antibond_eng_min',
    'NoPd_P_R_antibond_eng_max',
    'NoPd_P_R_antibond_eng_avg',
    'NoPd_P_RBack_bond_occ_min',
    'NoPd_P_RBack_bond_occ_max',
    'NoPd_P_RBack_bond_occ_avg',
    'NoPd_P_RBack_bond_eng_min',
    'NoPd_P_RBack_bond_eng_max',
    'NoPd_P_RBack_bond_eng_avg',
    'NoPd_P_RBack_antibond_occ_min',
    'NoPd_P_RBack_antibond_occ_max',
    'NoPd_P_RBack_antibond_occ_avg',
    'NoPd_P_RBack_antibond_eng_min',
    'NoPd_P_RBack_antibond_eng_max',
    'NoPd_P_RBack_antibond_eng_avg',
    'NoPd_LP_P_s_min',
    'NoPd_LP_P_s_max',
    'NoPd_LP_P_s_avg',
    'Pd_LP_1_occ',
    'Pd_LP_1_eng',
    'Pd_LP_2_occ',
    'Pd_LP_2_eng',
    'Pd_LP_3_occ',
    'Pd_LP_3_eng',
    'Pd_LP_4_occ',
    'Pd_LP_4_eng',
    'P_R_distance_min',
    'P_R_distance_max',
    'P_R_distance_avg',
    'P1_RBack1/P2_RBack2_distance_min',
    'P1_RBack1/P2_RBack2_distance_max',
    'P1_RBack1/P2_RBack2_distance_avg',
    'Cl-Pd_distance_min',
    'Cl-Pd_distance_max',
    'Cl-Pd_distance_avg',
    'P-Pd_distance_min',
    'P-Pd_distance_max',
    'P-Pd_distance_avg',
    'X_Angle_Sum_min',
    'X_Angle_Sum_max',
    'X_Angle_Sum_avg',
    'angle_Pd_P1_RBack1/Pd_P2_RBack2_min',
    'angle_Pd_P1_RBack1/Pd_P2_RBack2_max',
    'angle_Pd_P1_RBack1/Pd_P2_RBack2_avg',
    'angle_RPPd_min',
    'angle_RPPd_max',
    'angle_RPPd_avg',
    'angle_R1_P1_R2/R3_P2_R4_min',
    'angle_R1_P1_R2/R3_P2_R4_max',
    'angle_R1_P1_R2/R3_P2_R4_avg',
    'angle_RPRBack_min',
    'angle_RPRBack_max',
    'angle_RPRBack_avg',
    'bite_angle',
    'quadrants_3.0_Ang_min',
    'quadrants_3.0_Ang_max',
    'quadrants_3.0_Ang_avg',
    'quadrants_4.0_Ang_min',
    'quadrants_4.0_Ang_max',
    'quadrants_4.0_Ang_avg',
    'quadrants_5.0_Ang_min',
    'quadrants_5.0_Ang_max',
    'quadrants_5.0_Ang_avg',
    'quadrants_6.0_Ang_min',
    'quadrants_6.0_Ang_max',
    'quadrants_6.0_Ang_avg',
    'quadrants_7.0_Ang_min',
    'quadrants_7.0_Ang_max',
    'quadrants_7.0_Ang_avg',
    'octants_3.0_Ang_min',
    'octants_3.0_Ang_max',
    'octants_3.0_Ang_avg',
    'octants_4.0_Ang_min',
    'octants_4.0_Ang_max',
    'octants_4.0_Ang_avg',
    'octants_5.0_Ang_min',
    'octants_5.0_Ang_max',
    'octants_5.0_Ang_avg',
    'octants_6.0_Ang_min',
    'octants_6.0_Ang_max',
    'octants_6.0_Ang_avg',
    'octants_7.0_Ang_min',
    'octants_7.0_Ang_max',
    'octants_7.0_Ang_avg',
    'Vbur%_3.0_Ang',
    'Vbur%_4.0_Ang',
    'Vbur%_5.0_Ang',
    'Vbur%_6.0_Ang',
    'Vbur%_7.0_Ang',
)


def raw_descriptor_columns(source: str) -> list[str]:
    """The selected descriptor columns of one corpus, in table order."""
    if source == MONO_QM_SOURCE:
        # union of the requested Kraken suffix sets, in the original 190-column order.
        if "all" in RUNTIME.mono_targets:
            return list(ALL_MONOPHOSPHINE_DESCRIPTORS)
        suffixes = tuple(MONO_TARGET_SETS[name] for name in RUNTIME.mono_targets)
        return [name for name in ALL_MONOPHOSPHINE_DESCRIPTORS if name.endswith(suffixes)]
    if source == BIDENTATE_QM_SOURCE:
        # walk the 181 columns in table order and keep the requested _min/_max/_avg variants and, with --bis-other,
        # the 22 columns without variants, so every kept column keeps the table's relative order. A derived
        # <stem>_delta (max - min, added in read_bisphosphine_table) is placed right after that stem's last variant.
        stems = set(bisphosphine_delta_stems())
        other = set(bisphosphine_other_columns())
        chosen = {s for s in RUNTIME.bis_targets if s != "delta"}
        want_delta = "delta" in RUNTIME.bis_targets
        last_variant = {}
        for i, n in enumerate(ALL_BISPHOSPHINE_DESCRIPTORS):
            stem, _, suffix = n.rpartition("_")
            if suffix in ("min", "max", "avg") and stem in stems:
                last_variant[stem] = i
        cols = []
        for i, n in enumerate(ALL_BISPHOSPHINE_DESCRIPTORS):
            stem, _, suffix = n.rpartition("_")
            if n in other:
                if RUNTIME.bis_other:
                    cols.append(n)
                continue
            if suffix in chosen:
                cols.append(n)
            if want_delta and last_variant.get(stem) == i:
                cols.append(f"{stem}_delta")
        return cols
    raise ValueError(f"Unknown QM source {source!r}; expected {TABLE_QM_SOURCES}")


ORIGINAL_ARGV = tuple(sys.argv)
# Capture imported source bytes once: later edits cannot relabel a live run.
_IMPORTED_SOURCE_BYTES = {str(path.relative_to(ROOT)): path.read_bytes()
                          for path in (Path(__file__),)}


def _parse_runtime_options(argv):
    """Descriptor target-set options, read at import; every other option goes to parse_args()."""
    parser = argparse.ArgumentParser(add_help=False)
    # per-source target sets (see the module docstring).
    parser.add_argument("--mono-targets", default="delta",
                        help="comma list of Kraken suffix sets: all, boltz, min, max, delta, vburminconf (default delta)")
    parser.add_argument("--bis-targets", default="delta",
                        help="comma list of bisphosphine sets: min, max, avg, delta (default delta)")
    other = parser.add_mutually_exclusive_group()
    other.add_argument("--bis-other", dest="bis_other", action="store_true",
                       help="also target the 22 bisphosphine columns without _min/_max/_avg variants")
    other.add_argument("--no-bis-other", dest="bis_other", action="store_false")
    parser.set_defaults(bis_other=False)
    options, remaining = parser.parse_known_args(argv)
    options.mono_targets = _parse_target_sets(options.mono_targets, MONO_TARGET_SETS, "--mono-targets")
    options.bis_targets = _parse_target_sets(options.bis_targets, BIS_TARGET_SETS, "--bis-targets")
    if "all" in options.mono_targets and len(options.mono_targets) > 1:
        raise ValueError("--mono-targets all already contains every Kraken set")
    return options, remaining


# set name -> Kraken column suffix ("" = every column)
MONO_TARGET_SETS = {"all": "", "boltz": "_boltz", "min": "_min", "max": "_max",
                    "delta": "_delta", "vburminconf": "_vburminconf"}
BIS_TARGET_SETS = ("min", "max", "avg", "delta")


def _parse_target_sets(text: str, allowed, flag: str) -> tuple[str, ...]:
    requested = [t.strip() for t in text.split(",") if t.strip()]
    unknown = [t for t in requested if t not in allowed]
    if unknown or not requested:
        raise ValueError(f"{flag} takes a comma-separated subset of {', '.join(allowed)}, got {text!r}")
    return tuple(name for name in allowed if name in requested)   # canonical order, duplicates dropped


def bisphosphine_other_columns() -> list[str]:
    """The bisphosphine columns that are not a _min/_max/_avg variant of a delta stem (22), in table order."""
    stems = set(bisphosphine_delta_stems())
    return [n for n in ALL_BISPHOSPHINE_DESCRIPTORS
            if not (n.rsplit("_", 1)[-1] in ("min", "max", "avg") and n.rsplit("_", 1)[0] in stems)]


def target_set_tag() -> str:
    tag = "_m" + "+".join(RUNTIME.mono_targets) + "_b" + "+".join(RUNTIME.bis_targets)
    return tag + ("+other" if RUNTIME.bis_other else "")


RUNTIME, _BASE_ARGV = _parse_runtime_options(sys.argv[1:])
_BUILD_ENCODER_CACHE = build_encoder_cache
ENCODER_CACHE_PATH = ROOT / "data/encoder_cache/molformer_qm_ca.pt"


def _cached_encoder_embeddings(encoder, tokenizer, smiles, device, batch_size=32):
    """Reuse frozen embeddings only for the exact encoder/preprocessing identity."""
    identity = {
        "encoder": ENCODER_NAME, "revision": ENCODER_REVISION,
        "transformers": str(transformers.__version__),
        "torch": str(torch.__version__), "device": str(device),
        "pooling": "masked_mean_v1", "deterministic_eval": True,
    }
    cache = {}
    path = ENCODER_CACHE_PATH
    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("identity") == identity:
            cache = saved["embeddings"]
    missing = sorted(set(smiles).difference(cache))
    if missing:
        cache.update(_BUILD_ENCODER_CACHE(encoder, tokenizer, missing, device,
                                         batch_size=batch_size))
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"identity": identity, "embeddings": cache}, path)
    print(f"persistent encoder cache: {len(smiles):,} requested; "
          f"{len(missing):,} encoded; {path}", flush=True)
    return {smi: cache[smi] for smi in smiles}


def _install_descriptor_tables(mono: tuple[str, ...], bis: tuple[str, ...]) -> None:
    global QM_TABLES
    QM_TABLES = {
        MONO_QM_SOURCE: replace(QM_TABLES[MONO_QM_SOURCE], descriptors=mono),
        BIDENTATE_QM_SOURCE: replace(QM_TABLES[BIDENTATE_QM_SOURCE], descriptors=bis),
    }
    read_monophosphine_table.cache_clear()
    read_bisphosphine_table.cache_clear()


def _configure_all_descriptor_candidates() -> None:
    mono = tuple(raw_descriptor_columns(MONO_QM_SOURCE))
    bis = tuple(raw_descriptor_columns(BIDENTATE_QM_SOURCE))
    if not mono or not bis or len(set(mono)) != len(mono) or len(set(bis)) != len(bis):
        raise ValueError(f"empty or duplicated target set: {len(mono)} mono, {len(bis)} bis")
    if len(bisphosphine_delta_stems()) != 53 or len(bisphosphine_other_columns()) != 22:
        raise ValueError("bisphosphine table layout changed: expected 53 min/max/avg stems and 22 other columns")
    global RUN_NAME
    RUN_NAME = RUN_NAME_BASE + target_set_tag()   # idempotent: this function runs once per seed as well
    print(f"model.py: mono targets {'+'.join(RUNTIME.mono_targets)} = {len(mono)} Kraken columns | "
          f"bis targets {'+'.join(RUNTIME.bis_targets)}{' + other' if RUNTIME.bis_other else ''} = {len(bis)} columns "
          f"| run name {RUN_NAME}", flush=True)
    _install_descriptor_tables(mono, bis)


_configure_all_descriptor_candidates()


def _uniform_weights(n: int, device: torch.device) -> torch.Tensor:
    return torch.full((n,), 1.0 / n, device=device)


def _descriptor_losses(
    model: ReactionConditionModel,
    source: str,
    qm_batch,
) -> torch.Tensor:
    ligand, raw_target = qm_batch
    prediction = model.forward_ligand_descriptors(ligand, source=source)
    target = model.scale_descriptors(raw_target, source=source)
    return (prediction - target).square().mean(dim=0)


def _yield_loss(model, batch):
    prediction, _ = model(*batch[:-1])
    labels = batch[-1]
    return nn.functional.mse_loss(prediction, labels), prediction, labels


def _next_cycling(iterator, loader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def _weighted_inner_loss(
    model,
    yield_batch,
    qm_batches,
    lambda_qm,
    column_weights,
    *,
    return_prediction=False,
):
    """Yield MSE plus lambda_qm times each source's weighted mean descriptor MSE (uniform weights 1/n)."""
    yield_loss, prediction, labels = _yield_loss(model, yield_batch)
    total = yield_loss
    per_source = {}
    for source, qm_batch in qm_batches.items():
        losses = _descriptor_losses(model, source, qm_batch)
        weights = column_weights[source]
        source_loss = (weights * losses).sum() / weights.sum()
        per_source[source] = source_loss
        total = total + lambda_qm[source] * source_loss
    result = (total, yield_loss, per_source)
    return (*result, (prediction, labels)) if return_prediction else result


def _validation_epoch(model, loader, device):
    """Eval-mode pass: yield MSE and MAE in percentage points, MSE of yield/100, and nan (no descriptor loss)."""
    model.train(False)
    sse = torch.zeros((), device=device)
    sae = torch.zeros((), device=device)
    n_samples = 0
    for batch in loader:
        with torch.no_grad():
            _, prediction, labels = _yield_loss(model, batch)
        diff = prediction - labels
        sse += diff.square().sum()
        sae += diff.abs().sum()
        n_samples += labels.numel()
    return (
        float(sse) * YIELD_SCALE**2 / n_samples,
        float(sae) * YIELD_SCALE / n_samples,
        float(sse) / n_samples,
        float("nan"),
    )


def _clone_state_dict(state):
    """Copy a state dict, cloning every tensor."""
    if torch.is_tensor(state):
        return state.detach().clone()
    if isinstance(state, dict):
        return {key: _clone_state_dict(value) for key, value in state.items()}
    if isinstance(state, list):
        return [_clone_state_dict(value) for value in state]
    if isinstance(state, tuple):
        return tuple(_clone_state_dict(value) for value in state)
    return state


def _train_joint_weights(
    model, train_loader, val_loader, device, optimizer,
    ckpt_path, run_meta, lambda_qm, qm_loaders, save,
):
    """Concerted training (lambda_qm > 0).

    Every yield batch is paired with one batch of each active descriptor
    corpus (the corpus loaders restart every epoch and cycle when exhausted)
    and the model takes one AdamW step on L_yield + sum_s lambda_qm * L_qm,s,
    each descriptor weighted 1/n_s. After every epoch the validation MSE is
    computed; the epoch with the lowest value (strict improvement) is restored
    and, with save, written as the checkpoint.
    """
    names = {source: selected_descriptor_names(source) for source in lambda_qm}
    weights = {source: _uniform_weights(len(values), device) for source, values in names.items()}
    best_mse, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, EPOCHS + 1):
        epoch_started = time.perf_counter()
        qm_iterators = {source: iter(loader) for source, loader in qm_loaders.items()}
        model.train(True)
        sse = torch.zeros((), device=device)
        sae = torch.zeros((), device=device)
        qm_total = torch.zeros((), device=device)
        bad_loss = torch.zeros((), dtype=torch.bool, device=device)
        n_samples = n_qm_steps = 0
        for batch in train_loader:
            qm_batches = {}
            for source in lambda_qm:
                qm_batches[source], qm_iterators[source] = _next_cycling(
                    qm_iterators[source], qm_loaders[source])
            loss, _, per_source, (prediction, labels) = _weighted_inner_loss(
                model, batch, qm_batches, lambda_qm, weights, return_prediction=True)
            bad_loss |= ~torch.isfinite(loss.detach())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            diff = prediction.detach() - labels
            sse += diff.square().sum()
            sae += diff.abs().sum()
            n_samples += labels.numel()
            if per_source:
                qm_total += torch.stack(
                    [value.detach() for value in per_source.values()]
                ).sum()   # L_qm = sum over sources, the quantity lambda_qm multiplies
                n_qm_steps += 1
        sse_value = float(sse)
        sae_value = float(sae)
        qm_value = float(qm_total)
        if bool(bad_loss):
            raise RuntimeError("Non-finite joint training loss")
        val_metrics = _validation_epoch(model, val_loader, device)
        if not np.isfinite(val_metrics[0]):
            raise RuntimeError("Non-finite validation loss")
        improved = val_metrics[0] < best_mse
        if improved:
            best_mse, best_epoch = val_metrics[0], epoch
            best_state = _clone_state_dict(model.state_dict())
        elapsed = time.perf_counter() - epoch_started
        # 'qm_sum' = L_qm summed over sources. The aggregate scripts parse this line up to 'val MSE'.
        print(f"joint epoch [{epoch}] | train MSE {sse_value * YIELD_SCALE**2 / n_samples:.4f} "
              f"MAE {sae_value * YIELD_SCALE / n_samples:.4f} "
              f"qm_sum {qm_value / n_qm_steps if n_qm_steps else 0:.4f} | "
              f"val MSE {val_metrics[0]:.4f} MAE {val_metrics[1]:.4f} | {elapsed:.1f}s"
              + ("  <- best" if improved else ""), flush=True)
    if best_state is None:
        raise RuntimeError("Joint training produced no checkpoint")
    model.load_state_dict(best_state)
    run_meta.update(selected_epoch=best_epoch, maximum_epochs=EPOCHS)
    if save:
        save_checkpoint(ckpt_path, model, best_epoch, best_mse, run_meta=run_meta)
    return best_mse


def _new_model(device, qm_sources, qm_corpora):
    stats = {
        source: (bundle["mean"], bundle["std"])
        for source, bundle in qm_corpora.items()
    }
    return ReactionConditionModel(
        dropout=DROPOUT,
        descriptor_stats=stats,
        qm_sources=qm_sources,
        load_encoder=False,
    ).to(device)


def make_role_dataset(frame):
    """Yield rows are molecular structures. QM labels supervise auxiliary training only."""
    return PereraRoleDataset(frame)


def _research_identity(split, seed):
    files = []
    folder = prepared_split_dir(split, seed)
    files.extend(folder / name for name in ("train.csv", "validation.csv", "test.csv"))
    files.extend(table.csv for table in QM_TABLES.values())
    return {
        "file_sha256": {**{name: hashlib.sha256(content).hexdigest()
                            for name, content in _IMPORTED_SOURCE_BYTES.items()},
                        **{str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in files if path.is_file()}},
        "encoder": ENCODER_NAME, "encoder_revision": ENCODER_REVISION,
        "pooling": "masked_mean_v1", "yield_scale": YIELD_SCALE,
        "learning_rate": LR, "weight_decay": WEIGHT_DECAY,
        "dropout": DROPOUT, "batch_size": BATCH_SIZE,
        "maximum_epochs": EPOCHS,
        "seed_policy": "fixed train/validation partitions; seeded initialization and training shuffle",
    }


def _weighting_rule(active: bool) -> str:
    if active:
        return (
            "uniform weights 1/n over every descriptor; "
            "checkpoint minimizes full-split validation MSE in yield percentage points"
        )
    return (
        "yield MSE only; "
        "checkpoint minimizes full-split validation MSE in yield percentage points"
    )


def run_one_seed(
    args,
    seed,
    split,
    *,
    device,
    env,
    cache,
    train_df,
    val_df,
    test_df,
    qm_sources,
    qm_corpora,
    frozen_encoder_params,
):
    # Every run retains the complete descriptor tables and heads.
    _configure_all_descriptor_candidates()
    seed_everything(seed)
    candidates = {
        source: selected_descriptor_names(source) for source in qm_sources
    }
    val_set = make_role_dataset(val_df)
    test_set = make_role_dataset(test_df)
    full_train_set = make_role_dataset(train_df)
    ckpt_path = default_ckpt_path(args, seed, split)

    if not args.eval_only and _saves_checkpoint(args.save) and ckpt_path.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint: {ckpt_path}")
    if args.eval_only and not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model = _new_model(device, qm_sources, qm_corpora)
    folder = prepared_split_dir(split, seed)
    print(f"source train: {folder / 'train.csv'}")
    print(f"source validation: {folder / 'validation.csv'}")
    print(f"source test: {folder / 'test.csv'}")
    print(
        f"seed {seed} | train size: {len(full_train_set)} | "
        f"val size: {len(val_set)} | test size: {len(test_set)}"
    )
    test_loader = make_loader(
        test_set, cache, BATCH_SIZE, False, seed=seed, device=device
    )

    if args.eval_only:
        metrics, _true_yield, _predicted_yield = evaluate_test(
            model, test_loader, test_set, device, ckpt_path, load_ckpt=True
        )
        return {"yield": metrics}

    val_loader = make_loader(
        val_set, cache, BATCH_SIZE, False, seed=seed, device=device
    )
    full_train_loader = make_loader(
        full_train_set, cache, BATCH_SIZE, True, seed=seed, device=device
    )
    lambda_qm = lambda_qm_weights(args)
    active = {source: value for source, value in lambda_qm.items() if value > 0}
    qm_loaders = {}
    qm_batch_sizes = {}
    train_loader = full_train_loader
    if active:
        # Auxiliary batches cover the corpus alongside the full original train split.
        for index, source in enumerate(qm_sources):
            if source not in active:
                continue
            bundle = qm_corpora[source]
            qm_values = bundle["values"]
            if args.shuffle_qm_targets:
                qm_values = _shuffled_descriptor_values(
                    qm_values, source=source, seed=seed, index=index
                )
            qm_set = QmLigandDataset(bundle["smiles"], qm_values,
                                          n_desc=n_descriptors(source))
            qm_batch_sizes[source] = qm_batch_size_for_yield_epoch(len(qm_set), len(train_loader))
            qm_loaders[source] = make_loader(qm_set, cache, qm_batch_sizes[source], True,
                                                  seed=seed + index + 1, qm=True, device=device)
            print(f"QM {source}: {len(qm_set):,} ligands | "
                  f"{n_descriptors(source)} descriptors | batch {qm_batch_sizes[source]}",
                  flush=True)
        print(
            f"joint training: all {len(full_train_set)} train rows; "
            f"validation ({len(val_set)} rows) for checkpoint selection",
            flush=True,
        )

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=LR, weight_decay=WEIGHT_DECAY
    )
    run_meta = {
        "method": "uniform_all_descriptor_weighting" if active else "yield_only",
        "reproducibility": _research_identity(split, seed),
        "seed": seed,
        "split": split,
        "device": str(device),
        "environment": env,
        "lambda_qm": args.lambda_qm,
        "qm_sources": list(qm_sources),
        "qm_batch_size": qm_batch_sizes,
        "qm_duplicate_policy": (
            "smallest original ID among complete rows; ID/ligand_id/molecule_id "
            "numeric then text order; SMILES and descriptor SHA256 break ties; "
            "same ordering for auxiliary corpus and descriptor lookup"
        ),
        "qm_training_ligands": {
            source: len(qm_corpora[source]["smiles"])
            for source in qm_sources
        },
        "descriptor_scaler": "external_non_Perera_zscore",
        "descriptor_scaler_n_fit": {
            source: int(qm_corpora[source]["n"])
            for source in qm_sources
        },
        "descriptor_names": candidates,
        "validation_rows": len(val_set),
        "model_training_rows": len(full_train_set),
        "prepared_split_directory": str(PREPARED_SPLIT_DIR),
        "validation_split_method": "seeded_random",
        "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "frozen_encoder_parameter_count": frozen_encoder_params,
        "command": list(ORIGINAL_ARGV),
        "descriptor_weighting": _weighting_rule(bool(active)),
        "checkpoint_criterion": (
            "minimum full-split validation MSE in yield percentage points; "
            "strict improvement; every epoch is trained"
        ),
        "initialization_seed": seed,
        "training_dropout_seed": seed + 20_000,
    }
    if args.shuffle_qm_targets:
        run_meta["qm_target_shuffle"] = {
            "control": "shuffled targets: ligand -> descriptor rows permuted within each corpus",
            "scope": "descriptor corpus only",
            "preserved": "descriptor matrix, column distributions and correlations, "
                         "z-score statistics, head architecture, initial loss scale",
            "removed": "ligand/descriptor correspondence",
            "permutation_seed_base": SHUFFLE_QM_SEED_BASE,
            "fixed_for_run": True,
        }
    print(
        f"trainable params: {sum(p.numel() for p in trainable):,} | "
        f"frozen encoder params: {frozen_encoder_params:,}",
        flush=True,
    )
    # Reset dropout RNG after model initialization for repeatable training.
    seed_everything(seed + 20_000)
    training_start = time.perf_counter()
    if active:
        best_val_mse = _train_joint_weights(
            model, train_loader, val_loader, device, optimizer,
            ckpt_path, run_meta, active, qm_loaders, _saves_checkpoint(args.save),
        )
    else:
        best_val_mse = train_with_best_checkpoint(
            model,
            full_train_loader,
            val_loader,
            device,
            optimizer,
            EPOCHS,
            ckpt_path,
            run_meta=run_meta,
            lambda_qm=active,
            qm_loaders=None,
            save=_saves_checkpoint(args.save),
        )
    run_meta["training_seconds"] = time.perf_counter() - training_start
    print(f"best val MSE: {best_val_mse:.4f}", flush=True)
    yield_metrics, _true_yield, _predicted_yield = evaluate_test(
        model, test_loader, test_set, device, ckpt_path, load_ckpt=False
    )
    return {"yield": yield_metrics}


def default_ckpt_path(args, seed: int, split: str) -> Path:
    identity_parts = [
        "uniform_all_descriptor_weighting",
        json.dumps(_research_identity(split, seed), sort_keys=True),
        str(EPOCHS),
        str(BATCH_SIZE),
        str(args.no_mono_qm), str(args.no_bis_qm), "mps",
    ]
    control_tag = ""
    if getattr(args, "shuffle_qm_targets", False):
        identity_parts.append(f"shuffle_qm_targets:{SHUFFLE_QM_SEED_BASE}")
        control_tag = "_shufqm"
    identity = "\x1e".join(identity_parts)
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:8]
    slug = split.strip("/").replace("/", "_")
    return CHECKPOINT_DIR / (
        f"{RUN_NAME}_{slug}_s{seed}_lam{_ckpt_num(args.lambda_qm)}{control_tag}_{digest}.pt"
    )


def _attach_run_log(args) -> Path:
    log_dir = LOG_DIR
    split = (args.split or "nosplit").strip("/").replace("/", "_")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = log_dir / (
        f"{RUN_NAME}_{split}_{stamp}.log"
    )
    _LOG_STATE["path"] = path
    if _saves_log(args.save):
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = path.open("w", encoding="utf-8")
        _LOG_STATE["file"] = log_file
        _LOG_STATE["stdout"] = sys.stdout
        _LOG_STATE["stderr"] = sys.stderr
        sys.stdout = _Tee(sys.stdout, log_file)
        sys.stderr = _Tee(sys.stderr, log_file)
    print(f"command: {' '.join(ORIGINAL_ARGV)}", flush=True)
    if _saves_log(args.save):
        print(f"log: {path}", flush=True)
    return path


def _loss_formula(args) -> str:
    if args.lambda_qm <= 0:
        return "yield MSE"
    return (f"joint: MSE(yield/100) + {args.lambda_qm:g} * "
            "SUM over sources of each source's mean standardized descriptor MSE")


def main() -> None:
    global build_encoder_cache
    sys.argv = [sys.argv[0], *_BASE_ARGV]
    if "-h" in _BASE_ARGV or "--help" in _BASE_ARGV:
        print("Target-set options: --mono-targets SETS --bis-targets SETS --bis-other | --no-bis-other\n")
        parse_args()  # Prints base options and exits without an experiment.
        return
    build_encoder_cache = _cached_encoder_embeddings
    _run_experiments()


if __name__ == "__main__":
    main()
