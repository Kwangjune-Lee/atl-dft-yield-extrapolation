"""Yield model of Mono-LOLO (leave one monophosphine out, SM_MonoLOLO_<ligand>, 8 folds) on the Perera Suzuki data, with
the Kraken monophosphine descriptors as the only descriptor task. It is run through codes/train_mono_lolo.py (single_task,
concerted_matched, concerted_shuffled), which imports this file by path, selects the descriptor targets and the run name, and calls main().

Network: frozen MoLFormer encoder (masked-mean 768-d embeddings, cached in data/encoder_cache/molformer_qm_ca_lolo.pt)
-> component MLPs 768 -> 128 -> 64 for electrophile, organoboron, ligand, base and solvent (one ligand MLP for every
ligand) -> reactant MLP 256 -> 128 -> 64 and the conditions z_s + m_l z_l + m_b z_b -> yield regressor 256 -> 128 -> 1.
The descriptor head is Linear(64, n) on the ligand MLP output, n = number of selected Kraken descriptors.

Loss: MSE(yield / 100) + lambda_qm * L_qm. L_qm is the mean over the n descriptors of the MSE between the head output and
the z-scored descriptor targets on a batch of the Kraken corpus (Perera ligands removed; z-score fitted on that corpus).
lambda_qm = 0 is the single-task model. --shuffle-qm-targets permutes the ligand -> descriptor rows of the corpus once per
run (shuffled-target control).

Training: AdamW (lr 1e-4, weight decay 0.01), batch 32, --epochs epochs; the epoch with the lowest validation yield MSE
(strict improvement) is kept, and the test set is evaluated once, after training.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import transformers
from rdkit import Chem, RDLogger
from torch.utils.data import Dataset
from transformers import AutoModel, AutoTokenizer

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[2]  # repository root: data/, logs/, checkpoints/ (this file lives in codes/models/)
CHECKPOINT_DIR = ROOT / "checkpoints"  # the training scripts set checkpoints/<model>/
LOG_DIR = ROOT / "logs"  # run log and summary csv; the training scripts set logs/<model>/mono_lolo/
RUN_NAME = "model_mono_lolo"  # the training scripts set <model>_<descriptor set>
PREPARED_SPLIT_DIR = ROOT / "data" / "splits"
# The Mono-LOLO runs use their own MoLFormer encoder cache (its MPS embeddings differ from the public-split cache by up to ~1e-5).
ENCODER_CACHE_PATH = ROOT / "data/encoder_cache/molformer_qm_ca_lolo.pt"
COMPONENT_COLS = ("reactant_1", "reactant_2", "ligand", "base", "solvent")
ENCODER_NAME = "ibm/MoLFormer-XL-both-10pct"
D_MODEL = 768
D_COND = 64
D_RXN = 64
D_YIELD_IN = D_RXN * 4
YIELD_SCALE = 100.0
DROPOUT = 0.1
EPOCHS = 100
BATCH_SIZE = 32
LR = 1e-4
WEIGHT_DECAY = 0.01
EMPTY_SMILES = "*"
REPEAT_SEEDS = (40, 41, 42, 43, 44, 45, 46, 47, 48, 49)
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

# Mono-LOLO folds over the eight Perera monophosphines (split slug, Perera name).
LOLO_MONO_LIGANDS = (
    ("PtBu3", "P(tBu)3"), ("PPh3", "P(Ph)3"), ("AmPhos", "AmPhos"), ("PCy3", "P(Cy)3"),
    ("PoTol3", "P(o-Tol)3"), ("CataCXiumA", "CataCXium A"), ("SPhos", "SPhos"), ("XPhos", "XPhos"),
)
MONO_LOLO_SPLITS = tuple(f"SM_MonoLOLO_{slug}" for slug, _ in LOLO_MONO_LIGANDS)
MONO_LOLO_ALL = "SM_MonoLOLO_All"
LOLO_VALIDATION_FRACTION = 0.1
LOLO_SEED_OFFSET = 61_000  # Validation draw: rng(seed + offset), independent of training seeds.
LOLO_SOURCE_SPLIT = "SM_Test1"  # train + validation + test of seed 40 is the full Perera table.

MONO_QM_SOURCE = "monophosphine"


# Every Kraken descriptor column (190); train_mono_lolo.py selects the targets from these by suffix (--qm-targets).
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


@dataclass(frozen=True)
class QmTable:
    name: str
    csv: Path
    label: str
    descriptors: tuple[str, ...]  # the selected target columns, in Kraken table order

    @property
    def n_desc(self) -> int:
        return len(self.descriptors)


# The only descriptor source: the Kraken monophosphine table. Its targets are empty until set_descriptor_targets().
QM_TABLES = {
    MONO_QM_SOURCE: QmTable(
        name=MONO_QM_SOURCE,
        csv=ROOT / "data/monophosphine/monophosphine_canonicalized.csv",
        label="monophosphine/monophosphine_canonicalized.csv",
        descriptors=(),
    ),
}
TABLE_QM_SOURCES = (MONO_QM_SOURCE,)


def set_descriptor_targets(names) -> None:
    """Use these Kraken columns (in this order) as the descriptor targets; the head gets one output per column."""
    global QM_TABLES
    names = tuple(names)
    unknown = sorted(set(names) - set(ALL_MONOPHOSPHINE_DESCRIPTORS))
    if not names or unknown:
        raise ValueError(f"Descriptor targets must be a nonempty subset of the Kraken columns; unknown: {unknown}")
    QM_TABLES = {MONO_QM_SOURCE: replace(QM_TABLES[MONO_QM_SOURCE], descriptors=names)}
    read_monophosphine_table.cache_clear()


def qm_cfg(source: str) -> QmTable:
    try:
        return QM_TABLES[source]
    except KeyError as exc:
        raise ValueError(f"Unknown QM source {source!r}; expected one of {TABLE_QM_SOURCES}") from exc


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
    """``--device`` (mps by default, as in the paper runs; cpu on request)."""
    if RUNTIME.device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("--device mps requested but Apple MPS is unavailable")
        return torch.device("mps")
    torch.set_num_threads(RUNTIME.threads)
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def regression_metrics(preds, labels) -> dict[str, float | int]:
    """R² = 1 - SSE/SST, RMSE and MAE on the supplied pairs.

    Residuals are cast to float64 before reduction. SST uses the mean of these labels, not a training-set mean. ``n`` is
    the number of pairs. For a zero-variance label set R² is 1 when the residual is also 0, and NaN otherwise.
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


def split_slug(name: str) -> str:
    return name.strip("/").split("/")[-1]


def prepared_split_dir(split: str, seed: int) -> Path:
    return PREPARED_SPLIT_DIR / split_slug(split) / f"seed{seed}"


def resolve_splits(name: str) -> list[str]:
    """SM_MonoLOLO_<ligand> runs that fold; SM_MonoLOLO_All runs all eight."""
    slug = split_slug(name)
    if slug == MONO_LOLO_ALL:
        return list(MONO_LOLO_SPLITS)
    if slug in MONO_LOLO_SPLITS:
        return [slug]
    raise ValueError(f"Unknown split {name}; expected {MONO_LOLO_ALL} or one of {', '.join(MONO_LOLO_SPLITS)}")


def ensure_lolo_splits(split: str, seeds) -> None:
    """Write data/splits/<split>/seed<s>/ for a Mono-LOLO split (SM_MonoLOLO_<ligand>) when it is absent.

    Test: every reaction with the held-out ligand. Train and validation: the other monophosphine reactions (no
    bisphosphine, no reactions without ligand); validation is a seeded random 10 % of them. Same rule as
    codes/data/prepare_data.py, which writes these files up front. Files are written atomically.
    """
    seeds = [seed for seed in seeds if not (prepared_split_dir(split, seed) / "test.csv").is_file()]
    if not seeds:
        return
    held_out = dict(LOLO_MONO_LIGANDS)[split.split("_", 2)[2]]
    rows = pd.concat(_load_prepared_role_files(LOLO_SOURCE_SPLIT, 40), ignore_index=True)
    canonical = [to_canonical_smiles(value, allow_empty=True) for value in rows["ligand"]]
    names = [ligand_display_name(smi) if smi else "None" for smi in canonical]
    is_held_out = np.array([name == held_out for name in names])
    if not is_held_out.any():
        raise ValueError(f"No Perera reactions with ligand {held_out}")
    keep = ~is_held_out
    keep &= np.array([smiles_phosphorus_count(smi) == 1 for smi in canonical])
    test, pool = rows[is_held_out], rows[keep].reset_index(drop=True)
    for seed in seeds:
        order = np.random.default_rng(seed + LOLO_SEED_OFFSET).permutation(len(pool))
        n_validation = int(round(LOLO_VALIDATION_FRACTION * len(pool)))
        validation_rows = np.sort(order[:n_validation])
        train_rows = np.sort(order[n_validation:])
        folder = prepared_split_dir(split, seed)
        folder.mkdir(parents=True, exist_ok=True)
        for name, frame in (("train", pool.iloc[train_rows]), ("validation", pool.iloc[validation_rows]),
                            ("test", test)):
            temporary = folder / f"{name}.csv.{os.getpid()}.tmp"
            frame.loc[:, [*COMPONENT_COLS, "YIELD"]].to_csv(temporary, index=False)
            os.replace(temporary, folder / f"{name}.csv")
        print(f"Mono-LOLO split {split} seed {seed}: test {held_out} {len(test)} rows | "
              f"train {len(train_rows)} | validation {n_validation} (monophosphine reactions only)", flush=True)


def read_prepared_role_csv(path: Path) -> pd.DataFrame:
    """Load one prepared yield split without dropping rows.

    Empty ligand or base cells are absent components. A missing yield or an empty file is an error. Reactant and
    solvent cells are kept as stripped text and canonicalized later.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Prepared split CSV not found: {path}. Run codes/data/prepare_data.py first.")
    df = pd.read_csv(path)
    _require_columns(df, (*COMPONENT_COLS, "YIELD"), str(path))
    out = pd.DataFrame()
    for col in COMPONENT_COLS:
        out[col] = ["" if pd.isna(value) else str(value).strip() for value in df[col].tolist()]
    out["YIELD"] = pd.to_numeric(df["YIELD"], errors="coerce")
    if out.empty or out["YIELD"].isna().any():
        raise ValueError(f"{path} has no rows or a missing yield")
    return out


def _load_prepared_role_files(split: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    folder = prepared_split_dir(split, seed)
    return (
        read_prepared_role_csv(folder / "train.csv"),
        read_prepared_role_csv(folder / "validation.csv"),
        read_prepared_role_csv(folder / "test.csv"),
    )


def load_prepared_role_split(split: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(train, validation, test) frames of data/splits/<split>/seed<seed>/."""
    return _load_prepared_role_files(split, seed)


@lru_cache(maxsize=None)
def cached_canonical_smiles(smiles: str, isomeric: bool = True) -> str | None:
    if not smiles:
        return ""
    return canonicalize_smiles(smiles, isomeric=isomeric)


def to_canonical_smiles(value, *, allow_empty: bool = False, isomeric: bool = True) -> str:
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
        raise ValueError(f"Expected {N_MONOPHOSPHINE_DFT} DFT descriptor columns, got {len(desc)}")
    return desc


def selected_descriptor_columns(table: pd.DataFrame, source: str) -> list[str]:
    """The selected Kraken columns, used directly as descriptor targets (the table must have all 190 columns)."""
    names = selected_descriptor_names(source)
    _require_columns(table, names, qm_table_label(source))
    dft_descriptor_columns(table)
    return names


def _read_ligand_csv(path: Path, label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{label} CSV not found: {path}. Run codes/data/prepare_data.py first.")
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


def _ordered_complete_descriptor_rows(table: pd.DataFrame, desc_cols: list[str]) -> tuple[pd.DataFrame, int]:
    """Order valid labels independently of CSV order and training seed.

    Prefer the smallest original ID (numeric order, then text), using ID, ligand_id and molecule_id in that priority
    order when available. Missing IDs sort last. SMILES and a descriptor-content hash break remaining ties. This is a
    reproducibility rule, not a judgment of chemical label quality.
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


def complete_unique_descriptor_rows(table: pd.DataFrame, desc_cols: list[str]) -> tuple[pd.DataFrame, int, int]:
    """Rows with every selected descriptor finite, one per SMILES (the first in the deterministic ID order)."""
    complete, n_dropped = _ordered_complete_descriptor_rows(table, desc_cols)
    n_duplicate = int(complete["smiles"].duplicated().sum())
    complete = complete.drop_duplicates("smiles", keep="first")
    complete = complete.loc[:, ["smiles", *desc_cols]].reset_index(drop=True)
    return complete, n_dropped, n_duplicate


def report_perera_qm_overlap(table: pd.DataFrame, source: str) -> None:
    """Perera ligands present in the descriptor table (by SMILES); they are removed from the corpus."""
    perera_smiles = perera_smiles_set()
    seen: set[str] = set()
    matches: list[tuple[str, str]] = []
    for smi in table["smiles"].tolist():
        if smi not in perera_smiles:
            continue
        name = PERERA_LIGAND_SMILES_TO_NAME.get(smi, smi)
        if name in seen:
            continue
        seen.add(name)
        matches.append((name, smi))
    matches.sort()
    print(f"Perera overlap with {qm_table_label(source)} (removed from the descriptor corpus): {len(matches)}",
          flush=True)
    if not matches:
        print("  (none)", flush=True)
        return
    for name, smi in matches:
        print(f"  {name:14s}  match=smiles       {smi}", flush=True)


def external_qm_ligand_matrix(source: str = MONO_QM_SOURCE) -> tuple[list[str], np.ndarray]:
    """The descriptor corpus: Kraken ligands that are not Perera ligands, complete in the selected columns, one per
    SMILES. Returns (SMILES, raw descriptor matrix)."""
    table = read_monophosphine_table(str(qm_cfg(source).csv))
    desc_cols = selected_descriptor_columns(table, source)
    report_perera_qm_overlap(table, source)
    keep = ~table["smiles"].isin(perera_smiles_set()) & table["smiles"].ne("")
    complete, n_dropped, n_duplicate = complete_unique_descriptor_rows(table.loc[keep], desc_cols)
    values = complete.loc[:, desc_cols].to_numpy(dtype=np.float64, copy=True)
    if values.shape[0] < 2:
        raise ValueError(f"Need at least two complete external DFT rows to fit scaler, got {values.shape[0]}")
    print(
        f"external {source} descriptor corpus: {values.shape[0]:,} complete non-Perera ligands "
        f"from {qm_table_label(source)} ({n_dropped} incomplete rows and {n_duplicate} duplicate SMILES dropped)",
        flush=True,
    )
    return complete["smiles"].tolist(), values


def external_descriptor_statistics(values: np.ndarray, source: str) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Population mean and standard deviation (ddof=0), then float32.

    A non-finite or near-zero standard deviation is replaced by 1 so a constant column remains defined and does not
    divide the z-score by zero. The fit uses only the corpus rows passed in, never yield-split labels.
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


def yield_split_ligand_keys(frames: list[pd.DataFrame]) -> tuple[set[str], set[str]]:
    """Canonical SMILES and InChIKey-14 of the ligands in train, validation and test (empty ligands are skipped)."""
    smiles: set[str] = set()
    for frame in frames:
        for raw in frame["ligand"].tolist():
            canonical = to_canonical_smiles(raw, allow_empty=True)
            if canonical:
                smiles.add(canonical)
    keys = {key for smi in smiles if (key := smiles_inchikey14(smi))}
    return smiles, keys


def assert_auxiliary_excludes_yield_ligands(qm_corpora: dict[str, dict], ligand_smiles: set[str],
                                            ligand_keys: set[str]) -> None:
    """Refuse to train if a corpus ligand is a ligand of the yield data (by SMILES or InChIKey-14)."""
    for source, bundle in qm_corpora.items():
        corpus = [str(smi) for smi in bundle["smiles"]]
        shared = sorted(set(corpus) & ligand_smiles)
        shared_keys = sorted({smi for smi in corpus if smi not in ligand_smiles
                              and (key := smiles_inchikey14(smi)) and key in ligand_keys})
        if shared or shared_keys:
            raise RuntimeError(f"{source} descriptor corpus contains yield-split ligands "
                               f"by SMILES {shared[:8]} or InChIKey-14 {shared_keys[:8]}")


def has_boron(smiles: str) -> bool:
    return bool(_BORON_ATOM_RE.search(smiles or ""))


def assign_suzuki_roles(reactant_1: str, reactant_2: str) -> tuple[str, str]:
    b1 = has_boron(reactant_1)
    b2 = has_boron(reactant_2)
    if b1 == b2:
        raise ValueError("Expected exactly one organoboron among reactant_1/reactant_2, "
                         f"got {reactant_1!r} and {reactant_2!r}")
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
    """Yield rows as canonical SMILES per component, presence masks of ligand and base, and yield / 100."""

    def __init__(self, df: pd.DataFrame):
        self.yields = df["YIELD"].astype(float).tolist()
        r1 = [to_canonical_smiles(x) for x in df["reactant_1"]]
        r2 = [to_canonical_smiles(x) for x in df["reactant_2"]]
        ligands = [to_canonical_smiles(x, allow_empty=True) for x in df["ligand"]]
        bases = [to_canonical_smiles(x, allow_empty=True) for x in df["base"]]
        solvents = [to_canonical_smiles(x) for x in df["solvent"]]
        self.electrophiles, self.organoborons, self.ligands = [], [], []
        self.bases, self.solvents = [], []
        self.m_l, self.m_b = [], []
        for a, b, ligand, base, solvent in zip(r1, r2, ligands, bases, solvents):
            electrophile, organoboron = assign_suzuki_roles(a, b)
            self.electrophiles.append(electrophile)
            self.organoborons.append(organoboron)
            self.ligands.append(ligand)
            self.bases.append(base)
            self.solvents.append(solvent)
            self.m_l.append(1.0 if ligand else 0.0)
            self.m_b.append(1.0 if base else 0.0)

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
            self.yields[idx] / YIELD_SCALE,
        )


class QmLigandDataset(Dataset):
    """Unique corpus ligand SMILES paired with the selected raw descriptors."""

    def __init__(self, smiles: list[str], descriptors: np.ndarray, n_desc: int | None = None):
        if descriptors.ndim != 2:
            raise ValueError(f"Expected QM descriptor matrix (*, n_desc), got {descriptors.shape}")
        if n_desc is None:
            n_desc = int(descriptors.shape[1])
        if len(smiles) != len(descriptors) or descriptors.shape[1] != n_desc:
            raise ValueError(f"Expected ({len(smiles)}, {n_desc}) descriptors, got {descriptors.shape}")
        if not np.isfinite(descriptors).all():
            raise ValueError("QM descriptors contain non-finite values")
        if len(set(smiles)) != len(smiles):
            raise ValueError("QM descriptor dataset must contain unique SMILES")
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
        for values in (dataset.electrophiles, dataset.organoborons, dataset.ligands, dataset.bases, dataset.solvents):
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
def build_encoder_cache(encoder: nn.Module, tokenizer, smiles: list[str], device: torch.device,
                        batch_size: int = 32) -> dict[str, torch.Tensor]:
    """Encode each unique SMILES once. Values are CPU masked-mean 768-d vectors."""
    encoder.eval()
    unique = list(dict.fromkeys(smiles))
    cache: dict[str, torch.Tensor] = {}
    n_tokens = 0
    for start in range(0, len(unique), batch_size):
        chunk = unique[start : start + batch_size]
        tokenized = tokenizer(chunk, padding=True, truncation=False, return_tensors="pt")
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
    print(f"encoder cache: {len(cache):,} unique SMILES | {n_tokens:,} tokens | "
          f"{nbytes / 1024**2:.1f} MB (CPU pooled {D_MODEL}-d)", flush=True)
    return cache


def _cached_encoder_embeddings(encoder, tokenizer, smiles, device, batch_size=32):
    """Embeddings from ENCODER_CACHE_PATH; reused only for the exact encoder/preprocessing identity. Missing SMILES are
    encoded and the file is rewritten atomically."""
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
        threads = torch.get_num_threads()
        if torch.device(device).type == "cpu":
            # Encoding is one-off and compute-bound; training stays single-threaded.
            torch.set_num_threads(max(threads, os.cpu_count() or 1))
        try:
            cache.update(build_encoder_cache(encoder, tokenizer, missing, device, batch_size=batch_size))
        finally:
            torch.set_num_threads(threads)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic replace: parallel runs may build the same cache concurrently.
        temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        torch.save({"identity": identity, "embeddings": cache}, temporary)
        os.replace(temporary, path)
    print(f"persistent encoder cache: {len(smiles):,} requested; {len(missing):,} encoded; {path}", flush=True)
    return {smi: cache[smi] for smi in smiles}


def qm_head_outputs(source: str) -> int:
    """One output per descriptor target."""
    return n_descriptors(source)


class ReactionConditionModel(nn.Module):
    """Frozen encoder + component MLPs + yield head + the Kraken descriptor head on the ligand MLP output."""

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
            raise ValueError(f"Unknown QM table source {unknown!r}; expected one of {TABLE_QM_SOURCES}")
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

        # Creation order fixes the seeded initialization; do not reorder.
        role_sizes = [D_MODEL, 128, D_COND]
        self.electrophile_mlp = MLP(role_sizes, dropout=dropout, activate_last=True)
        self.organoboron_mlp = MLP(role_sizes, dropout=dropout, activate_last=True)
        self.ligand_mlp = MLP(role_sizes, dropout=dropout, activate_last=True)
        self.base_mlp = MLP(role_sizes, dropout=dropout, activate_last=True)
        self.solvent_mlp = MLP(role_sizes, dropout=dropout, activate_last=True)
        self.reactant_mlp = MLP([D_COND * 4, 128, D_RXN], dropout=dropout, activate_last=True)
        self.yield_regressor = MLP([D_YIELD_IN, 128, 1], dropout=dropout, activate_last=False)
        stats = dict(descriptor_stats or {})
        self.descriptor_heads = nn.ModuleDict()
        for src in sources:
            n_desc = n_descriptors(src)
            self.descriptor_heads[src] = nn.Linear(D_COND, qm_head_outputs(src))
            mean, std = stats.get(src, (torch.zeros(n_desc), torch.ones(n_desc)))
            mean = mean.float().reshape(-1)
            std = std.float().reshape(-1)
            if mean.numel() != n_desc or std.numel() != n_desc:
                raise ValueError(f"{src} descriptor scaler dim {int(mean.numel())}/{int(std.numel())} "
                                 f"does not match selected descriptor count ({n_desc})")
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
            raise ValueError(f"QM source {source!r} is not configured; have {self.qm_sources}")
        return source

    def descriptor_head_for(self, source: str | None = None) -> nn.Linear:
        return self.descriptor_heads[self._resolve_qm_source(source)]

    def descriptor_mean_for(self, source: str | None = None) -> torch.Tensor:
        return getattr(self, f"descriptor_mean_{self._resolve_qm_source(source)}")

    def descriptor_std_for(self, source: str | None = None) -> torch.Tensor:
        return getattr(self, f"descriptor_std_{self._resolve_qm_source(source)}")

    def ligand_mlp_for(self, source: str | None = None) -> MLP:
        return self.ligand_mlp

    def scale_descriptors(self, ligand_desc: torch.Tensor, source: str | None = None) -> torch.Tensor:
        return (ligand_desc - self.descriptor_mean_for(source)) / self.descriptor_std_for(source)

    def fuse_cdt(self, z_l, z_b, z_s, m_l, m_b) -> torch.Tensor:
        return z_s + m_l * z_l + m_b * z_b

    def forward(self, electrophile_pooled, organoboron_pooled, ligand_pooled, base_pooled, solvent_pooled,
                m_l, m_b) -> tuple[torch.Tensor, torch.Tensor]:
        z_e = self.electrophile_mlp(electrophile_pooled)
        z_o = self.organoboron_mlp(organoboron_pooled)
        z_l = self.ligand_mlp(ligand_pooled)
        z_b = self.base_mlp(base_pooled)
        z_s = self.solvent_mlp(solvent_pooled)

        z_rxn = torch.cat([z_e, z_o, (z_e - z_o).abs(), z_e * z_o], dim=-1)
        rxn = self.reactant_mlp(z_rxn)
        m_l = m_l.reshape(-1, 1)
        m_b = m_b.reshape(-1, 1)
        cdt = self.fuse_cdt(z_l, z_b, z_s, m_l, m_b)

        head_in = torch.cat([rxn, cdt, (rxn - cdt).abs(), rxn * cdt], dim=-1)
        yield_pred = self.yield_regressor(head_in).squeeze(-1)
        return yield_pred, z_l

    def forward_ligand_descriptors(self, ligand_pooled: torch.Tensor, source: str | None = None) -> torch.Tensor:
        """Predict the source's descriptor targets (z-scored) from a ligand-only batch of the corpus."""
        return self.descriptor_head_for(source)(self.ligand_mlp_for(source)(ligand_pooled))

    def trainable_checkpoint(self) -> dict:
        ckpt = {
            "qm_sources": list(self.qm_sources),
            "electrophile_mlp": self.electrophile_mlp.state_dict(),
            "organoboron_mlp": self.organoboron_mlp.state_dict(),
            "ligand_mlp": self.ligand_mlp.state_dict(),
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
            raise ValueError(f"Checkpoint qm_sources={ckpt_sources!r} do not match model {self.qm_sources!r}")
        self.electrophile_mlp.load_state_dict(ckpt["electrophile_mlp"])
        self.organoboron_mlp.load_state_dict(ckpt["organoboron_mlp"])
        self.ligand_mlp.load_state_dict(ckpt["ligand_mlp"])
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


def _shared_embedding_table(cache: dict[str, torch.Tensor], device: torch.device) -> tuple[torch.Tensor, dict[str, int]]:
    """One device-resident copy of the encoder cache, shared by every loader."""
    store = _shared_embedding_table.store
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
    return torch.tensor([index[cache_key(smi)] for smi in smiles], dtype=torch.long, device=device)


class _ShuffleLoader:
    """Yield batches in DataLoader shuffle order without per-sample collation.

    ``shuffle=True`` follows ``DataLoader(..., shuffle=True)``. Each epoch draws one unused ``int64`` from the seeded
    generator, then uses one ``randperm``. PyTorch also draws and discards a second ``randperm`` when an iterator is
    fully exhausted. Keep that draw lazy so partially consumed descriptor-corpus iterators leave the generator in the
    same state as ``DataLoader``.
    """

    def __init__(self, n: int, batch_size: int, shuffle: bool, seed: int, fetch, device: torch.device):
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


def make_loader(dataset, cache, batch_size: int, shuffle: bool, seed: int, *, qm: bool = False,
                device: torch.device):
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
        for name in ("m_l", "m_b")
    ), dim=0)
    labels = torch.tensor([value / YIELD_SCALE for value in dataset.yields], dtype=torch.float32, device=device)

    def fetch(rows: torch.Tensor):
        # Gather all five components together; component-first layout keeps each MLP input contiguous.
        embeddings = table[role_ids[:, rows]]
        return embeddings.unbind(dim=0) + masks[:, rows].unbind(dim=0) + (labels[rows],)

    return _ShuffleLoader(len(dataset), batch_size, shuffle, seed, fetch, table.device)


def qm_batch_size_for_yield_epoch(n_qm: int, n_yield_steps: int) -> int:
    """Smallest corpus batch size that covers every corpus ligand in one yield epoch."""
    if n_qm <= 0:
        raise ValueError("n_qm must be positive")
    if n_yield_steps <= 0:
        raise ValueError("n_yield_steps must be positive")
    return max(1, (n_qm + n_yield_steps - 1) // n_yield_steps)


def run_epoch(model, loader, device, optimizer=None):
    """One pass of the yield loss: a training epoch with ``optimizer``, else an evaluation (eval mode, no gradient).

    Returns (MSE and MAE in yield percentage points, MSE of yield / 100)."""
    train_mode = optimizer is not None
    model.train(train_mode)
    sae_01 = torch.zeros((), device=device)
    sse_01 = torch.zeros((), device=device)
    n_samples = 0
    for batch in loader:
        inputs, labels = batch[:-1], batch[-1]
        if train_mode:
            preds, _ = model(*inputs)
            loss = nn.functional.mse_loss(preds, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            preds = preds.detach()
        else:
            with torch.no_grad():
                preds, _ = model(*inputs)
        diff = preds - labels
        sse_01 = sse_01 + diff.square().sum()
        sae_01 = sae_01 + diff.abs().sum()
        n_samples += labels.size(0)
    sse, sae = torch.stack([sse_01, sae_01]).tolist()
    return sse * (YIELD_SCALE * YIELD_SCALE) / n_samples, sae * YIELD_SCALE / n_samples, sse / n_samples


def save_checkpoint(path: Path, model: ReactionConditionModel, epoch: int, val_mse: float, run_meta: dict | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"epoch": epoch, "val_mse": val_mse, "run_meta": run_meta or {}, **model.trainable_checkpoint()}
    # Exclusive creation protects existing checkpoints, including concurrent writers.
    with path.open("xb") as handle:
        torch.save(payload, handle)


def load_checkpoint(path: Path, model: ReactionConditionModel, device: torch.device) -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_trainable_checkpoint(ckpt)
    return ckpt


def train_with_best_checkpoint(model, train_loader, val_loader, device, optimizer, epochs, ckpt_path, run_meta=None,
                               save: bool = True) -> float:
    """Yield loss only (single-task model). Restores the epoch with
    the lowest validation MSE and returns that MSE."""
    best_val_mse = float("inf")
    best_epoch = 0
    best_state = None
    history = []
    for epoch in range(1, epochs + 1):
        train_mse, train_mae, train_y = run_epoch(model, train_loader, device, optimizer)
        val_mse, val_mae, val_y = run_epoch(model, val_loader, device)
        improved = val_mse < best_val_mse
        if improved:
            best_val_mse = val_mse
            best_epoch = epoch
            if best_state is None:
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                for key, value in model.state_dict().items():
                    best_state[key].copy_(value)
        history.append({"epoch": epoch, "train_mse": train_mse, "validation_mse": val_mse})
        marker = "  <- best" if improved else ""
        # 'qm nan' / 'qm n/a': no descriptor loss here; the field keeps the line format of the archived run logs.
        print(
            f"epoch [{epoch}] done | "
            f"train MSE {train_mse:.4f} MAE {train_mae:.4f} "
            f"yield {train_y:.4f} qm nan | "
            f"val MSE {val_mse:.4f} MAE {val_mae:.4f} "
            f"yield {val_y:.4f} qm n/a{marker}",
            flush=True,
        )
    if best_state is None:
        raise RuntimeError("Training produced no selected checkpoint")
    model.load_state_dict(best_state)
    if run_meta is not None:
        run_meta.update(selected_epoch=best_epoch, maximum_epochs=epochs, training_history=history)
    if save:
        save_checkpoint(ckpt_path, model, best_epoch, best_val_mse, run_meta=run_meta)
    return best_val_mse


def _descriptor_losses(model: ReactionConditionModel, source: str, qm_batch) -> torch.Tensor:
    """Per-descriptor MSE of the source's head on a ligand-only corpus batch (z-scored targets)."""
    ligand, raw_target = qm_batch[0], qm_batch[1]
    prediction = model.forward_ligand_descriptors(ligand, source=source)
    target = model.scale_descriptors(raw_target, source=source)
    mask = torch.isfinite(target)
    error = torch.where(mask, prediction - target, torch.zeros_like(prediction)).square()
    return error.sum(dim=0) / mask.sum(dim=0).clamp(min=1)


def _concerted_loss(model, yield_batch, qm_batches, lambda_qm, descriptor_weights):
    """MSE(yield / 100) + lambda_qm * L_qm on one batch, with L_qm the mean of the per-descriptor MSEs.

    The mean is computed as (w · losses) / sum(w) with w = 1/n for every descriptor; this exact arithmetic is what the
    paper runs used, so it is kept for bit-identical results. Returns (loss, yield prediction, labels, L_qm per source,
    detached plain mean of the per-descriptor MSEs per source, for the log).
    """
    prediction, _ = model(*yield_batch[:-1])
    labels = yield_batch[-1]
    total = nn.functional.mse_loss(prediction, labels)
    per_source, desc_mse = {}, {}
    for source, qm_batch in qm_batches.items():
        losses = _descriptor_losses(model, source, qm_batch)
        weights = descriptor_weights[source]
        per_source[source] = (weights * losses).sum() / weights.sum()
        desc_mse[source] = losses.detach().mean()
        total = total + lambda_qm[source] * per_source[source]
    return total, prediction, labels, per_source, desc_mse


def _next_cycling(iterator, loader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


@torch.no_grad()
def full_corpus_descriptor_mse(model, qm_loaders) -> dict[str, float]:
    """Eval-mode L_qm on each whole corpus. Rows are fetched in order, so no loader shuffle RNG is consumed."""
    was_training = model.training
    model.train(False)
    metrics = {}
    for source, loader in qm_loaders.items():
        batch = loader.fetch(torch.arange(loader.n, device=loader.device))
        metrics[source] = float(_descriptor_losses(model, source, batch).mean())
    model.train(was_training)
    return metrics


def _format_descriptor_mse(metrics: dict[str, float]) -> str:
    return " | ".join(f"{'mono' if source == MONO_QM_SOURCE else source} desc MSE {value:.4f}"
                      for source, value in metrics.items())


def _clone_state_dict(state):
    """Copy a state dict tensor by tensor."""
    if torch.is_tensor(state):
        return state.detach().clone()
    if isinstance(state, dict):
        return {key: _clone_state_dict(value) for key, value in state.items()}
    return state


def train_concerted(model, train_loader, val_loader, device, optimizer, ckpt_path, run_meta, lambda_qm, qm_loaders,
                    save) -> float:
    """Concerted route: every yield batch is paired with the next corpus batch (the corpus loader restarts when it runs
    out) and the step minimizes MSE(yield / 100) + lambda_qm * L_qm. After each epoch the validation yield MSE is
    computed; the epoch with the lowest one (strict improvement) is restored at the end. Returns that MSE."""
    descriptor_weights = {source: torch.full((n_descriptors(source),), 1.0 / n_descriptors(source), device=device)
                          for source in lambda_qm}
    best_mse, best_epoch, best_state = float("inf"), 0, None
    history = []
    for epoch in range(1, EPOCHS + 1):
        epoch_started = time.perf_counter()
        qm_iterators = {source: iter(loader) for source, loader in qm_loaders.items()}
        model.train(True)
        sse = torch.zeros((), device=device)
        sae = torch.zeros((), device=device)
        qm_total = torch.zeros((), device=device)
        bad_loss = torch.zeros((), dtype=torch.bool, device=device)
        n_samples = n_qm_steps = 0
        desc_mse_sums = {}
        for batch in train_loader:
            qm_batches = {}
            for source in lambda_qm:
                qm_batches[source], qm_iterators[source] = _next_cycling(qm_iterators[source], qm_loaders[source])
            loss, prediction, labels, per_source, desc_mse = _concerted_loss(model, batch, qm_batches, lambda_qm,
                                                                             descriptor_weights)
            bad_loss |= ~torch.isfinite(loss.detach())
            for source, value in desc_mse.items():   # summed on device; one synchronization at epoch end
                desc_mse_sums[source] = desc_mse_sums.get(source, 0) + value
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            diff = prediction.detach() - labels
            sse += diff.square().sum()
            sae += diff.abs().sum()
            n_samples += labels.numel()
            if per_source:
                qm_total += torch.stack([value.detach() for value in per_source.values()]).sum()   # L_qm, summed over sources
                n_qm_steps += 1
        sse_value = float(sse)
        sae_value = float(sae)
        qm_value = float(qm_total)
        if bool(bad_loss):
            raise RuntimeError("Non-finite training loss")
        desc_train = {source: float(value) / n_qm_steps for source, value in desc_mse_sums.items()}
        desc_eval = full_corpus_descriptor_mse(model, qm_loaders)
        val_mse, val_mae, _val_y = run_epoch(model, val_loader, device)
        if not np.isfinite(val_mse):
            raise RuntimeError("Non-finite validation loss")
        improved = val_mse < best_mse
        if improved:
            best_mse, best_epoch = val_mse, epoch
            best_state = _clone_state_dict(model.state_dict())
        train_mse = sse_value * YIELD_SCALE**2 / n_samples
        history.append({"epoch": epoch, "train_mse": train_mse, "validation_mse": val_mse,
                        "train_desc_mse": desc_train, "full_corpus_desc_mse": desc_eval})
        elapsed = time.perf_counter() - epoch_started
        # 'qm_sum' = L_qm summed over sources. The aggregate scripts parse this line up to 'val MSE'.
        print(f"joint epoch [{epoch}] | train MSE {train_mse:.4f} "
              f"MAE {sae_value * YIELD_SCALE / n_samples:.4f} "
              f"qm_sum {qm_value / n_qm_steps if n_qm_steps else 0:.4f} | "
              f"val MSE {val_mse:.4f} MAE {val_mae:.4f} | {elapsed:.1f}s"
              + ("  <- best" if improved else ""), flush=True)
        print(f"  aux train batches | {_format_descriptor_mse(desc_train)}", flush=True)
        print(f"  aux eval full corpus | {_format_descriptor_mse(desc_eval)}", flush=True)
    if best_state is None:
        raise RuntimeError("Training produced no selected checkpoint")
    model.load_state_dict(best_state)
    run_meta.update(selected_epoch=best_epoch, maximum_epochs=EPOCHS, training_history=history)
    if save:
        save_checkpoint(ckpt_path, model, best_epoch, best_mse, run_meta=run_meta)
    return best_mse


@torch.inference_mode()
def collect_predictions(model, loader):
    model.train(False)
    preds_all = []
    labels_all = []
    for batch in loader:
        preds, _ = model(*batch[:-1])
        preds_all.append(preds)
        labels_all.append(batch[-1])
    return torch.cat(preds_all), torch.cat(labels_all)


def _print_subset_metrics(label: str, preds_100: torch.Tensor, labels_100: torch.Tensor, idx: torch.Tensor, *,
                          indent: str = "") -> dict[str, float] | None:
    n = int(idx.numel())
    if n == 0:
        print(f"{indent}{label} n={n:4d}")
        return None
    m = regression_metrics(preds_100[idx], labels_100[idx])
    print(f"{indent}{label} n={n:4d}  R2 {m['r2']:.4f} | RMSE {m['rmse']:.4f} | MAE {m['mae']:.4f}")
    return m


def evaluate_test(model, test_loader, test_set, device, ckpt_path: Path,
                  load_ckpt: bool = True) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """Test metrics of the restored model (overall and per ligand); the only use of the test rows."""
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
        ligand_mask = torch.tensor([n == name for n in ligand_names], device=preds_100.device)
        idx = ligand_mask.nonzero(as_tuple=False).squeeze(-1)
        ligand_metrics = _print_subset_metrics(f"{name:14s}", preds_100, labels_100, idx, indent="  ")
        if ligand_metrics is not None:
            by_ligand[name] = ligand_metrics

    metrics["by_ligand"] = by_ligand
    return metrics, labels_100, preds_100


SHUFFLE_QM_SEED_BASE = 90_000


def _shuffled_descriptor_values(values: np.ndarray, *, source: str, seed: int, index: int) -> np.ndarray:
    """Shuffled-target control: permute the ligand -> descriptor rows of the corpus.

    The descriptor matrix is reused unchanged, so every column keeps its distribution and the columns keep their
    mutual correlations; the z-score statistics (fitted before the permutation) are untouched, so the descriptor loss
    starts at the same scale as with matched targets. Only the correspondence between a ligand and its own descriptor
    values is removed. The permutation is drawn once per (run seed, source) from its own generator, so it is fixed for
    the whole run and does not consume the torch/numpy streams used for initialization and shuffling.
    """
    rng = np.random.default_rng(SHUFFLE_QM_SEED_BASE + seed * 97 + index)
    perm = rng.permutation(len(values))
    moved = int((perm != np.arange(len(values))).sum())
    print(f"shuffled descriptor targets | {source}: {len(values):,} rows permuted ({moved:,} moved) | "
          "descriptor columns, z-score statistics and initial loss scale unchanged", flush=True)
    return values[perm]


def _print_seed_metric_line(label: str, metrics: dict[str, float] | None) -> None:
    if metrics is None:
        print(f"  {label}: n/a")
        return
    print(f"  {label}  R2 {metrics['r2']:.4f} | RMSE {metrics['rmse']:.4f} | MAE {metrics['mae']:.4f}", flush=True)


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


def _ligand_metric_rows(results: list[dict]) -> dict[str, list[dict[str, float]]]:
    by_name: dict[str, list[dict[str, float]]] = {}
    for row in results:
        for name, metrics in ((row.get("yield") or {}).get("by_ligand") or {}).items():
            by_name.setdefault(name, []).append(metrics)
    return by_name


def _print_split_performance(split: str, results: list[dict]) -> None:
    print(f"{split}", flush=True)
    _print_mean_std_line("  test yield", [row["yield"] for row in results])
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


def _write_yield_summary_csv(lambda_qm: float, all_split_results: list[tuple[str, list[dict]]], *, save: int) -> None:
    log_path = _LOG_STATE.get("path")
    if not _saves_summary(save) or log_path is None or not all_split_results:
        return
    csv_path = Path(log_path).with_suffix(".csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["lambda_qm", "test", "R2", "RMSE", "MAE"])
        for split, results in all_split_results:
            rows = [row["yield"] for row in results]
            if any(row is None for row in rows):
                r2, rmse, mae = "n/a", "n/a", "n/a"
            else:
                r2 = _format_mean_std([row["r2"] for row in rows])
                rmse = _format_mean_std([row["rmse"] for row in rows])
                mae = _format_mean_std([row["mae"] for row in rows])
            writer.writerow([f"{lambda_qm:g}", split, r2, rmse, mae])
    print(f"summary csv: {csv_path}", flush=True)


def _release_embedding_cache(cache: dict[str, torch.Tensor]) -> None:
    cache_id = id(cache)
    _shared_embedding_table.store = {key: value for key, value in _shared_embedding_table.store.items()
                                     if key[0] != cache_id}
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _loss_formula(args) -> str:
    if args.lambda_qm <= 0:
        return "yield MSE"
    return (f"MSE(yield/100) + {args.lambda_qm:g} * L_qm (mean over the {n_descriptors(MONO_QM_SOURCE)} "
            "z-scored Kraken descriptor MSEs)")


def _run_splits(args, splits, device, env, tokenizer) -> list[tuple[str, list[dict]]]:
    """Build the descriptor corpus and the encoder cache once, then train and test every (split, seed)."""
    seeds = list(REPEAT_SEEDS)
    qm_sources = TABLE_QM_SOURCES
    if n_descriptors(MONO_QM_SOURCE) == 0:
        raise RuntimeError("No descriptor targets selected (set_descriptor_targets)")
    lam_label = f"{args.lambda_qm:g}"
    print(
        f"split: {', '.join(splits)} | device: {device} | seeds: {', '.join(str(s) for s in seeds)} | "
        f"lambda_qm: {lam_label} | qm: {' + '.join(qm_sources)}"
    )
    print("versions | " + " | ".join(f"{k} {v}" for k, v in env.items()), flush=True)
    print(
        f"no input PCA | component MLP {D_MODEL}->128->{D_COND} (e,o,l,b,s; one ligand MLP) | "
        f"reactant MLP {D_COND * 4}->128->{D_RXN} | yield {D_YIELD_IN}->128->1 | cdt = z_s + m_l z_l + m_b z_b | "
        f"descriptor head {D_COND}->{n_descriptors(MONO_QM_SOURCE)} (Kraken) | loss = {_loss_formula(args)}",
        flush=True,
    )

    for split in splits:
        ensure_lolo_splits(split, seeds)
    unique_smiles: set[str] = set()
    yield_frames: list[pd.DataFrame] = []
    for split in splits:
        train_df, val_df, test_df = load_prepared_role_split(split, seeds[0])
        yield_frames.extend((train_df, val_df, test_df))
        for seed in seeds[1:]:
            yield_frames.extend(load_prepared_role_split(split, seed))
        unique_smiles.update(unique_smiles_from_datasets(
            PereraRoleDataset(train_df), PereraRoleDataset(val_df), PereraRoleDataset(test_df)))
    qm_corpora: dict[str, dict] = {}
    for src in qm_sources:
        smiles, raw_values = external_qm_ligand_matrix(src)
        unique_smiles.update(smiles)
        mean, std, n_fit = external_descriptor_statistics(raw_values, source=src)
        n_bis = sum(is_bidentate_ligand(smi) for smi in smiles)   # reported only
        qm_corpora[src] = {"smiles": smiles, "values": raw_values, "mean": mean, "std": std, "n": n_fit}
        print(f"{qm_table_label(src)}: {len(smiles):,} non-Perera ligands ({len(smiles) - n_bis:,} with one P / "
              f"{n_bis:,} with two P) x {raw_values.shape[1]} descriptor targets | z-score fitted on {n_fit:,} "
              "ligands (ddof=0, constant std->1)", flush=True)
    ligand_smiles, ligand_keys = yield_split_ligand_keys(yield_frames)
    assert_auxiliary_excludes_yield_ligands(qm_corpora, ligand_smiles, ligand_keys)
    print(f"corpus exclusion: {len(ligand_smiles)} yield-split ligands and {len(ligand_keys)} InChIKey-14 values "
          "are absent from the descriptor corpus", flush=True)
    descriptor_stats = {src: (bundle["mean"], bundle["std"]) for src, bundle in qm_corpora.items()}
    encoder_model = ReactionConditionModel(dropout=DROPOUT, descriptor_stats=descriptor_stats, qm_sources=qm_sources,
                                           load_encoder=True).to(device)
    cache = _cached_encoder_embeddings(encoder_model.encoder, tokenizer, sorted(unique_smiles), device,
                                       batch_size=BATCH_SIZE)
    frozen_encoder_params = sum(p.numel() for p in encoder_model.encoder.parameters())
    encoder_model.release_encoder()
    del encoder_model

    print(f"===== lambda_qm {lam_label} | loss = {_loss_formula(args)} =====", flush=True)
    all_split_results: list[tuple[str, list[dict]]] = []
    for split in splits:
        print(f"===== split {split} | lambda_qm {lam_label} =====", flush=True)
        results = []
        for seed in seeds:
            print(f"===== split {split} | lambda_qm {lam_label} | seed {seed} =====", flush=True)
            train_df, val_df, test_df = load_prepared_role_split(split, seed)
            results.append(run_one_seed(
                args, seed, split, device=device, env=env, cache=cache, train_df=train_df, val_df=val_df,
                test_df=test_df, qm_sources=qm_sources, qm_corpora=qm_corpora,
                frozen_encoder_params=frozen_encoder_params,
            ))
        all_split_results.append((split, results))
        print(f"===== {split} | lambda_qm {lam_label} per-seed summary =====", flush=True)
        for seed, row in zip(seeds, results):
            print(f"seed {seed}")
            _print_seed_metric_line("test yield", row["yield"])
        print(f"===== {split} | lambda_qm {lam_label} mean ± std over {len(seeds)} seeds =====", flush=True)
        _print_mean_std_line("test yield", [row["yield"] for row in results])
    if len(all_split_results) > 1:
        print(f"===== Mono-LOLO | lambda_qm {lam_label} all splits yield summary ({len(seeds)} seeds, mean ± std) =====",
              flush=True)
        for split, results in all_split_results:
            _print_split_performance(split, results)
    _release_embedding_cache(cache)
    return all_split_results


def _new_model(device, qm_sources, qm_corpora):
    stats = {source: (bundle["mean"], bundle["std"]) for source, bundle in qm_corpora.items()}
    return ReactionConditionModel(dropout=DROPOUT, descriptor_stats=stats, qm_sources=qm_sources,
                                  load_encoder=False).to(device)


def _research_identity(split, seed):
    folder = prepared_split_dir(split, seed)
    files = [folder / name for name in ("train.csv", "validation.csv", "test.csv")]
    files.extend(table.csv for table in QM_TABLES.values())
    return {
        "file_sha256": {**{name: hashlib.sha256(content).hexdigest() for name, content in _IMPORTED_SOURCE_BYTES.items()},
                        **{str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in files if path.is_file()}},
        "encoder": ENCODER_NAME, "encoder_revision": ENCODER_REVISION,
        "pooling": "masked_mean_v1", "yield_scale": YIELD_SCALE,
        "learning_rate": LR, "weight_decay": WEIGHT_DECAY,
        "dropout": DROPOUT, "batch_size": BATCH_SIZE,
        "maximum_epochs": EPOCHS,
        "seed_policy": "fixed train/validation partitions; seeded initialization and training shuffle",
    }


def run_one_seed(args, seed, split, *, device, env, cache, train_df, val_df, test_df, qm_sources, qm_corpora,
                 frozen_encoder_params):
    """Train one model on (split, seed), restore the best validation epoch, and evaluate the test rows once."""
    seed_everything(seed)
    descriptor_names = {source: selected_descriptor_names(source) for source in qm_sources}
    val_set = PereraRoleDataset(val_df)
    test_set = PereraRoleDataset(test_df)
    train_set = PereraRoleDataset(train_df)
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
    print(f"seed {seed} | train size: {len(train_set)} | val size: {len(val_set)} | test size: {len(test_set)}")
    test_loader = make_loader(test_set, cache, BATCH_SIZE, False, seed=seed, device=device)
    if args.eval_only:
        metrics, _true_yield, _predicted_yield = evaluate_test(model, test_loader, test_set, device, ckpt_path,
                                                               load_ckpt=True)
        return {"yield": metrics}

    val_loader = make_loader(val_set, cache, BATCH_SIZE, False, seed=seed, device=device)
    train_loader = make_loader(train_set, cache, BATCH_SIZE, True, seed=seed, device=device)
    lambda_qm = {source: args.lambda_qm for source in qm_sources if args.lambda_qm > 0}
    if args.descriptor_pass_at_zero:
        # Concerted training path with lambda_qm = 0 (zero-weight auxiliary-batch diagnostic control): every yield batch is still paired with a corpus
        # batch that passes through the ligand MLP (drawing its dropout masks), but the descriptor loss has weight 0,
        # so it contributes no gradient. Off by default; the single-task model trains on the yield batches alone.
        lambda_qm = {source: 0.0 for source in qm_sources}
        print("descriptor batches pass through the ligand MLP with lambda_qm = 0 (concerted training path)", flush=True)
    qm_loaders = {}
    qm_batch_sizes = {}
    if lambda_qm:
        # Corpus batches are sized so that one yield epoch covers the whole corpus.
        for index, source in enumerate(qm_sources):
            bundle = qm_corpora[source]
            qm_values = bundle["values"]
            if args.shuffle_qm_targets:
                qm_values = _shuffled_descriptor_values(qm_values, source=source, seed=seed, index=index)
            qm_set = QmLigandDataset(list(bundle["smiles"]), qm_values, n_desc=n_descriptors(source))
            qm_batch_sizes[source] = qm_batch_size_for_yield_epoch(len(qm_set), len(train_loader))
            qm_loaders[source] = make_loader(qm_set, cache, qm_batch_sizes[source], True, seed=seed + index + 1,
                                             qm=True, device=device)
            print(f"QM {source}: {len(qm_set):,} ligands | {n_descriptors(source)} descriptors | "
                  f"batch {qm_batch_sizes[source]}", flush=True)
        print(f"concerted training: all {len(train_set)} train rows; validation ({len(val_set)} rows) for checkpoint "
              "selection", flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY)
    run_meta = {
        "method": "concerted" if lambda_qm else "yield_only",
        "reproducibility": _research_identity(split, seed),
        "seed": seed,
        "split": split,
        "device": str(device),
        "environment": env,
        "lambda_qm": args.lambda_qm,
        "qm_sources": list(qm_sources),
        "qm_batch_size": qm_batch_sizes,
        "qm_training_ligands": {source: len(qm_corpora[source]["smiles"]) for source in qm_sources},
        "descriptor_scaler": "z-score fitted on the descriptor corpus (non-Perera Kraken ligands)",
        "descriptor_names": descriptor_names,
        "validation_rows": len(val_set),
        "model_training_rows": len(train_set),
        "trainable_parameter_count": sum(p.numel() for p in trainable),
        "frozen_encoder_parameter_count": frozen_encoder_params,
        "command": list(ORIGINAL_ARGV),
        "checkpoint_criterion": "minimum validation MSE in yield percentage points; strict improvement",
        "initialization_seed": seed,
        "training_dropout_seed": seed + 20_000,
    }
    if args.shuffle_qm_targets:
        run_meta["qm_target_shuffle"] = {
            "control": "shuffled targets: ligand -> descriptor rows permuted within the corpus",
            "permutation_seed": f"{SHUFFLE_QM_SEED_BASE} + 97 * seed + source index",
            "fixed_for_run": True,
        }
    print(f"trainable params: {sum(p.numel() for p in trainable):,} | "
          f"frozen encoder params: {frozen_encoder_params:,}", flush=True)
    # Reset the RNGs after model initialization: dropout and training draws start from seed + 20000.
    seed_everything(seed + 20_000)
    training_start = time.perf_counter()
    if lambda_qm:
        best_val_mse = train_concerted(model, train_loader, val_loader, device, optimizer, ckpt_path, run_meta,
                                       lambda_qm, qm_loaders, _saves_checkpoint(args.save))
    else:
        best_val_mse = train_with_best_checkpoint(model, train_loader, val_loader, device, optimizer, EPOCHS,
                                                  ckpt_path, run_meta=run_meta, save=_saves_checkpoint(args.save))
    run_meta["training_seconds"] = time.perf_counter() - training_start
    print(f"best val MSE: {best_val_mse:.4f}", flush=True)
    yield_metrics, true_yield, predicted_yield = evaluate_test(model, test_loader, test_set, device, ckpt_path,
                                                               load_ckpt=False)
    if RUNTIME.save_predictions:
        out = Path(RUNTIME.save_predictions) / f"{split}_s{seed}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"true": true_yield.detach().cpu().double().numpy(),      # yield %, test.csv row order
                  "pred": predicted_yield.detach().cpu().double().numpy(),
                  "ligand": np.array([ligand_display_name(smi) for smi in test_set.ligands])}
        with out.open("xb") as handle:          # never overwrite
            np.savez(handle, **arrays)
    return {"yield": yield_metrics}


def default_ckpt_path(args, seed: int, split: str) -> Path:
    """checkpoints/<model>/<run name>_<split>_s<seed>_lam<lambda_qm>[_shufqm]_<digest>.pt; the digest covers the code,
    the data files and the settings."""
    identity_parts = [
        "mono_lolo_kraken_v1",
        "descriptors=" + ",".join(selected_descriptor_names(MONO_QM_SOURCE)),
        f"lr={LR:g}", f"dropout={DROPOUT:g}",
        json.dumps(_research_identity(split, seed), sort_keys=True),
        str(EPOCHS),
        str(BATCH_SIZE),
        RUNTIME.device,
    ]
    control_tag = ""
    if args.shuffle_qm_targets:
        identity_parts.append(f"shuffle_qm_targets:{SHUFFLE_QM_SEED_BASE}")
        control_tag = "_shufqm"
    digest = hashlib.sha256("\x1e".join(identity_parts).encode("utf-8")).hexdigest()[:8]
    slug = split.strip("/").replace("/", "_")
    return CHECKPOINT_DIR / f"{RUN_NAME}_{slug}_s{seed}_lam{_ckpt_num(args.lambda_qm)}{control_tag}_{digest}.pt"


def _attach_run_log(args) -> Path:
    split = args.split.strip("/").replace("/", "_")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = LOG_DIR / (f"{RUN_NAME}_{split}_lam{_ckpt_num(args.lambda_qm)}"
                      f"_s{'-'.join(str(seed) for seed in REPEAT_SEEDS)}_{stamp}.log")
    _LOG_STATE["path"] = path
    if _saves_log(args.save):
        LOG_DIR.mkdir(parents=True, exist_ok=True)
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


def _parse_options(argv):
    """All options of this module; train_mono_lolo.py builds this argv. No abbreviations ("--save 0" must not be read
    as --save-predictions)."""
    parser = argparse.ArgumentParser(prog="model_mono_lolo.py (through codes/train_mono_lolo.py)", allow_abbrev=False)
    parser.add_argument("split", help=f"{MONO_LOLO_ALL} or one of {', '.join(MONO_LOLO_SPLITS)}; reads "
                                      "data/splits/<split>/seed<seed>/{train,validation,test}.csv")
    parser.add_argument("--lambda-qm", type=float, required=True,
                        help="Weight of the descriptor loss L_qm; 0 = yield loss only")
    parser.add_argument("--shuffle-qm-targets", action="store_true",
                        help="Shuffled-target control: permute the ligand -> descriptor rows of the corpus once per run")
    parser.add_argument("--descriptor-pass-at-zero", action="store_true",
                        help="With --lambda-qm 0: train on the concerted path, the corpus batches passing through the ligand MLP "
                             "with weight 0 (ESI Section S7). Off by default")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate the saved checkpoint of each run on the test set")
    parser.add_argument("--save", type=int, choices=(0, 1, 2), default=2,
                        help="0: nothing; 1: run log; 2: run log, summary CSV and the best checkpoint (default)")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help=f"Training epochs (default {EPOCHS})")
    parser.add_argument("--lr", type=float, default=LR, help=f"AdamW learning rate (default {LR:g})")
    parser.add_argument("--dropout", type=float, default=DROPOUT, help=f"Dropout (default {DROPOUT:g})")
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps", help="Training device (default mps)")
    parser.add_argument("--threads", type=int, default=1, help="torch CPU threads per process (default 1)")
    parser.add_argument("--seeds", default=",".join(str(s) for s in REPEAT_SEEDS), help="Comma-separated seeds")
    parser.add_argument("--save-predictions", default="",
                        help="Directory for <split>_s<seed>.npz test true/pred of the restored model")
    options = parser.parse_args(argv)
    options.seeds = tuple(int(value) for value in options.seeds.split(","))
    if options.lambda_qm < 0:
        raise ValueError("--lambda-qm must be non-negative")
    if options.descriptor_pass_at_zero and options.lambda_qm != 0:
        raise ValueError("--descriptor-pass-at-zero needs --lambda-qm 0")
    if options.epochs < 1:
        raise ValueError("--epochs must be positive")
    if not (options.lr > 0 and 0 <= options.dropout < 1):
        raise ValueError("--lr must be positive and --dropout in [0, 1)")
    if options.threads < 1:
        raise ValueError("--threads must be positive")
    resolve_splits(options.split)
    return options


ORIGINAL_ARGV = tuple(sys.argv)
# Capture imported source bytes once: later edits cannot relabel a live run. The training scripts add their own files.
_IMPORTED_SOURCE_BYTES = {str(path.relative_to(ROOT)): path.read_bytes() for path in (Path(__file__),)}
RUNTIME = _parse_options(sys.argv[1:])
EPOCHS = RUNTIME.epochs
LR = RUNTIME.lr
DROPOUT = RUNTIME.dropout
REPEAT_SEEDS = RUNTIME.seeds


def main() -> None:
    args = RUNTIME
    log_path = _attach_run_log(args)
    try:
        splits = resolve_splits(args.split)
        device = get_device()
        env = environment_info()
        tokenizer = AutoTokenizer.from_pretrained(ENCODER_NAME, revision=ENCODER_REVISION, trust_remote_code=True)
        all_split_results = _run_splits(args, splits, device, env, tokenizer)
        _write_yield_summary_csv(args.lambda_qm, all_split_results, save=args.save)
    finally:
        if _LOG_STATE["file"] is not None:
            print(f"log written: {log_path}", flush=True)
        _detach_run_log()


if __name__ == "__main__":
    raise SystemExit("Run Mono-LOLO through codes/train_mono_lolo.py")
