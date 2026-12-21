"""Yield model of the Ahneman C-N coupling data (Ahneman et al., Science 2018; 15 aryl halides x 4 ligands x 3 bases x 24 additive
options, p-toluidine as the amine), leave one aryl halide out (ArylHalide_<name>, 15 folds). Network sizes, loss and training are
those of codes/models/model_mono_lolo.py. The one difference is the place of the descriptor task: it is learned
by the aryl halide MLP, because the aryl halide is the held-out molecule here. Run through codes/train_cn_coupling.py.

Network: frozen MoLFormer encoder (masked-mean 768-d embeddings, cached in data/encoder_cache/molformer_cn_coupling.pt)
-> component MLPs 768 -> 128 -> 64 for aryl halide, amine, ligand, base and additive
-> reactant MLP 256 -> 128 -> 64 (aryl halide and amine) and the conditions z_additive + z_ligand + z_base
-> yield regressor 256 -> 128 -> 1. The descriptor head is Linear(64, n) on the aryl halide MLP output, n = number of selected
DFT descriptors.

Loss: MSE(yield / 100) + lambda_qm * L_qm. L_qm is the mean over the n descriptors of the MSE between the head output and
the z-scored descriptor targets on a batch of the aryl halide corpus (Gao et al., data/aryl_halide/; the 15 aryl halides of the yield data
removed; z-score fitted on that corpus). lambda_qm = 0 is the single-task model. --shuffle-qm-targets permutes the aryl halide ->
descriptor rows of the corpus once per run (shuffled-target control).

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
CHECKPOINT_DIR = ROOT / "checkpoints"  # train_cn_coupling.py sets checkpoints/<model>/
LOG_DIR = ROOT / "logs"  # run log and summary csv; train_cn_coupling.py sets logs/<model>/cn_coupling/
RUN_NAME = "model"  # train_cn_coupling.py sets <model>_<descriptor set>
PREPARED_SPLIT_DIR = ROOT / "data" / "splits"
ENCODER_CACHE_PATH = ROOT / "data/encoder_cache/molformer_cn_coupling.pt"
COMPONENT_COLS = ("aryl_halide", "amine", "ligand", "base", "additive")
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
_TRANSFORMERS_MAJOR = int(transformers.__version__.split(".")[0])
ENCODER_REVISION = (
    "361063d0ad524ef77cf39b08469f6be770dc550f"
    if _TRANSFORMERS_MAJOR >= 5
    else "7b12d946c181a37f6012b9dc3b002275de070314"
)
DATA_CSV = ROOT / "data" / "ahneman_CN" / "ahneman_cn_canonicalized.csv"   # written by codes/data/prepare_data_cn_coupling.py
DESCRIPTOR_CSV = ROOT / "data" / "aryl_halide" / "aryl_halide_descriptors.csv"   # written by codes/data/prepare_data_cn_coupling.py
_ARYL_HALIDES = pd.read_csv(DATA_CSV).drop_duplicates("aryl_halide_name")
# The 15 aryl halides of the yield data: SMILES -> name (corpus exclusion and display names).
ARYL_HALIDE_NAMES = dict(zip(_ARYL_HALIDES["aryl_halide"], _ARYL_HALIDES["aryl_halide_name"]))
FOLDS = tuple(f"ArylHalide_{name}" for name in _ARYL_HALIDES["aryl_halide_name"])
ALL_FOLDS = "ArylHalide_All"

DESCRIPTOR_SOURCE = "aryl_halide"
# Every descriptor column (16 carbon_* + 21 global_*); train.py selects the targets from these by prefix (--qm-targets).
ALL_DESCRIPTORS = tuple(c for c in pd.read_csv(DESCRIPTOR_CSV, nrows=0).columns if c != "smiles")


@dataclass(frozen=True)
class QmTable:
    name: str
    csv: Path
    label: str
    descriptors: tuple[str, ...]  # the selected target columns, in table order

    @property
    def n_desc(self) -> int:
        return len(self.descriptors)


# The only descriptor source. Its targets are empty until set_descriptor_targets().
QM_TABLES = {
    DESCRIPTOR_SOURCE: QmTable(
        name=DESCRIPTOR_SOURCE,
        csv=DESCRIPTOR_CSV,
        label="aryl_halide/aryl_halide_descriptors.csv",
        descriptors=(),
    ),
}
TABLE_QM_SOURCES = (DESCRIPTOR_SOURCE,)


def set_descriptor_targets(names) -> None:
    """Use these columns (in this order) as the descriptor targets; the head gets one output per column."""
    global QM_TABLES
    names = tuple(names)
    unknown = sorted(set(names) - set(ALL_DESCRIPTORS))
    if not names or unknown:
        raise ValueError(f"Descriptor targets must be a nonempty subset of the table columns; unknown: {unknown}")
    QM_TABLES = {DESCRIPTOR_SOURCE: replace(QM_TABLES[DESCRIPTOR_SOURCE], descriptors=names)}
    read_descriptor_table.cache_clear()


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
    """ArylHalide_<name> runs that fold; ArylHalide_All runs all 15."""
    slug = split_slug(name)
    if slug == ALL_FOLDS:
        return list(FOLDS)
    if slug in FOLDS:
        return [slug]
    raise ValueError(f"Unknown split {name}; expected {ALL_FOLDS} or one of {', '.join(FOLDS)}")


def ensure_splits(split: str, seeds) -> None:
    """Stop if data/splits/<split>/seed<s>/ is missing (codes/data/prepare_data_cn_coupling.py writes the 15 folds for seeds 40-49)."""
    missing = [seed for seed in seeds if not (prepared_split_dir(split, seed) / "test.csv").is_file()]
    if missing:
        raise FileNotFoundError(f"{split}: no split files for seeds {missing}; codes/data/prepare_data_cn_coupling.py writes seeds 40-49")


def read_prepared_role_csv(path: Path) -> pd.DataFrame:
    """Load one prepared yield split without dropping rows. A missing yield or an empty file is an error."""
    if not path.is_file():
        raise FileNotFoundError(f"Prepared split CSV not found: {path}. Run codes/data/prepare_data_cn_coupling.py first.")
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


def aryl_halide_name(smiles: str) -> str:
    return ARYL_HALIDE_NAMES.get(cached_canonical_smiles(smiles) or smiles, smiles)


def _ckpt_num(value: float | int) -> str:
    if isinstance(value, bool):
        raise TypeError("boolean is not a checkpoint numeric tag")
    if isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
        return str(int(value))
    return f"{value:g}".replace("+", "")


def yield_aryl_halide_smiles() -> set[str]:
    return {cached_canonical_smiles(smi) or smi for smi in ARYL_HALIDE_NAMES}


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


def _require_columns(table: pd.DataFrame, names: list[str] | tuple[str, ...], label: str) -> None:
    missing = [c for c in names if c not in table.columns]
    if missing:
        raise ValueError(f"{label} missing columns: {missing}")


def selected_descriptor_columns(table: pd.DataFrame, source: str) -> list[str]:
    """The selected descriptor columns, used directly as descriptor targets."""
    names = selected_descriptor_names(source)
    _require_columns(table, names, qm_table_label(source))
    return names


@lru_cache(maxsize=2)
def read_descriptor_table(path: str) -> pd.DataFrame:
    if not Path(path).is_file():
        raise FileNotFoundError(f"descriptor table not found: {path}. Run codes/data/prepare_data_cn_coupling.py first.")
    table = pd.read_csv(path)
    table["smiles"] = table["smiles"].astype(str).str.strip()
    selected_descriptor_columns(table, DESCRIPTOR_SOURCE)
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


def external_descriptor_matrix(source: str = DESCRIPTOR_SOURCE) -> tuple[list[str], np.ndarray]:
    """The descriptor corpus: aryl halides that are not aryl halides of the yield data (by SMILES or InChIKey-14), complete in the
    selected columns, one per SMILES. Returns (SMILES, raw descriptor matrix)."""
    table = read_descriptor_table(str(qm_cfg(source).csv))
    desc_cols = selected_descriptor_columns(table, source)
    yield_smiles = yield_aryl_halide_smiles()
    yield_keys = {smiles_inchikey14(smi) for smi in yield_smiles}
    removed = table["smiles"].map(lambda smi: smi in yield_smiles or smiles_inchikey14(smi) in yield_keys)
    print(f"aryl halides of the yield data in {qm_table_label(source)} (removed from the descriptor corpus): {int(removed.sum())} | "
          + ", ".join(sorted(aryl_halide_name(smi) for smi in table.loc[removed, "smiles"])), flush=True)
    complete, n_dropped, n_duplicate = complete_unique_descriptor_rows(table.loc[~removed], desc_cols)
    values = complete.loc[:, desc_cols].to_numpy(dtype=np.float64, copy=True)
    if values.shape[0] < 2:
        raise ValueError(f"Need at least two complete external DFT rows to fit scaler, got {values.shape[0]}")
    print(
        f"external {source} descriptor corpus: {values.shape[0]:,} complete aryl halides "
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


def yield_split_aryl_halide_keys(frames: list[pd.DataFrame]) -> tuple[set[str], set[str]]:
    """Canonical SMILES and InChIKey-14 of the aryl halides in train, validation and test."""
    smiles = {to_canonical_smiles(raw) for frame in frames for raw in frame["aryl_halide"].tolist()}
    return smiles, {key for smi in smiles if (key := smiles_inchikey14(smi))}


def assert_corpus_excludes_yield_data(qm_corpora: dict[str, dict], smiles: set[str], keys: set[str]) -> None:
    """Refuse to train if a corpus molecule is an aryl halide of the yield data (by SMILES or InChIKey-14)."""
    for source, bundle in qm_corpora.items():
        shared = sorted(smi for smi in bundle["smiles"] if smi in smiles or smiles_inchikey14(smi) in keys)
        if shared:
            raise RuntimeError(f"{source} descriptor corpus contains aryl halides of the yield data: {shared[:8]}")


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


class YieldRoleDataset(Dataset):
    """Yield rows as canonical SMILES per component, and yield / 100."""

    def __init__(self, df: pd.DataFrame):
        self.yields = df["YIELD"].astype(float).tolist()
        self.aryl_halides = [to_canonical_smiles(x) for x in df["aryl_halide"]]
        self.amines = [to_canonical_smiles(x) for x in df["amine"]]
        self.ligands = [to_canonical_smiles(x) for x in df["ligand"]]
        self.bases = [to_canonical_smiles(x) for x in df["base"]]
        self.additives = [to_canonical_smiles(x) for x in df["additive"]]

    def __len__(self) -> int:
        return len(self.yields)

    def __getitem__(self, idx: int):
        return (self.aryl_halides[idx], self.amines[idx], self.ligands[idx], self.bases[idx], self.additives[idx],
                self.yields[idx] / YIELD_SCALE)


class QmDataset(Dataset):
    """Unique corpus SMILES paired with the selected raw descriptors."""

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


def unique_smiles_from_datasets(*datasets: YieldRoleDataset) -> list[str]:
    seen: set[str] = set()
    for dataset in datasets:
        for values in (dataset.aryl_halides, dataset.amines, dataset.ligands, dataset.bases, dataset.additives):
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
    """Frozen encoder + component MLPs + yield head + the descriptor head on the aryl halide MLP output."""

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
        self.aryl_halide_mlp = MLP(role_sizes, dropout=dropout, activate_last=True)
        self.amine_mlp = MLP(role_sizes, dropout=dropout, activate_last=True)
        self.ligand_mlp = MLP(role_sizes, dropout=dropout, activate_last=True)
        self.base_mlp = MLP(role_sizes, dropout=dropout, activate_last=True)
        self.additive_mlp = MLP(role_sizes, dropout=dropout, activate_last=True)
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

    def descriptor_mlp_for(self, source: str | None = None) -> MLP:
        """The component MLP that learns the descriptor task."""
        return self.aryl_halide_mlp

    def scale_descriptors(self, descriptors: torch.Tensor, source: str | None = None) -> torch.Tensor:
        return (descriptors - self.descriptor_mean_for(source)) / self.descriptor_std_for(source)

    def forward(self, aryl_halide_pooled, amine_pooled, ligand_pooled, base_pooled,
                additive_pooled) -> tuple[torch.Tensor, torch.Tensor]:
        """(yield / 100, aryl halide latent)."""
        z_x = self.aryl_halide_mlp(aryl_halide_pooled)
        z_n = self.amine_mlp(amine_pooled)
        z_l = self.ligand_mlp(ligand_pooled)
        z_b = self.base_mlp(base_pooled)
        z_a = self.additive_mlp(additive_pooled)

        z_rxn = torch.cat([z_x, z_n, (z_x - z_n).abs(), z_x * z_n], dim=-1)
        rxn = self.reactant_mlp(z_rxn)
        cdt = z_a + z_l + z_b

        head_in = torch.cat([rxn, cdt, (rxn - cdt).abs(), rxn * cdt], dim=-1)
        yield_pred = self.yield_regressor(head_in).squeeze(-1)
        return yield_pred, z_x

    def forward_descriptors(self, pooled: torch.Tensor, source: str | None = None) -> torch.Tensor:
        """Predict the source's descriptor targets (z-scored) for a batch of the corpus."""
        return self.descriptor_head_for(source)(self.descriptor_mlp_for(source)(pooled))

    def trainable_checkpoint(self) -> dict:
        ckpt = {
            "qm_sources": list(self.qm_sources),
            "aryl_halide_mlp": self.aryl_halide_mlp.state_dict(),
            "amine_mlp": self.amine_mlp.state_dict(),
            "ligand_mlp": self.ligand_mlp.state_dict(),
            "base_mlp": self.base_mlp.state_dict(),
            "additive_mlp": self.additive_mlp.state_dict(),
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
        self.aryl_halide_mlp.load_state_dict(ckpt["aryl_halide_mlp"])
        self.amine_mlp.load_state_dict(ckpt["amine_mlp"])
        self.ligand_mlp.load_state_dict(ckpt["ligand_mlp"])
        self.base_mlp.load_state_dict(ckpt["base_mlp"])
        self.additive_mlp.load_state_dict(ckpt["additive_mlp"])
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
        corpus_ids = _smiles_rows(dataset.smiles, index, table.device)
        descriptors = dataset.descriptors.to(device=device, dtype=torch.float32)

        def fetch(rows: torch.Tensor):
            return table[corpus_ids[rows]], descriptors[rows]

        return _ShuffleLoader(len(dataset), batch_size, shuffle, seed, fetch, table.device)

    role_ids = torch.stack(tuple(
        _smiles_rows(getattr(dataset, name), index, table.device)
        for name in ("aryl_halides", "amines", "ligands", "bases", "additives")
    ), dim=0)
    labels = torch.tensor([value / YIELD_SCALE for value in dataset.yields], dtype=torch.float32, device=device)

    def fetch(rows: torch.Tensor):
        # Gather all five components together; component-first layout keeps each MLP input contiguous.
        embeddings = table[role_ids[:, rows]]
        return embeddings.unbind(dim=0) + (labels[rows],)

    return _ShuffleLoader(len(dataset), batch_size, shuffle, seed, fetch, table.device)


def qm_batch_size_for_yield_epoch(n_qm: int, n_yield_steps: int) -> int:
    """Smallest corpus batch size that covers the whole corpus in one yield epoch."""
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
        print(
            f"epoch [{epoch}] done | "
            f"train MSE {train_mse:.4f} MAE {train_mae:.4f} "
            f"yield {train_y:.4f} | "
            f"val MSE {val_mse:.4f} MAE {val_mae:.4f} "
            f"yield {val_y:.4f}{marker}",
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
    """Per-descriptor MSE of the source's head on a corpus batch (z-scored targets)."""
    pooled, raw_target = qm_batch[0], qm_batch[1]
    prediction = model.forward_descriptors(pooled, source=source)
    target = model.scale_descriptors(raw_target, source=source)
    mask = torch.isfinite(target)
    error = torch.where(mask, prediction - target, torch.zeros_like(prediction)).square()
    return error.sum(dim=0) / mask.sum(dim=0).clamp(min=1)


def _concerted_loss(model, yield_batch, qm_batches, lambda_qm, descriptor_weights):
    """MSE(yield / 100) + lambda_qm * L_qm on one batch, with L_qm the mean of the per-descriptor MSEs.

    Returns (loss, yield prediction, labels, L_qm per source,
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
    return " | ".join(f"{source} desc MSE {value:.4f}"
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


def evaluate_test(model, test_loader, test_set, device, ckpt_path: Path,
                  load_ckpt: bool = True) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """Test metrics of the restored model; the only use of the test rows."""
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

    print(f"held-out aryl halide: {', '.join(sorted({aryl_halide_name(smi) for smi in test_set.aryl_halides}))}")
    return metrics, labels_100, preds_100


SHUFFLE_QM_SEED_BASE = 90_000


def _shuffled_descriptor_values(values: np.ndarray, *, source: str, seed: int, index: int) -> np.ndarray:
    """Shuffled-target control: permute the aryl halide -> descriptor rows of the corpus.

    The descriptor matrix is reused unchanged, so every column keeps its distribution and the columns keep their
    mutual correlations; the z-score statistics (fitted before the permutation) are untouched, so the descriptor loss
    starts at the same scale as with matched targets. Only the correspondence between an aryl halide and its own
    descriptor values is removed. The permutation is drawn once per (run seed, source) from its own generator, so it is fixed for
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


def _print_split_performance(split: str, results: list[dict]) -> None:
    print(f"{split}", flush=True)
    _print_mean_std_line("  test yield", [row["yield"] for row in results])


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
    return (f"MSE(yield/100) + {args.lambda_qm:g} * L_qm (mean over the {n_descriptors(DESCRIPTOR_SOURCE)} "
            "z-scored descriptor MSEs)")


def _run_splits(args, splits, device, env, tokenizer) -> list[tuple[str, list[dict]]]:
    """Build the descriptor corpus and the encoder cache once, then train and test every (split, seed)."""
    seeds = list(REPEAT_SEEDS)
    qm_sources = TABLE_QM_SOURCES
    if n_descriptors(DESCRIPTOR_SOURCE) == 0:
        raise RuntimeError("No descriptor targets selected (set_descriptor_targets)")
    lam_label = f"{args.lambda_qm:g}"
    print(
        f"split: {', '.join(splits)} | device: {device} | seeds: {', '.join(str(s) for s in seeds)} | "
        f"lambda_qm: {lam_label} | qm: {' + '.join(qm_sources)}"
    )
    print("versions | " + " | ".join(f"{k} {v}" for k, v in env.items()), flush=True)
    print(
        f"no input PCA | component MLP {D_MODEL}->128->{D_COND} (aryl halide, amine, ligand, base, additive) | "
        f"reactant MLP {D_COND * 4}->128->{D_RXN} | yield {D_YIELD_IN}->128->1 | conditions = z_additive + z_ligand + z_base | "
        f"descriptor head {D_COND}->{n_descriptors(DESCRIPTOR_SOURCE)} on the aryl halide MLP | loss = {_loss_formula(args)}",
        flush=True,
    )

    for split in splits:
        ensure_splits(split, seeds)
    unique_smiles: set[str] = set()
    yield_frames: list[pd.DataFrame] = []
    for split in splits:
        train_df, val_df, test_df = load_prepared_role_split(split, seeds[0])
        yield_frames.extend((train_df, val_df, test_df))
        for seed in seeds[1:]:
            yield_frames.extend(load_prepared_role_split(split, seed))
        unique_smiles.update(unique_smiles_from_datasets(
            YieldRoleDataset(train_df), YieldRoleDataset(val_df), YieldRoleDataset(test_df)))
    qm_corpora: dict[str, dict] = {}
    for src in qm_sources:
        smiles, raw_values = external_descriptor_matrix(src)
        unique_smiles.update(smiles)
        mean, std, n_fit = external_descriptor_statistics(raw_values, source=src)
        qm_corpora[src] = {"smiles": smiles, "values": raw_values, "mean": mean, "std": std, "n": n_fit}
        print(f"{qm_table_label(src)}: {len(smiles):,} aryl halides x {raw_values.shape[1]} descriptor targets | "
              f"z-score fitted on {n_fit:,} aryl halides (ddof=0, constant std->1)", flush=True)
    yield_smiles, yield_keys = yield_split_aryl_halide_keys(yield_frames)
    assert_corpus_excludes_yield_data(qm_corpora, yield_smiles, yield_keys)
    print(f"corpus exclusion: {len(yield_smiles)} aryl halides of the yield data and {len(yield_keys)} InChIKey-14 values "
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
        print(f"===== lambda_qm {lam_label} all splits yield summary ({len(seeds)} seeds, mean ± std) =====",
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
    val_set = YieldRoleDataset(val_df)
    test_set = YieldRoleDataset(test_df)
    train_set = YieldRoleDataset(train_df)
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
    qm_loaders = {}
    qm_batch_sizes = {}
    if lambda_qm:
        # Corpus batches are sized so that one yield epoch covers the whole corpus.
        for index, source in enumerate(qm_sources):
            bundle = qm_corpora[source]
            qm_values = bundle["values"]
            if args.shuffle_qm_targets:
                qm_values = _shuffled_descriptor_values(qm_values, source=source, seed=seed, index=index)
            qm_set = QmDataset(list(bundle["smiles"]), qm_values, n_desc=n_descriptors(source))
            qm_batch_sizes[source] = qm_batch_size_for_yield_epoch(len(qm_set), len(train_loader))
            qm_loaders[source] = make_loader(qm_set, cache, qm_batch_sizes[source], True, seed=seed + index + 1,
                                             qm=True, device=device)
            print(f"QM {source}: {len(qm_set):,} aryl halides | {n_descriptors(source)} descriptors | "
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
        "qm_training_molecules": {source: len(qm_corpora[source]["smiles"]) for source in qm_sources},
        "descriptor_scaler": "z-score fitted on the descriptor corpus (aryl halides not in the yield data)",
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
            "control": "shuffled targets: aryl halide -> descriptor rows permuted within the corpus",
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
                  "aryl_halide": np.array([aryl_halide_name(smi) for smi in test_set.aryl_halides])}
        with out.open("xb") as handle:          # never overwrite
            np.savez(handle, **arrays)
    return {"yield": yield_metrics}


def default_ckpt_path(args, seed: int, split: str) -> Path:
    """checkpoints/<model>/<run name>_<split>_s<seed>_lam<lambda_qm>[_shufqm]_<digest>.pt; the digest covers the code,
    the data files and the settings."""
    identity_parts = [
        "ahneman_cn_aryl_halide_v1",
        "descriptors=" + ",".join(selected_descriptor_names(DESCRIPTOR_SOURCE)),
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
    """All options of this module; train.py builds this argv. No abbreviations ("--save 0" must not be read
    as --save-predictions)."""
    parser = argparse.ArgumentParser(prog="model_cn_coupling.py (through codes/train_cn_coupling.py)", allow_abbrev=False)
    parser.add_argument("split", help=f"{ALL_FOLDS} or one of {', '.join(FOLDS)}; reads "
                                      "data/splits/<split>/seed<seed>/{train,validation,test}.csv")
    parser.add_argument("--lambda-qm", type=float, required=True,
                        help="Weight of the descriptor loss L_qm; 0 = yield loss only")
    parser.add_argument("--shuffle-qm-targets", action="store_true",
                        help="Shuffled-target control: permute the aryl halide -> descriptor rows of the corpus once per run")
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
    raise SystemExit("Run this model through codes/train_cn_coupling.py")
