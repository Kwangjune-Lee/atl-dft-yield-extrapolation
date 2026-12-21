"""Mono-LOLO concerted models with tmQMg-L ligand descriptors as the descriptor task. Thin wrapper over
codes/train_mono_lolo.py (model, training, options, seeds and shuffling unchanged); only the descriptor table differs.

  --qm-targets tmqmg_steric       9 steric descriptors
  --qm-targets tmqmg_electronic   23 electronic descriptors (free ligand L_free and bound ligand L*)
  --qm-targets tmqmg_all          all 32, steric and electronic

Table: data/tmqmg_l/tmqmg_l_monophosphine_canonicalized.csv, the 966 neutral tmQMg-L ligands
(https://github.com/uiocompcat/tmQMg-L) with one trivalent P as the only metal-binding atom. The corpus is the 958
ligands left after removing the 8 Perera monophosphines, the same for every set. Columns constant on the table are left out.

--model is concerted_matched or concerted_shuffled (the single-task model does not depend on the descriptor table).
Without --lambda-qm, the start-point rule runs its pilot with the same descriptor set as the run. The encoder cache is a
separate file that starts as a copy of the Mono-LOLO cache, so the embeddings of the yield data are identical to those of
the other Mono-LOLO runs. Log lines of the wrapped files that say "Kraken" refer to this table.

    python codes/train_mono_lolo_tmqmg.py --model concerted_matched --split SM_MonoLOLO_PtBu3 --qm-targets tmqmg_steric \\
        --seeds 40,41,42,43,44,45,46,47,48,49 --epochs 100 --save 2 --device mps
"""
from __future__ import annotations

import shutil
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_mono_lolo as base  # noqa: E402

CSV = base.ROOT / "data/tmqmg_l/tmqmg_l_monophosphine_canonicalized.csv"
CACHE = base.ROOT / "data/encoder_cache/molformer_qm_ca_lolo_tmqmg.pt"
PREFIX = {"tmqmg_steric": "steric_", "tmqmg_electronic": "electronic_", "tmqmg_all": ("steric_", "electronic_")}
BASE_FILE = Path(base.__file__).resolve()


def configure(m, qm_targets: tuple[str, ...]) -> None:
    if len(qm_targets) != 1:
        raise SystemExit("--qm-targets takes one set here")
    columns = tuple(c for c in pd.read_csv(CSV, nrows=1).columns if c not in ("ID", "smiles"))
    m.ALL_MONOPHOSPHINE_DESCRIPTORS = columns
    m.N_MONOPHOSPHINE_DFT = len(columns)
    m.QM_TABLES = {m.MONO_QM_SOURCE: replace(m.QM_TABLES[m.MONO_QM_SOURCE], csv=CSV, label=str(CSV.relative_to(base.ROOT / "data")))}
    m.set_descriptor_targets(c for c in columns if c.startswith(PREFIX[qm_targets[0]]))
    m.RUN_NAME = f"{base.RUN_NAME}_{qm_targets[0]}"
    if not CACHE.exists():
        shutil.copyfile(m.ENCODER_CACHE_PATH, CACHE)
    m.ENCODER_CACHE_PATH = CACHE
    for path in (BASE_FILE, Path(__file__).resolve()):      # run identity and checkpoint digest include both files
        m._IMPORTED_SOURCE_BYTES[str(path.relative_to(base.ROOT))] = path.read_bytes()


def main() -> None:
    model, _ = base._take_option(sys.argv[1:], "--model")
    if model not in ("concerted_matched", "concerted_shuffled"):
        raise SystemExit("--model must be concerted_matched or concerted_shuffled")
    base.QM_TARGET_SETS = PREFIX
    base.PILOT_TARGETS, _ = base._take_option(sys.argv[1:], "--qm-targets")
    base.configure = configure
    base.__file__ = __file__            # the pilot and the per-fold processes start this file
    base.main()


if __name__ == "__main__":
    main()
