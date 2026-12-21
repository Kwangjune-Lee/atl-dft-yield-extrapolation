"""Training entry point for Mono-LOLO (leave one monophosphine out, SM_MonoLOLO_<ligand>, 8 folds): the yield model of
codes/models/model_mono_lolo.py with the Kraken monophosphine descriptors as the descriptor task.

  --model single_task          yield loss only (lambda_qm = 0); --lambda-qm is refused
  --model concerted_matched    concerted route: MSE(yield/100) + lambda_qm * L_qm with each corpus ligand's own descriptors;
                               lambda_qm* of the fold from the start-point rule, or --lambda-qm <value > 0> (explicit override)
  --model concerted_shuffled   concerted_matched with shuffled targets (ligand -> descriptor rows permuted once per run)
  --model concerted_lambda0    the concerted training path with lambda_qm = 0: corpus batches pass through the ligand MLP
                               but the descriptor loss has weight 0 (zero-weight auxiliary-batch diagnostic control); --lambda-qm is refused

Required: --model, --split SM_MonoLOLO_<ligand> (PtBu3, PPh3, AmPhos, PCy3, PoTol3, CataCXiumA, SPhos, XPhos) or
SM_MonoLOLO_All, and --qm-targets. Test = every reaction of the held-out ligand; train and validation = the other seven
monophosphines' reactions, validation a seeded random 10 % (data/splits/, codes/data/prepare_data.py).

--qm-targets picks the Kraken columns by suffix: one or more of all (190), boltz (78), min (28), max (28), delta (28),
vburminconf (28), comma-joined (e.g. min,max = 56). The descriptor head has exactly that many outputs. The targets are
z-scored on the corpus: the Kraken ligands minus the 8 Perera monophosphines, one row per SMILES, complete in the chosen
columns (1,531 ligands for delta). Every run asserts that no ligand of the yield data is in the corpus.

A concerted model run without --lambda-qm applies the start-point rule (start_point_rule.py) before training:

    lambda_qm* = largest power of ten in {1, 0.1, 0.01, 0.001, 0.0001} with lambda_qm * L_qm <= L_yield

where L_yield (y/100 scale) and L_qm are the mean training losses of the first epoch of a one-epoch pilot run of this
program on the fold itself (concerted_matched, delta targets, seed 40, lambda_qm 1e-6, separate process, --save 0). The
fold is then trained with its own lambda_qm*; with SM_MonoLOLO_All each fold gets its own pilot, and the folds are
trained in separate processes if their lambda_qm* differ. Pass --lambda-qm to specify an explicit weight (e.g. fixed-weight sensitivity controls).

Every other option is passed to models/model_mono_lolo.py (--seeds, --epochs, --device, --save, --save-predictions,
--lr, --dropout, --threads, --eval-only). Logs and the summary CSV go to logs/<model>/mono_lolo/, checkpoints (--save 2)
to checkpoints/<model>/, with the run name <model>_<descriptor set> (e.g. concerted_matched_delta).

--save (default 2) sets what a run writes: 0 nothing (the start-point pilot runs with 0), 1 the run log, 2 everything
the analyses read: run log, summary CSV, checkpoint, test predictions (default --save-predictions
predictions/<model>/mono_lolo/[<descriptor set>/][lam<lambda_qm>/], the descriptor-set folder only for sets other than
delta and lam<lambda_qm>/ only for the concerted models). Before training, the run stops if any checkpoint or prediction
file it would write already exists: no output file is ever overwritten.

    python codes/train_mono_lolo.py --model concerted_matched --split SM_MonoLOLO_PtBu3 --qm-targets delta \\
        --seeds 40,41,42,43,44,45,46,47,48,49 --epochs 100 --save 1 --device mps
    python codes/train_mono_lolo.py --model single_task --split SM_MonoLOLO_PtBu3 --qm-targets delta \\
        --seeds 40,41,42,43,44,45,46,47,48,49 --epochs 100 --save 1 --device mps
"""
from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import start_point_rule  # noqa: E402
RUN_NAME = "concerted_matched"   # = --model; set in main() (run names: <model>_<descriptor set>)
MODEL_FLAGS = {"single_task": ["--lambda-qm", "0"], "concerted_matched": [], "concerted_shuffled": ["--shuffle-qm-targets"],
               "concerted_lambda0": ["--lambda-qm", "0", "--descriptor-pass-at-zero"]}
# --qm-targets name -> Kraken column suffix ("" = every descriptor column)
QM_TARGET_SETS = {"all": "", "boltz": "_boltz", "min": "_min", "max": "_max",
                  "delta": "_delta", "vburminconf": "_vburminconf"}
LOLO_SLUGS = ("PtBu3", "PPh3", "AmPhos", "PCy3", "PoTol3", "CataCXiumA", "SPhos", "XPhos")
LOLO_FOLDS = tuple(f"SM_MonoLOLO_{slug}" for slug in LOLO_SLUGS)
SPLIT_CHOICES = ("SM_MonoLOLO_All", *LOLO_FOLDS)
PILOT_TARGETS = "delta"       # the pilot runs the paper configuration (concerted_matched, delta-28) on every fold
LAMBDA0_MODELS = ("single_task", "concerted_lambda0")   # no lam<lambda_qm>/ prediction folder


def _given(argv: list[str]) -> set[str]:
    return {token.split("=", 1)[0] for token in argv if token.startswith("--")}


def _take_option(argv: list[str], name: str) -> tuple[str | None, list[str]]:
    """Value of ``name`` (``--name value`` or ``--name=value``) and argv without it."""
    out, value, index = [], None, 0
    while index < len(argv):
        token = argv[index]
        key, sep, inline = token.partition("=")
        if key == name:
            if sep:
                value, index = inline, index + 1
            elif index + 1 < len(argv):
                value, index = argv[index + 1], index + 2
            else:
                raise SystemExit(f"{name} needs a value")
            continue
        out.append(token)
        index += 1
    return value, out


def save_level(argv: list[str]) -> int:
    """The --save value of model_mono_lolo.py (default 2)."""
    value, _ = _take_option(argv, "--save")
    return 2 if value is None else int(value)


def targets_folder(qm_targets: tuple[str, ...]) -> str:
    """'' for the paper set (delta), else the descriptor-set name (e.g. 'max'): keeps the output files of other sets apart."""
    return "" if qm_targets == ("delta",) else qm_targets_label(qm_targets)


def default_prediction_dir(model: str, qm_targets: tuple[str, ...], lam: str | None) -> Path:
    """predictions/<model>/mono_lolo/[<descriptor set>/][lam<lambda_qm>/]; lam<lambda_qm>/ for the concerted models."""
    out = ROOT / "predictions" / model / "mono_lolo"
    if targets_folder(qm_targets):
        out = out / targets_folder(qm_targets)
    if model in LAMBDA0_MODELS:
        return out
    return out / ("lam" + np.format_float_positional(float(lam), trim="-"))


def install_output_check(m) -> None:
    """Before the first (split, seed) is trained, stop if any checkpoint or prediction file of the run already
    exists (each is written with exclusive creation, so without this check the run would fail after training). The
    split files are ensured first (as the base does right away), because the checkpoint digest hashes them. Only paths
    are computed; the training is unchanged."""
    original_run_splits = m._run_splits

    def _run_splits(args, splits, *rest, **kw):
        seeds = list(m.REPEAT_SEEDS)
        for split in splits:
            m.ensure_lolo_splits(split, seeds)
        found = []
        for split in splits:
            for seed in seeds:
                if args.eval_only:
                    continue
                if m._saves_checkpoint(args.save):
                    found.append(m.default_ckpt_path(args, seed, split))
                if m.RUNTIME.save_predictions:
                    found.append(Path(m.RUNTIME.save_predictions) / f"{split}_s{seed}.npz")
        found = [path for path in found if path.exists()]
        if found:
            raise SystemExit("output files already exist (nothing is overwritten; move them or change the run):\n  "
                             + "\n  ".join(str(path) for path in found))
        return original_run_splits(args, splits, *rest, **kw)

    m._run_splits = _run_splits


def pop_model(argv: list[str]) -> tuple[str, list[str], bool]:
    """(model, argv with the model's flags, whether to apply the start-point rule). Enforces the lambda_qm rules."""
    given = _given(argv)
    if "--shuffle-qm-targets" in given:
        raise SystemExit("--shuffle-qm-targets is set by --model concerted_shuffled; do not pass it")
    model, rest = _take_option(argv, "--model")
    if model not in MODEL_FLAGS:
        raise SystemExit(f"--model is required: one of {', '.join(MODEL_FLAGS)}")
    if model in LAMBDA0_MODELS:
        if "--lambda-qm" in given:
            raise SystemExit(f"{model} runs with lambda_qm 0; do not pass --lambda-qm")
        return model, rest + MODEL_FLAGS[model], False
    lam, _ = _take_option(rest, "--lambda-qm")
    if lam is not None and not float(lam) > 0:
        raise SystemExit(f"{model} needs --lambda-qm > 0 (single_task is the lambda_qm = 0 model)")
    return model, rest + MODEL_FLAGS[model], lam is None


def pop_own_options(argv: list[str]) -> tuple[list[str], tuple[str, ...], str]:
    """Remove --qm-targets and --split from argv. Returns (model_mono_lolo.py argv, qm_targets, split); qm_targets is a
    tuple of set names in QM_TARGET_SETS order (duplicates dropped)."""
    requested, argv = _take_option(argv, "--qm-targets")
    split, argv = _take_option(argv, "--split")
    names = [t.strip() for t in (requested or "").split(",") if t.strip()]
    if not names or any(t not in QM_TARGET_SETS for t in names):
        raise SystemExit(f"--qm-targets is required: a comma-separated subset of {', '.join(QM_TARGET_SETS)}")
    if "all" in names and len(names) > 1:
        raise SystemExit("--qm-targets all already contains every set")
    if split not in SPLIT_CHOICES:
        raise SystemExit(f"--split is required: one of {', '.join(SPLIT_CHOICES)}")
    if argv and not argv[0].startswith("-"):
        raise SystemExit(f"{Path(__file__).name} takes the split as --split, not as a positional argument")
    return argv, tuple(name for name in QM_TARGET_SETS if name in names), split


def load_model(argv: list[str], split: str):
    """Import models/model_mono_lolo.py, which parses its options from sys.argv at import."""
    source = HERE / "models" / "model_mono_lolo.py"
    spec = importlib.util.spec_from_file_location("model_mono_lolo", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules["model_mono_lolo"] = module
    previous = sys.argv
    sys.argv = [str(source), split, *argv]
    try:
        spec.loader.exec_module(module)
    finally:
        sys.argv = previous
    return module


def qm_targets_label(qm_targets: tuple[str, ...]) -> str:
    return "+".join(qm_targets)


def select_targets(all_descriptors, qm_targets: tuple[str, ...]) -> tuple[str, ...]:
    """Kraken columns whose suffix belongs to one of the chosen sets, in table order."""
    suffixes = [QM_TARGET_SETS[name] for name in qm_targets]
    chosen = tuple(name for name in all_descriptors if any(name.endswith(sfx) for sfx in suffixes))
    if not chosen:
        raise RuntimeError(f"No Kraken descriptor matches --qm-targets {qm_targets_label(qm_targets)}")
    return chosen


def configure(m, qm_targets: tuple[str, ...]) -> None:
    """Select the descriptor targets and the run name (<model>_<descriptor set>, in every log and checkpoint name)."""
    if len(m.ALL_MONOPHOSPHINE_DESCRIPTORS) != m.N_MONOPHOSPHINE_DFT:
        raise RuntimeError(f"model_mono_lolo.py lists {len(m.ALL_MONOPHOSPHINE_DESCRIPTORS)} Kraken descriptors, "
                           f"expected {m.N_MONOPHOSPHINE_DFT}")
    m.set_descriptor_targets(select_targets(m.ALL_MONOPHOSPHINE_DESCRIPTORS, qm_targets))
    m.RUN_NAME = f"{RUN_NAME}_{qm_targets_label(qm_targets)}"
    # The checkpoint digest and the run identity include this file as well.
    m._IMPORTED_SOURCE_BYTES[str(Path(__file__).resolve().relative_to(ROOT))] = Path(__file__).read_bytes()


def _strip_options(argv: list[str], names: tuple[str, ...], flags: tuple[str, ...] = ()) -> list[str]:
    out = [token for token in argv if token not in flags]
    for name in names:
        _, out = _take_option(out, name)
    return out


def pilot_start_losses(user_argv: list[str], fold: str) -> tuple[float, float]:
    """One-epoch pilot of this program on one fold (concerted_matched, delta targets, seed 40, lambda_qm 1e-6, --save 0):
    epoch-1 mean training yield loss (y/100 scale) and L_qm, parsed from its 'joint epoch [1]' and 'aux train batches'
    lines. The other options of the run (--device, --lr, ...) are passed on unchanged; --save-predictions is not."""
    base = _strip_options(user_argv, ("--model", "--qm-targets", "--split", "--seeds", "--epochs", "--save", "--lambda-qm",
                                      "--save-predictions"),
                          flags=("--eval-only",))
    cmd = [sys.executable, str(Path(__file__).resolve()), "--model", "concerted_matched", "--qm-targets", PILOT_TARGETS,
           *base, "--split", fold, "--seeds", str(start_point_rule.PILOT_SEED),
           "--epochs", str(start_point_rule.PILOT_EPOCHS), "--save", "0",
           "--lambda-qm", f"{start_point_rule.PILOT_LAMBDA:g}"]
    text = start_point_rule.run_pilot(cmd)
    epoch = re.findall(r"^joint epoch \[1\] \| train MSE ([0-9.]+) ", text, re.M)
    aux = re.findall(r"^  aux train batches \|(.*)$", text, re.M)
    qm = re.findall(r"mono desc MSE ([0-9.eE+-]+)", aux[0]) if len(aux) == 1 else []
    if len(epoch) != 1 or len(qm) != 1:
        raise SystemExit(f"start-point pilot on {fold}: epoch-1 losses not found\n{text[-3000:]}")
    return float(epoch[0]) / 1e4, float(qm[0])


def start_point_lambdas(user_argv: list[str], split: str) -> dict[str, float]:
    """lambda_qm* of every fold of the run, each from its own pilot."""
    folds = list(LOLO_FOLDS) if split == "SM_MonoLOLO_All" else [split]
    start_point_rule.header(folds)
    return {fold: start_point_rule.report(fold, *pilot_start_losses(user_argv, fold)) for fold in folds}


def run_folds_separately(user_argv: list[str], lambdas: dict[str, float]) -> None:
    """When the folds of SM_MonoLOLO_All get different lambda_qm*, train each fold in its own process at its value."""
    print("start-point rule: lambda_qm* differs between the folds, so each fold is trained in its own process", flush=True)
    _, rest = _take_option(user_argv, "--split")
    failed = [fold for fold, lam in lambdas.items()
              if subprocess.run([sys.executable, str(Path(__file__).resolve()), *rest, "--split", fold,
                                 "--lambda-qm", f"{lam:g}"]).returncode != 0]
    if failed:
        raise SystemExit(f"training failed on {', '.join(failed)}")


def main() -> None:
    global RUN_NAME
    user_argv = list(sys.argv[1:])
    model, argv, apply_rule = pop_model(user_argv)
    RUN_NAME = model
    argv, qm_targets, split = pop_own_options(argv)
    if apply_rule:                                   # concerted model without --lambda-qm: start-point rule per fold
        lambdas = start_point_lambdas(user_argv, split)
        if len(set(lambdas.values())) > 1:
            run_folds_separately(user_argv, lambdas)
            return
        argv = [*argv, "--lambda-qm", f"{next(iter(lambdas.values())):g}"]
    if save_level(argv) >= 2 and "--eval-only" not in argv and _take_option(argv, "--save-predictions")[0] is None:
        argv = [*argv, "--save-predictions",                       # --save 2: every output the analyses read
                str(default_prediction_dir(model, qm_targets, _take_option(argv, "--lambda-qm")[0]))]
    m = load_model(argv, split)
    m.CHECKPOINT_DIR = ROOT / "checkpoints" / model
    m.LOG_DIR = ROOT / "logs" / model / "mono_lolo"
    configure(m, qm_targets)
    install_output_check(m)
    print(f"{Path(__file__).name}: outputs | --save {save_level(argv)} | test predictions "
          f"{m.RUNTIME.save_predictions or 'off'}", flush=True)
    n_targets = m.n_descriptors(m.MONO_QM_SOURCE)
    print(f"{Path(__file__).name}: model {model} | Perera monophosphine rows only | split {split}: "
          "leave-one-monophosphine-out (test = held-out ligand; validation = random 10 % of the other monophosphine "
          f"reactions) | descriptor task = Kraken {n_targets} descriptors ({qm_targets_label(qm_targets)}), no PCA | "
          f"descriptor head linear 64 -> {n_targets}", flush=True)
    if qm_targets != ("all",):
        print(f"QM targets ({n_targets}): " + ", ".join(m.selected_descriptor_names(m.MONO_QM_SOURCE)), flush=True)
    m.main()


if __name__ == "__main__":
    main()
