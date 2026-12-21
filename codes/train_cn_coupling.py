"""Training entry point for the Ahneman C-N coupling data, leave one aryl halide out (ArylHalide_<name>, 15 folds): the yield
model of codes/models/model_cn_coupling.py with the DFT descriptors of aryl halides (Gao et al., data/aryl_halide/) as the descriptor task.

  --model single_task          yield loss only (lambda_qm = 0); --lambda-qm is refused
  --model concerted_matched    MSE(yield/100) + lambda_qm * L_qm with each corpus aryl halide's own descriptors;
                               lambda_qm* of the fold from the start-point rule, or --lambda-qm <value > 0>
  --model concerted_shuffled   concerted_matched with shuffled targets (aryl halide -> descriptor rows permuted once per run)

Required: --model, --split ArylHalide_<name> (<name> = CF3, OMe, Et, 2Py or 3Py, then _Cl, _Br or _I) or ArylHalide_All, and
--qm-targets. Test = every reaction of the held-out aryl halide; train and validation = the reactions of the other 14,
validation a seeded random 10 % (data/splits/, codes/data/prepare_data_cn_coupling.py).

--qm-targets: carbon (16 descriptors of the carbon atom bonded to the halogen), global (21 descriptors of the molecule) or all (37).
The targets are z-scored on the corpus: the 762 aryl halides minus the 15 of the yield data = 747.

A concerted model run without --lambda-qm applies the start-point rule (codes/start_point_rule.py) before training: a one-epoch pilot on
the fold (concerted_matched, the same --qm-targets, seed 40, lambda_qm 1e-6, separate process, --save 0) gives L_yield and L_qm,
and lambda_qm* is the largest power of ten with lambda_qm* x L_qm <= L_yield.

Every other option is passed to models/model_cn_coupling.py (--seeds, --epochs, --device, --save, --save-predictions, --lr, --dropout,
--threads, --eval-only). --save 2 (default) writes logs/<model>/cn_coupling/, checkpoints/<model>/ and
predictions/<model>/cn_coupling/<descriptor set>/[lam<lambda_qm>/]; the single-task model does not depend on the descriptors and is trained once, with --qm-targets carbon.
Before training, the run stops if any file it would write already exists: no output file is ever overwritten.

    python codes/train_cn_coupling.py --model concerted_matched --split ArylHalide_CF3_Cl --qm-targets carbon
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
FAMILY = "cn_coupling"   # logs/<model>/<family>/ and predictions/<model>/<family>/, as public and mono_lolo
MODEL_FLAGS = {"single_task": ["--lambda-qm", "0"], "concerted_matched": [], "concerted_shuffled": ["--shuffle-qm-targets"]}
# --qm-targets name -> column prefix ("" = every descriptor column)
QM_TARGET_SETS = {"carbon": "carbon_", "global": "global_", "all": ""}
FOLDS = tuple(f"ArylHalide_{ring}_{x}" for ring in ("CF3", "OMe", "Et", "2Py", "3Py") for x in ("Cl", "Br", "I"))
ALL_FOLDS = "ArylHalide_All"
SPLIT_CHOICES = (ALL_FOLDS, *FOLDS)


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
    """The --save value of models/model_cn_coupling.py (default 2)."""
    value, _ = _take_option(argv, "--save")
    return 2 if value is None else int(value)


def default_prediction_dir(model: str, qm_targets: str, lam: str | None) -> Path:
    """predictions/single_task/cn_coupling/ or predictions/<concerted model>/cn_coupling/<descriptor set>/lam<lambda_qm>/."""
    out = ROOT / "predictions" / model / FAMILY
    if model == "single_task":
        return out
    return out / qm_targets / ("lam" + np.format_float_positional(float(lam), trim="-"))


def install_output_check(m) -> None:
    """Before the first (split, seed) is trained, stop if any checkpoint or prediction file of the run already
    exists (each is written with exclusive creation, so without this check the run would fail after training). The
    split files are ensured first (as the model file does right away), because the checkpoint digest hashes them. Only paths
    are computed; the training is unchanged."""
    original_run_splits = m._run_splits

    def _run_splits(args, splits, *rest, **kw):
        seeds = list(m.REPEAT_SEEDS)
        for split in splits:
            m.ensure_splits(split, seeds)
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
    if model == "single_task":
        if "--lambda-qm" in given:
            raise SystemExit(f"{model} runs with lambda_qm 0; do not pass --lambda-qm")
        return model, rest + MODEL_FLAGS[model], False
    lam, _ = _take_option(rest, "--lambda-qm")
    if lam is not None and not float(lam) > 0:
        raise SystemExit(f"{model} needs --lambda-qm > 0 (single_task is the lambda_qm = 0 model)")
    return model, rest + MODEL_FLAGS[model], lam is None


def pop_own_options(argv: list[str]) -> tuple[list[str], str, str]:
    """Remove --qm-targets and --split from argv. Returns (models/model_cn_coupling.py argv, qm_targets, split)."""
    qm_targets, argv = _take_option(argv, "--qm-targets")
    split, argv = _take_option(argv, "--split")
    if qm_targets not in QM_TARGET_SETS:
        raise SystemExit(f"--qm-targets is required: one of {', '.join(QM_TARGET_SETS)}")
    if split not in SPLIT_CHOICES:
        raise SystemExit(f"--split is required: one of {', '.join(SPLIT_CHOICES)}")
    if argv and not argv[0].startswith("-"):
        raise SystemExit(f"{Path(__file__).name} takes the split as --split, not as a positional argument")
    return argv, qm_targets, split


def load_model(argv: list[str], split: str):
    """Import models/model_cn_coupling.py, which parses its options from sys.argv at import."""
    source = HERE / "models" / "model_cn_coupling.py"
    spec = importlib.util.spec_from_file_location("ahneman_cn_model", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules["ahneman_cn_model"] = module
    previous = sys.argv
    sys.argv = [str(source), split, *argv]
    try:
        spec.loader.exec_module(module)
    finally:
        sys.argv = previous
    return module


def configure(m, qm_targets: str) -> None:
    """Select the descriptor targets and the run name (<model>_<descriptor set>, in every log and checkpoint name)."""
    assert m.FOLDS == FOLDS, (m.FOLDS, FOLDS)
    m.set_descriptor_targets(tuple(name for name in m.ALL_DESCRIPTORS if name.startswith(QM_TARGET_SETS[qm_targets])))
    m.RUN_NAME = f"{RUN_NAME}_{qm_targets}"
    # The checkpoint digest and the run identity include this file as well.
    m._IMPORTED_SOURCE_BYTES[str(Path(__file__).resolve().relative_to(ROOT))] = Path(__file__).read_bytes()


def _strip_options(argv: list[str], names: tuple[str, ...], flags: tuple[str, ...] = ()) -> list[str]:
    out = [token for token in argv if token not in flags]
    for name in names:
        _, out = _take_option(out, name)
    return out


def pilot_start_losses(user_argv: list[str], fold: str) -> tuple[float, float]:
    """One-epoch pilot of this program on one fold (concerted_matched, seed 40, lambda_qm 1e-6, --save 0):
    epoch-1 mean training yield loss (y/100 scale) and L_qm, parsed from its 'joint epoch [1]' and 'aux train batches'
    lines. The other options of the run (--device, --lr, ...) are passed on unchanged; --save-predictions is not."""
    base = _strip_options(user_argv, ("--model", "--split", "--seeds", "--epochs", "--save", "--lambda-qm",
                                      "--save-predictions"),
                          flags=("--eval-only",))
    cmd = [sys.executable, str(Path(__file__).resolve()), "--model", "concerted_matched",
           *base, "--split", fold, "--seeds", str(start_point_rule.PILOT_SEED),
           "--epochs", str(start_point_rule.PILOT_EPOCHS), "--save", "0",
           "--lambda-qm", f"{start_point_rule.PILOT_LAMBDA:g}"]
    text = start_point_rule.run_pilot(cmd)
    epoch = re.findall(r"^joint epoch \[1\] \| train MSE ([0-9.]+) ", text, re.M)
    aux = re.findall(r"^  aux train batches \|(.*)$", text, re.M)
    qm = re.findall(r"aryl_halide desc MSE ([0-9.eE+-]+)", aux[0]) if len(aux) == 1 else []
    if len(epoch) != 1 or len(qm) != 1:
        raise SystemExit(f"start-point pilot on {fold}: epoch-1 losses not found\n{text[-3000:]}")
    return float(epoch[0]) / 1e4, float(qm[0])


def start_point_lambdas(user_argv: list[str], split: str) -> dict[str, float]:
    """lambda_qm* of every fold of the run, each from its own pilot."""
    folds = list(FOLDS) if split == ALL_FOLDS else [split]
    start_point_rule.header(folds)
    return {fold: start_point_rule.report(fold, *pilot_start_losses(user_argv, fold)) for fold in folds}


def run_folds_separately(user_argv: list[str], lambdas: dict[str, float]) -> None:
    """When the folds of ArylHalide_All get different lambda_qm*, train each fold in its own process at its value."""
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
    m.LOG_DIR = ROOT / "logs" / model / FAMILY
    configure(m, qm_targets)
    install_output_check(m)
    print(f"{Path(__file__).name}: outputs | --save {save_level(argv)} | test predictions "
          f"{m.RUNTIME.save_predictions or 'off'}", flush=True)
    n_targets = m.n_descriptors(m.DESCRIPTOR_SOURCE)
    print(f"{Path(__file__).name}: model {model} | Ahneman C-N coupling | split {split}: leave one aryl halide out "
          "(validation = random 10 % of the reactions of the other 14) | "
          f"descriptor task = {n_targets} DFT descriptors of aryl halides ({qm_targets}) on the aryl halide MLP", flush=True)
    print(f"QM targets ({n_targets}): " + ", ".join(m.selected_descriptor_names(m.DESCRIPTOR_SOURCE)), flush=True)
    m.main()


if __name__ == "__main__":
    main()
