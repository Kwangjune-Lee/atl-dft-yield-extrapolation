"""Training entry point for the public splits (SM_Test1-4): the Suzuki-Miyaura yield model of models/model.py.

The Perera Suzuki-Miyaura data with the ligand-held-out splits SM_Test1-4. The base model (models/model.py) is imported
by path; this file fixes the descriptor target sets (monophosphine = Kraken delta-28, bisphosphine = all 181 columns)
and patches the base for one model (--model):

  single_task                     lambda_qm = 0: yield loss only (no descriptor task)
  concerted_matched               concerted route: auxiliary descriptor task with the matched descriptor targets,
                                  uniform descriptor weights, lambda_qm = lambda_qm* of each split from the
                                  start-point rule (start_point_rule.py), or the explicit value given with --lambda-qm
  concerted_shuffled              concerted_matched with shuffled descriptor targets (ligand <-> descriptor rows
                                  permuted within each corpus): shuffled-target control
  concerted_bis_only              concerted_matched with the bisphosphine descriptor task only
  concerted_mono_only             concerted_matched with the monophosphine descriptor task only
  concerted_bis_only_shuffled     concerted_bis_only / concerted_mono_only with shuffled targets (same permutation as
  concerted_mono_only_shuffled    concerted_shuffled for that source)
  input_feature                   the MoLFormer ligand embedding is replaced by the ligand's own z-scored DFT
                                  descriptors (mono MLP 28 -> 128 -> 64, bis MLP 181 -> 128 -> 64); lambda_qm = 0
  input_feature_molformer         [MoLFormer 768 ; z-scored descriptors] (mono MLP 796 -> 128 -> 64,
                                  bis MLP 949 -> 128 -> 64); lambda_qm = 0; the non-ligand inputs are the very tensors
                                  of single_task

Options of this file (all other options go to the base model, see `python codes/models/model.py --help`):
  --model MODEL                   one of the models above (required)
  --lambda-qm L                   concerted models: train at this explicit lambda_qm override. Without it, a
                                  one-epoch pilot (separate process, seed 40, lambda_qm 1e-6, concerted_matched) runs on
                                  each split before training and the split is trained at its own lambda_qm*
                                  (start_point_rule.py). Refused for every other model, which runs with lambda_qm = 0
  --save-test-predictions DIR     write DIR/<split>_s<seed>.npz with the test true / predicted yields (yield %, test.csv
                                  row order) and ligand names, copied from the tensors the base already computes
                                  (default with --save 2: predictions/<model>/<split family>/[lam<lambda_qm>/])
  --smoke-checks                  input_feature_molformer only: compare its loaders with the single_task loaders batch
                                  by batch and print the per-ligand input vectors (diagnostic; training is unchanged)

Neither of the last two options changes the computation of a model: they only copy tensors the base already computes.

--save (base option, default 2) sets what a run writes:
  0  nothing (the start-point pilot runs with 0)
  1  run log
  2  everything the analyses read: run log, summary csv, checkpoint (checkpoints/<model>/), test predictions
     (predictions/<model>/<split family>/, in lam<lambda_qm>/ for the concerted models). --eval-only writes no
     predictions unless asked.
Before training, the run stops if any checkpoint or prediction file it would write already exists: no output file is
ever overwritten.

Usage (from the repository root; QM_DEVICE=mps QM_SEEDS=<seed>, deterministic on MPS):
    QM_DEVICE=mps QM_SEEDS=40 python codes/train_public.py --model concerted_matched SM_All --save 1
Run name <model>_mdelta_bmin+max+avg+other (log and checkpoint file names start with it).
"""
from __future__ import annotations

import hashlib
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent     # codes/
sys.path.insert(0, str(HERE))
import start_point_rule  # noqa: E402
V6 = HERE.parent                           # repository root: data/, logs/, checkpoints/
ROOT = V6
BASE = HERE / "models" / "model.py"
SPLIT_FAMILY = "public"                    # logs/<model>/<split family>/, predictions/<model>/<split family>/
FAMILY_SPLITS = ("SM_Test1", "SM_Test2", "SM_Test3", "SM_Test4")   # the splits of the family alias
FAMILY_ALIASES = ("SM_All",)
MODELS = ("single_task", "concerted_matched", "concerted_shuffled", "concerted_bis_only", "concerted_mono_only",
          "concerted_bis_only_shuffled", "concerted_mono_only_shuffled", "input_feature", "input_feature_molformer")
LAMBDA0_MODELS = ("single_task", "input_feature", "input_feature_molformer")
SHUFFLED_TARGET_MODELS = ("concerted_shuffled", "concerted_bis_only_shuffled", "concerted_mono_only_shuffled")
TARGETS = ["--mono-targets", "delta", "--bis-targets", "min,max,avg", "--bis-other"]


# ============================================================================= command line
def pop_option(argv: list[str], name: str, has_value: bool):
    """Remove one option of this file from argv; returns (value or True/None, remaining argv)."""
    if name not in argv:
        return None, argv
    i = argv.index(name)
    if not has_value:
        return True, argv[:i] + argv[i + 1:]
    if i + 1 >= len(argv):
        raise SystemExit(f"{name} needs a value")
    return argv[i + 1], argv[:i] + argv[i + 2:]


def pop_model(argv: list[str]) -> tuple[str, list[str]]:
    model, rest = pop_option(argv, "--model", True)
    if model not in MODELS:
        raise SystemExit(f"--model takes one of {', '.join(MODELS)}")
    return model, rest


def lambda_qm_value(rest: list[str]) -> str | None:
    """The value given with --lambda-qm (as '--lambda-qm L' or '--lambda-qm=L'), or None."""
    for i, tok in enumerate(rest):
        if tok == "--lambda-qm":
            return rest[i + 1] if i + 1 < len(rest) else ""
        if tok.startswith("--lambda-qm="):
            return tok.split("=", 1)[1]
    return None


def save_level(rest: list[str]) -> int:
    """The base --save value ('--save N' or '--save=N'); the base default is 2."""
    for i, tok in enumerate(rest):
        if tok == "--save" and i + 1 < len(rest):
            return int(rest[i + 1])
        if tok.startswith("--save="):
            return int(tok.split("=", 1)[1])
    return 2


def lam_folder(lam: str) -> str:
    """lam<lambda_qm> folder name in decimal notation: lam0.00001, lam0.01, lam1, lam100000."""
    return "lam" + np.format_float_positional(float(lam), trim="-")


def default_prediction_dir(model: str, lam: str | None) -> Path:
    """predictions/<model>/<split family>/, with lam<lambda_qm>/ for the concerted models."""
    out = V6 / "predictions" / model / SPLIT_FAMILY
    return out if model in LAMBDA0_MODELS else out / lam_folder(lam)


def model_argv(model: str, rest: list[str]) -> list[str]:
    """Base-model argv of a model: the fixed target sets, lambda 0 where the model has no descriptor loss, and the flags."""
    lam = lambda_qm_value(rest)
    out = list(rest) + TARGETS
    if model in LAMBDA0_MODELS:
        if lam is not None:
            raise SystemExit(f"{model} runs with lambda_qm = 0; do not pass --lambda-qm")
        out += ["--lambda-qm", "0"]
    else:
        if lam is None:
            raise SystemExit(f"{model} needs a lambda_qm (from the start-point rule or --lambda-qm)")
        try:
            positive = float(lam) > 0
        except ValueError:
            positive = False
        if not positive:
            raise SystemExit(f"{model} needs a positive --lambda-qm, got {lam!r}")
    if model in SHUFFLED_TARGET_MODELS:
        out.append("--shuffle-qm-targets")
    if model in ("concerted_bis_only", "concerted_bis_only_shuffled"):
        out.append("--no-mono-qm")
    if model in ("concerted_mono_only", "concerted_mono_only_shuffled"):
        out.append("--no-bis-qm")
    return out


# ============================================================================= start-point rule (per split)
PILOT_LINE = re.compile(r"^joint epoch \[1\] \| train MSE (\S+) MAE \S+ qm_sum (\S+) \|", re.M)


def split_token(argv: list[str]) -> str:
    """The split argument (one family member or the family alias)."""
    tokens = [tok for tok in argv if tok.upper().startswith("SM_")]
    if len(tokens) != 1:
        raise SystemExit(f"give one split: {' / '.join(FAMILY_ALIASES)} or one of {', '.join(FAMILY_SPLITS)}")
    return tokens[0]


def family_members(token: str) -> list[str]:
    if token.lower() in {alias.lower() for alias in FAMILY_ALIASES}:
        return list(FAMILY_SPLITS)
    if token in FAMILY_SPLITS:
        return [token]
    raise SystemExit(f"unknown split {token}: {' / '.join(FAMILY_ALIASES)} or one of {', '.join(FAMILY_SPLITS)}")


def start_point_lambdas(script: Path, argv: list[str]) -> dict[str, float]:
    """lambda_qm* of every split of the run, each from its own one-epoch pilot (concerted_matched, seed 40, separate
    process, --save 0). The other base options of the run are passed on unchanged."""
    token = split_token(argv)
    splits = family_members(token)
    _, rest = pop_option(argv, "--save", True)
    _, rest = pop_option(rest, "--eval-only", False)
    rest = [tok for tok in rest if tok != token]
    start_point_rule.header(splits)
    out = {}
    for split in splits:
        cmd = [sys.executable, str(script), "--model", "concerted_matched", split, *rest,
               "--lambda-qm", f"{start_point_rule.PILOT_LAMBDA:g}", "--save", "0"]
        text = start_point_rule.run_pilot(cmd, {"QM_SEEDS": str(start_point_rule.PILOT_SEED),
                                                "QM_EPOCHS": str(start_point_rule.PILOT_EPOCHS)})
        hits = PILOT_LINE.findall(text)
        if len(hits) != 1:
            raise SystemExit(f"start-point pilot on {split}: expected one epoch-1 line, found {len(hits)}\n{text[-3000:]}")
        mse, qm_sum = hits[0]
        out[split] = start_point_rule.report(split, float(mse) / 100.0 ** 2, float(qm_sum))
    return out


def run_splits_separately(script: Path, user_argv: list[str], lambdas: dict[str, float]) -> None:
    """When the splits of a family alias get different lambda_qm*, train each split in its own process at its value."""
    token = split_token(user_argv)
    print("start-point rule: lambda_qm* differs between the splits, so each split is trained in its own process",
          flush=True)
    failed = []
    for split, lam in lambdas.items():
        cmd = [sys.executable, str(script), *[split if tok == token else tok for tok in user_argv],
               "--lambda-qm", f"{lam:g}"]
        if subprocess.run(cmd).returncode != 0:
            failed.append(split)
    if failed:
        raise SystemExit(f"training failed on {', '.join(failed)}")


def load_base(argv: list[str]):
    sys.argv = [str(BASE), *argv]
    spec = importlib.util.spec_from_file_location("model", BASE)
    m = importlib.util.module_from_spec(spec)
    sys.modules["model"] = m
    spec.loader.exec_module(m)
    return m


# ============================================================================= input_feature / input_feature_molformer
class SliceMLP(nn.Module):
    """MLP that reads the first n entries of the (padded) ligand vector."""

    def __init__(self, m, n_in: int):
        super().__init__()
        self.n_in = n_in
        self.net = m.MLP([n_in, 128, m.D_COND], dropout=m.DROPOUT, activate_last=True)

    def forward(self, x):
        return self.net(x[:, : self.n_in])


def perera_descriptor_features(m, qm_corpora) -> dict[str, torch.Tensor]:
    """Perera ligand canonical SMILES -> 768-d vector whose leading entries are that ligand's z-scored
    descriptors (mono: 28 Kraken delta; bis: 181), the rest zero."""
    features: dict[str, torch.Tensor] = {}
    width = m.D_MODEL
    for src in (m.MONO_QM_SOURCE, m.BIDENTATE_QM_SOURCE):
        table = m.read_qm_table(src)
        cols = m.selected_descriptor_columns(table, src)
        mean, std = qm_corpora[src]["mean"].numpy(), qm_corpora[src]["std"].numpy()
        keys = {m.smiles_inchikey14(s): s for s in table["smiles"] if s}
        for perera in m.perera_smiles_set():
            if perera in set(table["smiles"]):
                row = table.loc[table["smiles"] == perera]
            elif m.qm_cfg(src).match_inchikey and m.smiles_inchikey14(perera) in keys:
                row = table.loc[table["smiles"] == keys[m.smiles_inchikey14(perera)]]
            else:
                continue
            values = row.loc[:, cols].to_numpy(dtype=np.float64)[0]
            if not np.isfinite(values).all():
                raise ValueError(f"{src}: non-finite descriptors for Perera ligand {perera}")
            z = (values - mean) / std
            vec = np.zeros(width, dtype=np.float32)
            vec[: len(z)] = z
            if perera in features:
                raise ValueError(f"ligand {perera} found in both descriptor tables")
            features[perera] = torch.from_numpy(vec)
    n_mono = sum(1 for v in features.values() if float(v[m.n_descriptors(m.MONO_QM_SOURCE):].abs().sum()) == 0)
    print(f"input_feature: {len(features)} Perera ligands ({n_mono} mono x {m.n_descriptors(m.MONO_QM_SOURCE)}, "
          f"{len(features) - n_mono} bis x {m.n_descriptors(m.BIDENTATE_QM_SOURCE)}); MoLFormer ligand embedding replaced",
          flush=True)
    return features


def install_input_feature(m) -> None:
    original_new_model = m._new_model
    original_run_one_seed = m.run_one_seed

    def new_model(device, qm_sources, qm_corpora):
        model = original_new_model(device, qm_sources, qm_corpora)
        model.mono_ligand_mlp = SliceMLP(m, m.n_descriptors(m.MONO_QM_SOURCE)).to(device)
        model.bidentate_ligand_mlp = SliceMLP(m, m.n_descriptors(m.BIDENTATE_QM_SOURCE)).to(device)
        print(f"input_feature: mono ligand MLP {model.mono_ligand_mlp.n_in}->128->{m.D_COND}, "
              f"bis ligand MLP {model.bidentate_ligand_mlp.n_in}->128->{m.D_COND} on raw descriptors", flush=True)
        return model

    def run_one_seed(args, seed, split, *, cache, qm_corpora, **kw):
        features = perera_descriptor_features(m, qm_corpora)
        patched = dict(cache)
        missing = [smi for smi in features if smi not in patched]
        if missing:
            raise ValueError(f"input_feature: Perera ligands not in the encoder cache: {missing[:3]}")
        for smi, vec in features.items():
            patched[smi] = vec.to(next(iter(cache.values())).device)
        empty = m.cache_key("")
        if empty in patched:
            patched[empty] = torch.zeros_like(patched[empty])   # absent ligand: zero vector (masked by m_l anyway)
        return original_run_one_seed(args, seed, split, cache=patched, qm_corpora=qm_corpora, **kw)

    m._new_model = new_model
    m.run_one_seed = run_one_seed


MOLFORMER_CONCAT_STATE: dict = {}
SMOKE_CHECKS = False   # --smoke-checks


def descriptor_slots(m, qm_corpora) -> dict[str, torch.Tensor]:
    """Perera ligand canonical SMILES -> 181-entry slot, cut from input_feature's vector (same descriptors, same z-score)."""
    width = m.n_descriptors(m.BIDENTATE_QM_SOURCE)
    features = perera_descriptor_features(m, qm_corpora)
    print("input_feature_molformer: the line above is input_feature's descriptor function; here the MoLFormer embedding is kept and the descriptors "
          "are appended", flush=True)
    for smi, vec in features.items():
        if float(vec[width:].abs().sum()) != 0.0:
            raise ValueError(f"input_feature_molformer: descriptor vector of {smi} is wider than the {width}-entry slot")
    return {smi: vec[:width].clone() for smi, vec in features.items()}


def smoke_checks(m, original_make_loader, cache, device, seed, frames) -> None:
    """--smoke-checks: compare the input_feature_molformer batches with the single_task batches (every non-ligand input and
    the first 768 ligand entries) and print each ligand's appended descriptor slot, from the loaders the run itself uses."""
    role_names = ("electrophile", "organoboron", "ligand", "base", "solvent", "m_l", "m_b", "m_bi", "labels")
    n_d = m.D_MODEL
    saved = torch.load(str(m.ENCODER_CACHE_PATH), map_location="cpu", weights_only=True)["embeddings"]
    input_feature_vectors = perera_descriptor_features(m, MOLFORMER_CONCAT_STATE["corpora"])
    n_mono = m.n_descriptors(m.MONO_QM_SOURCE)
    n_bis = m.n_descriptors(m.BIDENTATE_QM_SOURCE)
    seen: dict[str, tuple] = {}
    worst = {name: 0.0 for name in role_names if name != "ligand"}
    worst["ligand first 768"] = 0.0
    batches = 0
    for label, frame, shuffle in frames:
        dataset = m.make_role_dataset(frame)
        patched = m.make_loader(dataset, cache, m.BATCH_SIZE, shuffle, seed=seed, device=device)
        plain = original_make_loader(dataset, cache, m.BATCH_SIZE, shuffle, seed=seed, device=device)
        start = 0
        for got, ref in zip(patched, plain):
            batches += 1
            if got[2].shape[1] != n_d + n_bis or ref[2].shape[1] != n_d:
                raise ValueError(f"input_feature_molformer smoke: ligand widths {got[2].shape} / {ref[2].shape}")
            for i, name in enumerate(role_names):
                if name == "ligand":
                    worst["ligand first 768"] = max(worst["ligand first 768"],
                                                    float((got[2][:, :n_d] - ref[2]).abs().max()))
                    continue
                if got[i].dtype != ref[i].dtype or got[i].shape != ref[i].shape:
                    raise ValueError(f"input_feature_molformer smoke: {name} dtype/shape differs")
                worst[name] = max(worst[name], float((got[i] - ref[i]).abs().max()))
            if not shuffle:   # row order = dataset order: keep one row per ligand, with its gate
                for j in range(got[2].shape[0]):
                    smi = dataset.ligands[start + j]
                    if smi not in seen:
                        seen[smi] = (got[2][j].detach().cpu(), float(got[7][j]), float(got[5][j]), label)
                start += got[2].shape[0]
        print(f"input_feature_molformer smoke batches [{label}]: {len(patched)} batches compared with the single_task loader", flush=True)
    print(f"input_feature_molformer smoke: non-ligand inputs vs single_task batch, over {batches} batches (train shuffled, validation, test), max |diff|:",
          flush=True)
    for name, value in worst.items():
        print(f"  {name:18s} {value:.1f}", flush=True)
    print("input_feature_molformer smoke: per ligand, vector vs persistent encoder cache and vs input_feature descriptor vector, max |diff|:", flush=True)
    print(f"  {'ligand':14s} {'kind':5s} {'m_bi':>4s} {'filled':>6s} {'|d| 768':>8s} {'|d| slot':>8s} {'tail':>6s}  first seen in",
          flush=True)
    top768 = top_slot = 0.0
    n_lig = 0
    for smi in sorted(seen, key=lambda s: m.ligand_display_name(s)):
        vec, m_bi, m_l, label = seen[smi]
        name = m.ligand_display_name(smi)
        if not smi:
            emb = cache[m.cache_key("")].float().cpu()
            d768 = float((vec[:n_d] - emb).abs().max())
            tail = float(vec[n_d:].abs().max())
            print(f"  {name:14s} none  {m_bi:4.0f} {0:6d} {d768:8.1e} {'-':>8s} {tail:6.1f}  {label} (m_l {m_l:.0f})", flush=True)
            continue
        n_lig += 1
        filled = n_bis if m_bi > 0.5 else n_mono
        feature_vec = input_feature_vectors[smi]
        kind_filled = n_bis if float(feature_vec[n_mono:].abs().sum()) != 0.0 else n_mono
        if kind_filled != filled:
            raise ValueError(f"input_feature_molformer smoke: {name}: m_bi {m_bi} disagrees with its descriptor width {kind_filled}")
        d768 = float((vec[:n_d] - saved[smi].float()).abs().max())
        d_slot = float((vec[n_d:n_d + filled] - feature_vec[:filled]).abs().max())
        tail = float(vec[n_d + filled:].abs().max()) if filled < n_bis else 0.0
        top768, top_slot = max(top768, d768), max(top_slot, d_slot)
        print(f"  {name:14s} {'bis' if m_bi > 0.5 else 'mono':5s} {m_bi:4.0f} {filled:6d} {d768:8.1e} {d_slot:8.1e} {tail:6.1f}  {label}",
              flush=True)
    print(f"input_feature_molformer smoke: {n_lig} Perera ligands | max |diff| first 768 vs encoder cache file {top768:.1e} | "
          f"max |diff| descriptor slot vs input_feature vector {top_slot:.1e}", flush=True)


def install_input_feature_molformer(m) -> None:
    original_new_model = m._new_model
    original_run_one_seed = m.run_one_seed
    original_make_loader = m.make_loader

    def new_model(device, qm_sources, qm_corpora):
        model = original_new_model(device, qm_sources, qm_corpora)
        model.mono_ligand_mlp = SliceMLP(m, m.D_MODEL + m.n_descriptors(m.MONO_QM_SOURCE)).to(device)
        model.bidentate_ligand_mlp = SliceMLP(m, m.D_MODEL + m.n_descriptors(m.BIDENTATE_QM_SOURCE)).to(device)
        print(f"input_feature_molformer: mono ligand MLP {model.mono_ligand_mlp.n_in}->128->{m.D_COND}, "
              f"bis ligand MLP {model.bidentate_ligand_mlp.n_in}->128->{m.D_COND}", flush=True)
        return model

    def make_loader(dataset, cache, batch_size, shuffle, seed, *, qm=False, device):
        if qm:
            raise RuntimeError("input_feature_molformer runs with lambda 0: no auxiliary loader")
        loader = original_make_loader(dataset, cache, batch_size, shuffle, seed, qm=False, device=device)
        slots = MOLFORMER_CONCAT_STATE["slots"]
        missing = sorted({smi for smi in dataset.ligands if smi and smi not in slots})
        if missing:
            raise ValueError(f"input_feature_molformer: ligands without descriptors: {missing[:3]}")
        empty = torch.zeros(m.n_descriptors(m.BIDENTATE_QM_SOURCE))
        slot_rows = torch.stack([slots[smi] if smi else empty for smi in dataset.ligands]).to(device)
        base_fetch = loader.fetch

        def fetch(rows):
            electrophile, organoboron, ligand, base, solvent, m_l, m_b, m_bi, labels = base_fetch(rows)
            ligand = torch.cat([ligand, slot_rows[rows]], dim=1)
            return electrophile, organoboron, ligand, base, solvent, m_l, m_b, m_bi, labels

        loader.fetch = fetch
        return loader

    def run_one_seed(args, seed, split, *, cache, qm_corpora, **kw):
        MOLFORMER_CONCAT_STATE["slots"] = descriptor_slots(m, qm_corpora)
        MOLFORMER_CONCAT_STATE["corpora"] = qm_corpora
        if SMOKE_CHECKS:
            smoke_checks(m, original_make_loader, cache, kw["device"], seed,
                         (("train", kw["train_df"], True), ("validation", kw["val_df"], False),
                          ("test", kw["test_df"], False)))
        return original_run_one_seed(args, seed, split, cache=cache, qm_corpora=qm_corpora, **kw)

    m._new_model = new_model
    m.make_loader = make_loader
    m.run_one_seed = run_one_seed


# ============================================================================= --save-test-predictions
PRED_PAT = re.compile(r"_(SM_Test\d)_s(\d+)_")


def wrap_evaluate_test(orig, m, out_dir: Path):
    def evaluate_test(model, test_loader, test_set, device, ckpt_path, load_ckpt=True):
        metrics, true, pred = orig(model, test_loader, test_set, device, ckpt_path, load_ckpt=load_ckpt)
        g = PRED_PAT.search(Path(ckpt_path).name)
        if g is None:
            raise RuntimeError(f"cannot read split/seed from checkpoint path {ckpt_path}")
        split, seed = g.group(1), int(g.group(2))
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{split}_s{seed}.npz"
        ligands = np.array([m.ligand_display_name(s) for s in test_set.ligands])
        arrays = {"true": true.detach().cpu().double().numpy(), "pred": pred.detach().cpu().double().numpy(),
                  "ligand": ligands}
        with out.open("xb") as handle:          # never overwrite
            np.savez(handle, **arrays)
        print(f"saved test predictions: {out} (n={len(ligands)}, R2 {metrics['r2']:.4f})", flush=True)
        return metrics, true, pred
    return evaluate_test


# ============================================================================= output check before training
def install_output_check(m, pred_dir: str | None) -> None:
    """Before the first (split, seed) is trained, stop if any checkpoint or prediction file of the run already
    exists (each is written with exclusive creation, so without this check the run would fail after training). Only
    paths are computed; the training is unchanged."""
    original_run_family = m._run_family

    def _run_family(args, family, splits, seeds, *rest, **kw):
        found = []
        for split in splits:
            for seed in seeds:
                if not args.eval_only and m._saves_checkpoint(args.save):
                    found.append(m.default_ckpt_path(args, seed, split))
                if pred_dir:
                    found.append(Path(pred_dir) / f"{split}_s{seed}.npz")
        found = [path for path in found if path.exists()]
        if found:
            raise SystemExit("output files already exist (nothing is overwritten; move them or change the run):\n  "
                             + "\n  ".join(str(path) for path in found))
        return original_run_family(args, family, splits, seeds, *rest, **kw)

    m._run_family = _run_family


# ============================================================================= main
def main() -> None:
    global SMOKE_CHECKS
    script, user_argv = Path(sys.argv[0]).resolve(), list(sys.argv[1:])
    model, argv = pop_model(user_argv)
    pred_dir, argv = pop_option(argv, "--save-test-predictions", True)
    smoke, argv = pop_option(argv, "--smoke-checks", False)
    if smoke and model != "input_feature_molformer":
        raise SystemExit("--smoke-checks is for input_feature_molformer")
    SMOKE_CHECKS = bool(smoke)
    if model not in LAMBDA0_MODELS and lambda_qm_value(argv) is None:   # concerted model: start-point rule per split
        lambdas = start_point_lambdas(script, argv)
        if len(set(lambdas.values())) > 1:
            run_splits_separately(script, user_argv, lambdas)
            return
        argv = [*argv, "--lambda-qm", f"{next(iter(lambdas.values())):g}"]
    if save_level(argv) >= 2 and "--eval-only" not in argv:      # --save 2: every output the analyses read
        if not pred_dir:
            pred_dir = str(default_prediction_dir(model, lambda_qm_value(argv)))

    m = load_base(model_argv(model, argv))
    if pred_dir:
        m.evaluate_test = wrap_evaluate_test(m.evaluate_test, m, Path(pred_dir))
    m.RUN_NAME_BASE = model
    m.CHECKPOINT_DIR = V6 / "checkpoints" / model
    m.LOG_DIR = V6 / "logs" / model / SPLIT_FAMILY
    m._IMPORTED_SOURCE_BYTES[str(Path(__file__).resolve().relative_to(ROOT))] = Path(__file__).read_bytes()
    m._configure_all_descriptor_candidates()
    if model == "input_feature":
        install_input_feature(m)
    elif model == "input_feature_molformer":
        install_input_feature_molformer(m)
    install_output_check(m, pred_dir)
    print(f"{Path(sys.argv[0]).name}: outputs | --save {save_level(argv)} | test predictions {pred_dir or 'off'}",
          flush=True)
    base_sha = hashlib.sha256(BASE.read_bytes()).hexdigest()[:16]
    print(f"{Path(sys.argv[0]).name}: model {model} | splits {', '.join(m.PERERA_SPLITS)} | base {BASE.name} sha256 "
          f"{base_sha} | targets mono delta-28, bis 181 | run name {m.RUN_NAME} | checkpoints {m.CHECKPOINT_DIR} | "
          f"logs {m.LOG_DIR}", flush=True)
    m.main()


if __name__ == "__main__":
    main()
