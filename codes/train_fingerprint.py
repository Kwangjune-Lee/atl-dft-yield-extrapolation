"""Training wrapper for non-transformer fingerprint representations (Morgan ECFP4 2048-bit and MACCS 167-bit)
on Suzuki-Miyaura Mono-LOLO and public splits (SM_Test3).

Thin read-only wrapper over codes/train_mono_lolo.py and codes/train_public.py:
- Keeps the exact architecture (component MLP D_MODEL -> 128 -> 64, GELU, dropout 0.1, yield regressor 256 -> 128 -> 1,
  linear descriptor heads), AdamW (lr=1e-4, weight_decay=0.01), batch size 32, 100 epochs, strict validation yield MSE
  early stopping, seed_everything, and shuffled-target RNG unchanged.
- Replaces only the frozen MoLFormer embedding cache with deterministic RDKit fingerprints (Morgan ECFP4 radius=2
  2048-bit or MACCS keys 167-bit) and sets D_MODEL to the fingerprint dimension (2048 or 167).
- Never touches data/encoder_cache/*.pt and refuses to overwrite existing predictions or checkpoints.

Outputs (--save 2):
  Checkpoints: checkpoints/<model>/<rep>_<model>_...pt
  Predictions:
    Mono-LOLO single_task: predictions/single_task/mono_lolo/<rep>/lam0/SM_MonoLOLO_<fold>_s<seed>.npz
    Mono-LOLO concerted:   predictions/<model>/mono_lolo/<rep>_<target_set>/lam<lam>/SM_MonoLOLO_<fold>_s<seed>.npz
    Public single_task:    predictions/single_task/public/<rep>/SM_Test<k>_s<seed>.npz
    Public concerted:      predictions/<model>/public/<rep>/lam<lam>/SM_Test<k>_s<seed>.npz

Examples (run from the repository root):
    python codes/train_fingerprint.py --pilot-lambda --rep morgan --eval mono_lolo --split SM_MonoLOLO_PtBu3 --qm-targets delta
    python codes/train_fingerprint.py --rep morgan --eval mono_lolo --model concerted_matched --split SM_MonoLOLO_PtBu3 \
        --qm-targets delta --lambda-qm 0.1 --seeds 40,41,42,43,44,45,46,47,48,49 --epochs 100 --save 2 --device mps
    python codes/train_fingerprint.py --rep maccs --eval public --model concerted_shuffled --split SM_Test3 \
        --lambda-qm 0.01 --seeds 40,41,42,43,44,45,46,47,48,49 --epochs 100 --save 2 --device mps
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

FP_DIMS = {"morgan": 2048, "maccs": 167}


def fp_dim(rep: str) -> int:
    return FP_DIMS[rep]


def lam_tag(lam: float) -> str:
    return "lam0" if lam == 0 else "lam" + np.format_float_positional(float(lam), trim="-")


def build_fp_cache(rep: str, smiles_list: list[str], empty_key: str = "*") -> dict[str, torch.Tensor]:
    """Build deterministic float32 RDKit fingerprint dictionary keyed by SMILES."""
    dim = fp_dim(rep)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048) if rep == "morgan" else None
    zero = torch.zeros(dim, dtype=torch.float32)
    cache: dict[str, torch.Tensor] = {}
    for smi in sorted(set(smiles_list)):
        if not smi or smi == empty_key:
            cache[smi] = zero.clone()
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"RDKit failed to parse SMILES: {smi!r}")
        if rep == "morgan":
            arr = gen.GetFingerprintAsNumPy(mol).astype(np.float32, copy=True)
        else:
            arr = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)
        cache[smi] = torch.from_numpy(arr).contiguous()
    if empty_key not in cache:
        cache[empty_key] = zero.clone()
    return cache


def prediction_dir(rep: str, eval_mode: str, model_name: str, target_set: str, lam: float) -> Path:
    if eval_mode == "mono_lolo":
        if model_name == "single_task":
            return ROOT / "predictions" / "single_task" / "mono_lolo" / rep / "lam0"
        return ROOT / "predictions" / model_name / "mono_lolo" / f"{rep}_{target_set}" / lam_tag(lam)
    if model_name == "single_task":
        return ROOT / "predictions" / "single_task" / "public" / rep
    return ROOT / "predictions" / model_name / "public" / rep / lam_tag(lam)


def load_lolo_module(
    rep: str,
    target_set: str,
    model_name: str,
    split: str,
    lam: float,
    seeds: tuple[int, ...],
    epochs: int = 100,
    save: int = 2,
    device: str = "mps",
):
    import train_mono_lolo as tl

    argv = [
        "--lambda-qm", f"{lam:g}",
        "--epochs", str(epochs),
        "--save", str(save),
        "--device", device,
        "--seeds", ",".join(str(s) for s in seeds),
    ]
    if model_name == "concerted_shuffled":
        argv.append("--shuffle-qm-targets")
    m = tl.load_model(argv, split)
    tl.RUN_NAME = f"{rep}_{model_name}"
    if target_set.startswith("tmqmg_"):
        import train_mono_lolo_tmqmg as tm

        tm.configure(m, (target_set,))
    else:
        tl.configure(m, (target_set,))
    for path in (Path(tl.__file__).resolve(), Path(__file__).resolve()):
        m._IMPORTED_SOURCE_BYTES[str(path.relative_to(ROOT))] = path.read_bytes()
    m.D_MODEL = fp_dim(rep)
    m.CHECKPOINT_DIR = ROOT / "checkpoints" / model_name
    m.LOG_DIR = ROOT / "logs" / "fingerprints" / f"{rep}_mono_lolo"
    return m


def load_public_module(
    rep: str,
    model_name: str,
    split: str,
    lam: float,
    seeds: tuple[int, ...],
    epochs: int = 100,
    save: int = 2,
    device: str = "mps",
):
    import train_public as tp

    argv = [split, *tp.TARGETS, "--lambda-qm", f"{lam:g}", "--save", str(save)]
    if model_name == "concerted_shuffled":
        argv.append("--shuffle-qm-targets")
    os.environ["QM_DEVICE"] = device
    os.environ["QM_EPOCHS"] = str(epochs)
    os.environ["QM_SEEDS"] = ",".join(str(s) for s in seeds)
    m = tp.load_base(argv)
    m._configure_all_descriptor_candidates()
    for path in (Path(tp.__file__).resolve(), Path(__file__).resolve()):
        m._IMPORTED_SOURCE_BYTES[str(path.relative_to(ROOT))] = path.read_bytes()
    m.D_MODEL = fp_dim(rep)
    m.CHECKPOINT_DIR = ROOT / "checkpoints" / model_name
    m.LOG_DIR = ROOT / "logs" / "fingerprints" / f"{rep}_public"
    m.RUN_NAME_BASE = f"{rep}_{model_name}_"
    m.RUN_NAME = m.RUN_NAME_BASE + m.target_set_tag()
    prev_argv = sys.argv
    sys.argv = [prev_argv[0], *m._BASE_ARGV]
    try:
        m.PARSED_ARGS = m.parse_args()
    finally:
        sys.argv = prev_argv
    return m


def prepare_lolo_data(m, rep: str, split: str, seeds: tuple[int, ...]):
    unique_smiles: set[str] = set()
    for seed in seeds:
        tr, va, te = m.load_prepared_role_split(split, seed)
        unique_smiles.update(
            m.unique_smiles_from_datasets(m.PereraRoleDataset(tr), m.PereraRoleDataset(va), m.PereraRoleDataset(te))
        )
    qm_sources = m.TABLE_QM_SOURCES
    qm_corpora = {}
    for src in qm_sources:
        smiles, raw_values = m.external_qm_ligand_matrix(src)
        unique_smiles.update(smiles)
        mean, std, n_fit = m.external_descriptor_statistics(raw_values, source=src)
        qm_corpora[src] = {"smiles": smiles, "values": raw_values, "mean": mean, "std": std, "n": n_fit}
    cache = build_fp_cache(rep, list(unique_smiles), empty_key=m.EMPTY_SMILES)
    return qm_sources, qm_corpora, cache


def prepare_public_data(m, rep: str, split: str, seeds: tuple[int, ...]):
    unique_smiles: set[str] = set()
    for seed in seeds:
        tr, va, te = m.load_prepared_role_split(split, seed)
        for df in (tr, va, te):
            ds = m.make_role_dataset(df)
            for col in (ds.electrophiles, ds.organoborons, ds.ligands, ds.bases, ds.solvents):
                unique_smiles.update(m.cache_key(s) for s in col)
    qm_sources = m.TABLE_QM_SOURCES
    qm_corpora = {}
    for src in qm_sources:
        smiles, raw_values = m.external_qm_ligand_matrix(src)
        unique_smiles.update(smiles)
        mean, std, n_fit = m.external_descriptor_statistics(raw_values, source=src)
        qm_corpora[src] = {"smiles": smiles, "values": raw_values, "mean": mean, "std": std, "n": n_fit}
    cache = build_fp_cache(rep, list(unique_smiles), empty_key=m.EMPTY_SMILES)
    return qm_sources, qm_corpora, cache


def run_pilot_lambda(rep: str, eval_mode: str, split: str, target_set: str, device: str) -> float:
    """1-epoch seed-40 start-point rule pilot at lambda_qm = 1e-6 (--save 0)."""
    if eval_mode == "mono_lolo":
        ml = load_lolo_module(rep, target_set, "concerted_matched", split, lam=1e-6, seeds=(40,), epochs=1, save=0, device=device)
        dev = ml.get_device()
        qm_sources, qm_corpora, cache = prepare_lolo_data(ml, rep, split, (40,))
        tr, _, _ = ml.load_prepared_role_split(split, 40)
        ml.seed_everything(40)
        model = ml._new_model(dev, qm_sources, qm_corpora)
        train_loader = ml.make_loader(ml.PereraRoleDataset(tr), cache, ml.BATCH_SIZE, True, seed=40, device=dev)
        qm_loaders = {}
        for idx, src in enumerate(qm_sources):
            b = qm_corpora[src]
            qset = ml.QmLigandDataset(b["smiles"], b["values"], n_desc=ml.n_descriptors(src))
            qbs = ml.qm_batch_size_for_yield_epoch(len(qset), len(train_loader))
            qm_loaders[src] = ml.make_loader(qset, cache, qbs, True, seed=40 + idx + 1, qm=True, device=dev)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=ml.LR, weight_decay=ml.WEIGHT_DECAY)
        ml.seed_everything(40 + 20_000)
        lqm_w = {src: 1e-6 for src in qm_sources}
        c_w = {src: torch.full((ml.n_descriptors(src),), 1.0 / ml.n_descriptors(src), device=dev) for src in qm_sources}
        iters = {src: iter(ldr) for src, ldr in qm_loaders.items()}
        model.train(True)
        sse = 0.0
        n_s = 0
        qm_sum = 0.0
        n_q = 0
        for batch in train_loader:
            qb = {}
            for src in qm_sources:
                qb[src], iters[src] = ml._next_cycling(iters[src], qm_loaders[src])
            loss, pred, labels, per_src, _ = ml._concerted_loss(model, batch, qb, lqm_w, c_w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sse += float((pred.detach() - labels).square().sum())
            n_s += labels.numel()
            qm_sum += sum(float(v.detach()) for v in per_src.values())
            n_q += 1
        ml._release_embedding_cache(cache)
    else:
        mp = load_public_module(rep, "concerted_matched", split, lam=1e-6, seeds=(40,), epochs=1, save=0, device=device)
        dev = mp.get_device()
        qm_sources, qm_corpora, cache = prepare_public_data(mp, rep, split, (40,))
        tr, _, _ = mp.load_prepared_role_split(split, 40)
        mp.seed_everything(40)
        model = mp._new_model(dev, qm_sources, qm_corpora)
        train_loader = mp.make_loader(mp.make_role_dataset(tr), cache, mp.BATCH_SIZE, True, seed=40, device=dev)
        qm_loaders = {}
        for idx, src in enumerate(qm_sources):
            b = qm_corpora[src]
            qset = mp.QmLigandDataset(b["smiles"], b["values"], n_desc=mp.n_descriptors(src))
            qbs = mp.qm_batch_size_for_yield_epoch(len(qset), len(train_loader))
            qm_loaders[src] = mp.make_loader(qset, cache, qbs, True, seed=40 + idx + 1, qm=True, device=dev)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=mp.LR, weight_decay=mp.WEIGHT_DECAY)
        mp.seed_everything(40 + 20_000)
        lqm_w = {src: 1e-6 for src in qm_sources}
        c_w = {src: mp._uniform_weights(mp.n_descriptors(src), dev) for src in qm_sources}
        iters = {src: iter(ldr) for src, ldr in qm_loaders.items()}
        model.train(True)
        sse = 0.0
        n_s = 0
        qm_sum = 0.0
        n_q = 0
        for batch in train_loader:
            qb = {}
            for src in qm_sources:
                qb[src], iters[src] = mp._next_cycling(iters[src], qm_loaders[src])
            loss, _, per_src, (pred, labels) = mp._weighted_inner_loss(model, batch, qb, lqm_w, c_w, return_prediction=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sse += float((pred.detach() - labels).square().sum())
            n_s += labels.numel()
            qm_sum += sum(float(v.detach()) for v in per_src.values())
            n_q += 1
        mp._release_embedding_cache(cache)

    ly = sse / n_s
    lq = qm_sum / n_q
    lam_star = float(10.0 ** math.floor(math.log10(ly / lq)))
    print(
        f"start-point rule | {rep} {eval_mode} {split} ({target_set}) | "
        f"L_yield {ly:.6f} | L_qm {lq:.6f} | L_yield/L_qm {ly / lq:.6f} | lambda_qm* {lam_star:g}",
        flush=True,
    )
    return lam_star


def train_mono_lolo(rep: str, target_set: str, model_name: str, split: str, lam: float, seeds: tuple[int, ...], epochs: int, save: int, device: str) -> None:
    use_lam = 0.0 if model_name == "single_task" else lam
    m = load_lolo_module(rep, target_set, model_name, split, lam=use_lam, seeds=seeds, epochs=epochs, save=save, device=device)
    dev = m.get_device()
    env = m.environment_info()
    qm_sources, qm_corpora, cache = prepare_lolo_data(m, rep, split, seeds)
    pred_dir = prediction_dir(rep, "mono_lolo", model_name, target_set, use_lam)
    if save >= 2:
        pred_dir.mkdir(parents=True, exist_ok=True)
        m.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        m.RUNTIME.save_predictions = str(pred_dir)
    for seed in seeds:
        out_npz = pred_dir / f"{split}_s{seed}.npz"
        if save >= 2 and out_npz.exists():
            raise SystemExit(f"refusing to overwrite existing prediction file: {out_npz}")
        t0 = time.perf_counter()
        tr, va, te = m.load_prepared_role_split(split, seed)
        res = m.run_one_seed(
            m.RUNTIME,
            seed,
            split,
            device=dev,
            env=env,
            cache=cache,
            train_df=tr,
            val_df=va,
            test_df=te,
            qm_sources=qm_sources,
            qm_corpora=qm_corpora,
            frozen_encoder_params=0,
        )
        print(
            f"[DONE] {rep} mono_lolo {target_set} {lam_tag(use_lam)} {split} {model_name} s{seed}: "
            f"R2={res['yield']['r2']:.4f} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
    m._release_embedding_cache(cache)


def train_public(rep: str, model_name: str, split: str, lam: float, seeds: tuple[int, ...], epochs: int, save: int, device: str) -> None:
    use_lam = 0.0 if model_name == "single_task" else lam
    m = load_public_module(rep, model_name, split, lam=use_lam, seeds=seeds, epochs=epochs, save=save, device=device)
    dev = m.get_device()
    env = m.environment_info()
    qm_sources, qm_corpora, cache = prepare_public_data(m, rep, split, seeds)
    pred_dir = prediction_dir(rep, "public", model_name, "delta", use_lam)
    if save >= 2:
        pred_dir.mkdir(parents=True, exist_ok=True)
        m.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        out_npz = pred_dir / f"{split}_s{seed}.npz"
        if save >= 2 and out_npz.exists():
            raise SystemExit(f"refusing to overwrite existing prediction file: {out_npz}")
        t0 = time.perf_counter()
        tr, va, te = m.load_prepared_role_split(split, seed)
        run_args = m.PARSED_ARGS
        run_args.save = save
        res = m.run_one_seed(
            run_args,
            seed,
            split,
            device=dev,
            env=env,
            cache=cache,
            train_df=tr,
            val_df=va,
            test_df=te,
            qm_sources=qm_sources,
            qm_corpora=qm_corpora,
            frozen_encoder_params=0,
        )
        if save >= 2:
            ckpt_path = m.default_ckpt_path(run_args, seed, split)
            model = m._new_model(dev, qm_sources, qm_corpora)
            m.load_checkpoint(ckpt_path, model, dev)
            test_set = m.make_role_dataset(te)
            test_loader = m.make_loader(test_set, cache, m.BATCH_SIZE, False, seed=seed, device=dev)
            with torch.no_grad():
                preds, labels = m.collect_predictions(model, test_loader)
            ligs = [m.ligand_display_name(s) for s in test_set.ligands]
            np.savez(
                out_npz,
                true=(labels * m.YIELD_SCALE).cpu().double().numpy(),
                pred=(preds * m.YIELD_SCALE).cpu().double().numpy(),
                ligand=np.array(ligs),
            )
        print(
            f"[DONE] {rep} public {lam_tag(use_lam)} {split} {model_name} s{seed}: "
            f"R2={res['yield']['r2']:.4f} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
    m._release_embedding_cache(cache)


def main() -> None:
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description="Train Morgan ECFP4 or MACCS fingerprint models on SM Mono-LOLO / Public splits.")
    p.add_argument("--rep", required=True, choices=("morgan", "maccs"))
    p.add_argument("--eval", required=True, choices=("mono_lolo", "public"))
    p.add_argument("--model", default="concerted_matched", choices=("single_task", "concerted_matched", "concerted_shuffled"))
    p.add_argument("--split", required=True, help="e.g., SM_MonoLOLO_PtBu3 or SM_Test3")
    p.add_argument("--qm-targets", default="delta")
    p.add_argument("--lambda-qm", type=float, default=None, help="Omit for single_task (0) or start-point rule pilot.")
    p.add_argument("--pilot-lambda", action="store_true", help="Run only the 1-epoch start-point rule pilot and print lambda_qm*.")
    p.add_argument("--seeds", default="40,41,42,43,44,45,46,47,48,49")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--save", type=int, default=2, choices=(0, 1, 2))
    p.add_argument("--device", default="mps")
    args = p.parse_args()

    if args.pilot_lambda:
        run_pilot_lambda(args.rep, args.eval, args.split, args.qm_targets, args.device)
        return

    if args.model == "single_task":
        if args.lambda_qm is not None and args.lambda_qm != 0.0:
            raise SystemExit("single_task does not accept nonzero --lambda-qm")
        lam = 0.0
    elif args.lambda_qm is None:
        lam = run_pilot_lambda(args.rep, args.eval, args.split, args.qm_targets, args.device)
    else:
        lam = args.lambda_qm

    seeds = tuple(int(x) for x in args.seeds.split(",") if x.strip())
    if args.eval == "mono_lolo":
        train_mono_lolo(args.rep, args.qm_targets, args.model, args.split, lam, seeds, args.epochs, args.save, args.device)
    else:
        train_public(args.rep, args.model, args.split, lam, seeds, args.epochs, args.save, args.device)


if __name__ == "__main__":
    main()
