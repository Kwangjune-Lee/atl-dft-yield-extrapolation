"""Per-reaction test predictions from saved public-split checkpoints, without retraining (parity figure).

For every checkpoints/<model>/<model>_mdelta_*_<split>_s<seed>_lam*.pt of the requested models, the checkpoint is loaded into the base
model (frozen encoder not loaded) and applied to the split's test.csv through the base's own make_role_dataset /
make_loader / collect_predictions, using the cached MoLFormer embeddings (encoder cache only read). This is the forward
pass of the base's evaluate_test; checkpoints are found by file pattern, so the source-hash part of the checkpoint
identity does not matter. Writes predictions/<model>/public/<split>_s<seed>.npz (true, pred in yield %, ligand names, test.csv
row order) and prints the recomputed test R2 next to analysis/public_all_runs.csv. Device: QM_DEVICE (default mps).
Usage: python codes/posthoc/test_predictions_from_checkpoints.py [model ...]   (default concerted_matched)"""
from __future__ import annotations
import os, re, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from train_public import SliceMLP, descriptor_slots, load_base, perera_descriptor_features, TARGETS, V6   # noqa: E402

MODELS = [a for a in sys.argv[1:] if not a.startswith("--")] or ["concerted_matched"]
ONLY = os.environ.get("PRED_ONLY", "")           # e.g. "SM_Test1_s40" for a single-checkpoint test
OUT = Path(os.environ.get("PRED_OUT_DIR", V6 / "predictions"))
m = load_base(["SM_All", *TARGETS, "--lambda-qm", "0.01"])
m._configure_all_descriptor_candidates()
# (base has no _configure_pc_targets; run_one_seed only seeds and builds role datasets)
device = m.get_device()
cache = torch.load(str(m.ENCODER_CACHE_PATH), map_location="cpu", weights_only=True)["embeddings"]
qm_corpora = {src: dict(zip(("smiles", "values", "mean", "std"), (*m.external_qm_ligand_matrix(src), *m.external_descriptor_statistics(m.external_qm_ligand_matrix(src)[1], src)[:2])))
              for src in (m.MONO_QM_SOURCE, m.BIDENTATE_QM_SOURCE)}
ref = pd.concat([pd.read_csv(V6 / "analysis" / "public_all_runs.csv"),
                 pd.read_csv(V6 / "analysis" / "public_input_feature_molformer_runs.csv")], ignore_index=True)
PUBLIC_MODELS = ("single_task", "concerted_matched", "concerted_shuffled", "input_feature", "input_feature_molformer",
                 "concerted_bis_only", "concerted_mono_only")
PAT = re.compile(r"^(" + "|".join(PUBLIC_MODELS) + r")_mdelta_.*_(SM_Test\d)_s(\d+)_lam.*\.pt$")
rows = []
for p in sorted((p for d in PUBLIC_MODELS for p in (V6 / "checkpoints" / d).glob(f"{d}_mdelta_*_SM_Test*_s*_lam*.pt")),
                key=lambda p: (PUBLIC_MODELS.index(p.parent.name), p.name)):
    g = PAT.match(p.name)
    if not g or g.group(1) not in MODELS: continue
    model_name, split, seed = g.group(1), g.group(2), int(g.group(3))
    if ONLY and f"{split}_s{seed}" != ONLY: continue
    test_df = pd.read_csv(m.prepared_split_dir(split, seed) / "test.csv")
    test_set = m.make_role_dataset(test_df)
    run_cache = cache
    if model_name == "input_feature":
        patched = dict(cache)
        for smi, vec in perera_descriptor_features(m, qm_corpora).items():
            patched[smi] = vec.to(next(iter(cache.values())).device)
        empty = m.cache_key("")
        if empty in patched:
            patched[empty] = torch.zeros_like(patched[empty])
        run_cache = patched
    loader = m.make_loader(test_set, run_cache, m.BATCH_SIZE, False, seed=seed, device=device)
    if model_name == "input_feature_molformer":
        slots = descriptor_slots(m, qm_corpora)
        empty_slot = torch.zeros(m.n_descriptors(m.BIDENTATE_QM_SOURCE))
        slot_rows = torch.stack([slots[smi] if smi else empty_slot for smi in test_set.ligands]).to(device)
        base_fetch = loader.fetch
        loader.fetch = lambda r_idx, _bf=base_fetch, _sr=slot_rows: (lambda e, o, l, b, s, ml, mb, mbi, y: (e, o, torch.cat([l, _sr[r_idx]], dim=1), b, s, ml, mb, mbi, y))(*_bf(r_idx))
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    model = m.ReactionConditionModel(dropout=m.DROPOUT, qm_sources=tuple(ckpt["qm_sources"]), load_encoder=False)
    if model_name == "input_feature":
        model.mono_ligand_mlp = SliceMLP(m, m.n_descriptors(m.MONO_QM_SOURCE))
        model.bidentate_ligand_mlp = SliceMLP(m, m.n_descriptors(m.BIDENTATE_QM_SOURCE))
    elif model_name == "input_feature_molformer":
        model.mono_ligand_mlp = SliceMLP(m, m.D_MODEL + m.n_descriptors(m.MONO_QM_SOURCE))
        model.bidentate_ligand_mlp = SliceMLP(m, m.D_MODEL + m.n_descriptors(m.BIDENTATE_QM_SOURCE))
    model.load_trainable_checkpoint(ckpt); model = model.to(device).eval()
    preds, labels = m.collect_predictions(model, loader)
    t = (labels * m.YIELD_SCALE).detach().cpu().double().numpy(); pr = (preds * m.YIELD_SCALE).detach().cpu().double().numpy()
    lig = np.array([m.ligand_display_name(s) for s in test_set.ligands])
    lam_sub = OUT / model_name / "public" / "lam0.01"
    flat_sub = OUT / model_name / "public"
    if (lam_sub / f"{split}_s{seed}.npz").is_file() or ("_lam0.01_" in p.name and lam_sub.is_dir() and not (flat_sub / f"{split}_s{seed}.npz").is_file()):
        target_dir = lam_sub
    else:
        target_dir = flat_sub
    target_dir.mkdir(parents=True, exist_ok=True)
    np.savez(target_dir / f"{split}_s{seed}.npz", true=t, pred=pr, ligand=lig)
    r2 = 1 - ((t - pr) ** 2).sum() / ((t - t.mean()) ** 2).sum()
    r_ref = ref[(ref.model == model_name) & (ref.split == split) & (ref.seed == seed)].r2.iloc[0]
    rows.append(dict(model=model_name, split=split, seed=seed, n=len(t), r2_ckpt=r2, r2_csv=r_ref, absdiff=abs(r2 - r_ref)))
    print(f"{model_name} {split} s{seed}: n={len(t)} R2 ckpt {r2:.5f} | csv {r_ref:.5f} | diff {abs(r2 - r_ref):.2e}", flush=True)
d = pd.DataFrame(rows)
print(f"{len(d)} checkpoints | device {device} | max |R2 diff| {d.absdiff.max():.2e}")
