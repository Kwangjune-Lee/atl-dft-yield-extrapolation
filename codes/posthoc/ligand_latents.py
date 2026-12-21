"""Ligand representations (ligand-MLP outputs, 64-d) of the single_task (lambda = 0), concerted_shuffled, and concerted_matched models, for the
ligand-representation and effective-dimensionality figures.

For every checkpoint checkpoints/<model>/<model>_mdelta_*_<split>_s<seed>_lam*.pt the role-specific ligand MLP is applied to the
cached MoLFormer embeddings of (a) the Perera ligands (mono MLP for monophosphines, bis MLP for bisphosphines) and
(b) the external corpora (Kraken 1,531 monophosphines through the mono MLP; 547 bisphosphines through the bis MLP).
The encoder cache is only read (map_location cpu, never written). Device: QM_DEVICE (default mps, as in training) -- MLP
forward only, no training.
Writes analysis/ligand_latents.npz (float32 arrays keyed '<model>|<split>|s<seed>|<group>', plus 'desc_z|<group>' =
corpus targets z-scored with the corpus statistics) and analysis/ligand_latents_index.csv (row order of every group)."""
from __future__ import annotations
import os, re, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from train_public import load_base, TARGETS, V6   # noqa: E402

MODELS = sys.argv[1:] or ["single_task", "concerted_shuffled", "concerted_matched"]
m = load_base(["SM_All", *TARGETS, "--lambda-qm", "0.01"])
m._configure_all_descriptor_candidates()
MONO, BIS = m.MONO_QM_SOURCE, m.BIDENTATE_QM_SOURCE
device = m.get_device()
print(f"device: {device}", flush=True)

cache = torch.load(str(m.ENCODER_CACHE_PATH), map_location="cpu", weights_only=True)["embeddings"]
def embedding(smi: str) -> torch.Tensor:
    if smi in cache: return cache[smi]
    can = m.canonicalize_smiles(smi)
    if can in cache: return cache[can]
    raise KeyError(f"not in encoder cache: {smi}")

name_by_smi = dict(m.PERERA_LIGAND_SMILES_TO_NAME)
bis_names = {name for name, _tsmi, _kind in m.perera_table_matches(m.read_qm_table(BIS), BIS)}
index_rows, groups = [], {}
per = []
for smi, name in name_by_smi.items():
    try: e = embedding(smi)
    except (KeyError, TypeError): print(f"skip Perera ligand without cached embedding: {name}"); continue
    per.append((name, smi, BIS if name in bis_names else MONO, e))
groups["perera"] = per
for src, g in ((MONO, "corpus_mono"), (BIS, "corpus_bis")):
    smiles, values = m.external_qm_ligand_matrix(src)
    groups[g] = [("", s, src, embedding(s)) for s in smiles]
    groups[g + "_raw"] = torch.from_numpy(values.astype(np.float32))
for g in ("perera", "corpus_mono", "corpus_bis"):
    for i, (name, smi, src, _e) in enumerate(groups[g]):
        index_rows.append(dict(group=g, row=i, name=name, smiles=smi, mlp="bis" if src == BIS else "mono"))
print({g: len(groups[g]) for g in ("perera", "corpus_mono", "corpus_bis")}, flush=True)

out: dict[str, np.ndarray] = {}
PUBLIC_MODELS = ("single_task", "concerted_matched", "concerted_shuffled", "input_feature", "input_feature_molformer",
                 "concerted_bis_only", "concerted_mono_only")
PAT = re.compile(r"^(" + "|".join(PUBLIC_MODELS) + r")_mdelta_.*_(SM_Test\d)_s(\d+)_lam.*\.pt$")
n = 0
for p in sorted((p for d in PUBLIC_MODELS for p in (V6 / "checkpoints" / d).glob(f"{d}_mdelta_*_SM_Test*_s*_lam*.pt")),
                key=lambda p: (PUBLIC_MODELS.index(p.parent.name), p.name)):
    g = PAT.match(p.name)
    if not g or g.group(1) not in MODELS: continue
    model_name, split, seed = g.group(1), g.group(2), int(g.group(3))
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    model = m.ReactionConditionModel(dropout=m.DROPOUT, qm_sources=tuple(ckpt.get("qm_sources", (MONO, BIS))), load_encoder=False)
    model.load_trainable_checkpoint(ckpt); model = model.to(device).eval()
    with torch.no_grad():
        for grp in ("perera", "corpus_mono", "corpus_bis"):
            rows = groups[grp]
            z = None
            for src in (MONO, BIS):
                idx = [i for i, r in enumerate(rows) if r[2] == src]
                if not idx: continue
                emb = torch.stack([rows[i][3] for i in idx]).to(device)
                zz = model.ligand_mlp_for(src)(emb).float().cpu()
                if z is None: z = torch.full((len(rows), zz.shape[1]), float("nan"))
                z[idx] = zz
            out[f"{model_name}|{split}|s{seed}|{grp}"] = z.numpy()
        if n == 0:
            for grp, src in (("corpus_mono", MONO), ("corpus_bis", BIS)):
                out[f"desc_z|{grp}"] = model.scale_descriptors(groups[grp + "_raw"].to(device), source=src).float().cpu().numpy()
    n += 1
print(f"{n} checkpoints exported", flush=True)
OUT = Path(os.environ.get("LATENT_OUT_DIR", V6 / "analysis"))   # override only for a dry run
OUT.mkdir(parents=True, exist_ok=True)
np.savez_compressed(OUT / "ligand_latents.npz", **out)
pd.DataFrame(index_rows).to_csv(OUT / "ligand_latents_index.csv", index=False)
print(f"wrote {OUT}/ligand_latents.npz and ligand_latents_index.csv", flush=True)
