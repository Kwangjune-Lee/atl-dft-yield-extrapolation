"""Placement of each held-out ligand in the ligand latent, relative to the training ligands of its own class (Figs. 4 and 6, Table 1, Table S4b, Fig. S5).
For every split (public SM_Test1-4, Mono-LOLO SM_MonoLOLO_<8 folds>), seed (40-49), held-out ligand of the
split and model (single_task at lambda_qm 0, concerted_shuffled and concerted_matched at lambda_qm* = 0.01):
  the ligand-MLP output (64-d) of the eleven ligands of the yield data is computed from the saved checkpoint on QM_DEVICE (default mps);
  a ligand with two P atoms goes through the bisphosphine MLP, any other through the monophosphine MLP (Mono-LOLO has one MLP).
  Measured-yield similarity r(a, b) = Pearson r between the yields of ligands a and b over the 480 reaction conditions
  (full table = train + validation + test of SM_Test1 seed 40, as in heldout_prediction_tracking.py).
  Training ligands of the same class as the held-out ligand = ligand options in the split's train.csv (that seed) of that class.
  placement               = Spearman correlation, over those training ligands, between minus the latent (Euclidean) distance to the
                            held-out ligand and r(held-out, training ligand); 1 = the latent orders the training ligands exactly by
                            measured-yield similarity. Defined only with at least three training ligands of the class (NaN otherwise).
  placement_msd           = the same Spearman correlation with minus msd(held-out, training ligand) in place of r, where msd(a, b) is
                            the mean over the 480 reaction conditions of the squared difference between the measured yields of a and b
                            (the yield similarity of the manuscript from 2026-12-13: it is the error of predicting one ligand's yields
                            by the other's, so it holds the mean yield, the spread and the order of the yields over the conditions).
                            Added 2026-12-13 as the last column. Every other column and row is unchanged.
  nearest, r_nearest      = training ligand of the class closest in the latent, and its r with the held-out ligand.
  most_similar, r_most_similar = training ligand of the class with the highest r; nearest_is_most_similar = 1 if they coincide.
The other five Kraken subsets in Mono-LOLO (min, max, vburminconf, boltz, all): the same rows for the concerted models trained with those targets, model
concerted_shuffled_<subset> and concerted_matched_<subset>, and the reference rows <subset>_descriptors. The placement column is the
latent-yield correlation of the manuscript, and in the reference rows of the descriptors the descriptor-yield correlation.
tmQMg-L descriptors in Mono-LOLO (Fig. 4, Table 1; tmqmg_electronic, tmqmg_all, tmqmg_steric): the same rows, model concerted_shuffled_<set>,
concerted_matched_<set> and <set>_descriptors (z-scored with the statistics of the 958 corpus ligands).
Held-out descriptor transfer (rho_ZD, Table 1, Figs. 4 and 6), Mono-LOLO only: for the single_task, concerted_shuffled and
concerted_matched models and each of the nine monophosphine descriptor sets (delta, min, max, vburminconf, boltz, all, tmqmg_electronic,
tmqmg_all, tmqmg_steric), placement_descriptors = Spearman correlation, over the seven training monophosphines, between minus the latent distance
to the held-out ligand and minus the distance to it in the z-scored descriptors of that set (the vectors of the <set>_descriptors rows).
The concerted models are those trained with that set, and the single-task model is compared with every set. These rows go to
analysis/heldout_placement_descriptors.csv, so that heldout_placement.csv keeps its rows and columns.
Reference rows (seed -1): the same quantities with the latent replaced by the inputs of the ligand MLP's targets and encoder, i.e.
model delta_descriptors = the 28 Delta descriptors z-scored with the corpus statistics of the model of that evaluation, and
model molformer_embedding = that model's cached MoLFormer embedding (768-d). Evaluation mono_lolo (Mono-LOLO model, its training sets)
and, added 2026-12-09 for Table S4, evaluation public (public model, the training sets of SM_Test1-4; held-out monophosphines only).
Pairs (Fig. S5a): for the 28 pairs of the eight monophosphines, r(a, b) and the Euclidean distance between a and b in the z-scored Delta
descriptors and in the MoLFormer embedding (the two reference inputs above), with the Spearman correlation of minus each distance with r.
Checks: public latents reproduce analysis/ligand_latents.npz (SM_Test3, seed 40, three models).
Writes analysis/heldout_placement.csv, analysis/monophosphine_pair_similarity.csv and analysis/heldout_placement_descriptors.csv and prints
the summaries quoted in the manuscript. Read-only on everything else.
Usage: python codes/posthoc/heldout_placement.py [--out-dir DIR]"""
import functools, itertools, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr
from rdkit import Chem

V6 = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[sys.argv.index("--out-dir") + 1]).resolve() if "--out-dir" in sys.argv else V6 / "analysis"
os.chdir(V6); sys.path.insert(0, str(V6 / "codes"))
SEEDS = tuple(range(40, 50))
MODELS = (("single_task", "lam0"), ("concerted_shuffled", "lam0.01"), ("concerted_matched", "lam0.01"))
PUBLIC = ("SM_Test1", "SM_Test2", "SM_Test3", "SM_Test4")
MONO_FOLDS = ("PtBu3", "PPh3", "AmPhos", "PCy3", "PoTol3", "CataCXiumA", "SPhos", "XPhos")
KEY = ["reactant_1", "reactant_2", "base", "solvent"]

# ---- public model (models/model.py)
from train_public import load_base, TARGETS   # noqa: E402
mp = load_base(["SM_All", *TARGETS, "--lambda-qm", "0.01"]); mp._configure_all_descriptor_candidates()
P_MONO, P_BIS = mp.MONO_QM_SOURCE, mp.BIDENTATE_QM_SOURCE
device = mp.get_device()
NAME = {mp.canonicalize_smiles(s) if s else s: n for s, n in mp.PERERA_LIGAND_SMILES_TO_NAME.items()}
@functools.lru_cache(None)   # the same few SMILES come back for every row of every split
def lig_name(s): return "None" if not s else NAME[mp.canonicalize_smiles(s)]
SMILES = {n: s for s, n in mp.PERERA_LIGAND_SMILES_TO_NAME.items() if n != "None"}
LIGS = list(SMILES)                                     # eleven ligands of the yield data
def n_p(s): return sum(a.GetSymbol() == "P" for a in Chem.MolFromSmiles(s).GetAtoms())
CLASS = {n: ("bis" if n_p(s) == 2 else "mono") for n, s in SMILES.items()}
assert sum(c == "bis" for c in CLASS.values()) == 3, CLASS

def embeddings(path):
    cache = torch.load(str(path), map_location="cpu", weights_only=True)["embeddings"]
    def one(s):
        if s in cache: return cache[s]
        return cache[mp.canonicalize_smiles(s)]
    return torch.stack([one(SMILES[n]) for n in LIGS]).float()
E_pub = embeddings(mp.ENCODER_CACHE_PATH)

def read(p): return pd.read_csv(p, keep_default_na=False)
full = pd.concat([read(V6 / f"data/splits/SM_Test1/seed40/{f}.csv") for f in ("train", "validation", "test")], ignore_index=True)
full["name"] = [lig_name(s) for s in full.ligand]
measured = full.pivot_table(index=KEY, columns="name", values="YIELD", aggfunc="mean")
assert measured.shape == (480, 12), measured.shape
R = measured[LIGS].astype(float).corr()                 # Pearson r over the 480 conditions
Y = measured[LIGS].astype(float)                        # minus the mean squared yield difference over the 480 conditions
MSD = pd.DataFrame({a: {b: float(((Y[a] - Y[b]) ** 2).mean()) for b in LIGS} for a in LIGS})

def ckpt(model_name, split, seed, lam, family_tag="mdelta"):
    tag = "_shufqm" if model_name == "concerted_shuffled" else ""
    hits = sorted((V6 / "checkpoints" / model_name).glob(f"{model_name}_{family_tag}_*{split}_s{seed}_{lam}{tag}_*.pt"))
    assert len(hits) == 1, (model_name, split, seed, lam, hits); return hits[0]

def public_latent(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = mp.ReactionConditionModel(dropout=mp.DROPOUT, qm_sources=tuple(ck.get("qm_sources", (P_MONO, P_BIS))), load_encoder=False)
    model.load_trainable_checkpoint(ck); model = model.to(device).eval()
    with torch.no_grad():
        return {n: model.ligand_mlp_for(P_BIS if CLASS[n] == "bis" else P_MONO)(E_pub[i:i + 1].to(device)).cpu().double().numpy()[0]
                for i, n in enumerate(LIGS)}

def train_ligands(split, seed):
    return sorted({lig_name(s) for s in read(V6 / f"data/splits/{split}/seed{seed}/train.csv").ligand} - {"None"})

def held_out(split):
    test = {lig_name(s) for s in read(V6 / f"data/splits/{split}/seed40/test.csv").ligand} - {"None"}
    return sorted(test - set(train_ligands(split, 40)))

def placement_row(z, h, train):
    """z: name -> vector. Training ligands of the class of h, ranked by latent distance and by measured-yield r."""
    tr = [t for t in train if CLASS[t] == CLASS[h] and t != h]
    d = np.array([np.linalg.norm(z[h] - z[t]) for t in tr]); r = np.array([R.loc[h, t] for t in tr])
    msd = np.array([MSD.loc[h, t] for t in tr])
    row = dict(ligand_class=CLASS[h], n_train_same_class=len(tr))
    if not tr: return row
    nn, best = tr[int(np.argmin(d))], tr[int(np.argmax(r))]
    row.update(placement=float(spearmanr(-d, r)[0]) if len(tr) >= 3 else np.nan, nearest=nn, r_nearest=float(R.loc[h, nn]),
               most_similar=best, r_most_similar=float(R.loc[h, best]), nearest_is_most_similar=int(nn == best),
               placement_msd=float(spearmanr(-d, -msd)[0]) if len(tr) >= 3 else np.nan)
    return row

def descriptor_placement(z, x, h, train):
    """Placement of the manuscript. z, x: name -> vector (latent, z-scored descriptors). Spearman correlation, over the training ligands
    of the class of h, between minus the distance to h in z and minus the distance to h in x (NaN with fewer than three)."""
    tr = [t for t in train if CLASS[t] == CLASS[h] and t != h]
    dl = np.array([np.linalg.norm(z[h] - z[t]) for t in tr]); dd = np.array([np.linalg.norm(x[h] - x[t]) for t in tr])
    return len(tr), (float(spearmanr(-dl, -dd)[0]) if len(tr) >= 3 else np.nan)

# ---- check: public latents against analysis/ligand_latents.npz
ref = np.load(V6 / "analysis/ligand_latents.npz"); idx = read(V6 / "analysis/ligand_latents_index.csv")
per = idx[idx.group == "perera"].reset_index(drop=True)
order = [lig_name(s) for s in per.smiles]
for model_name, lam in MODELS:
    z = public_latent(ckpt(model_name, "SM_Test3", 40, lam))
    diff = np.abs(np.stack([z[n] for n in order]) - ref[f"{model_name}|SM_Test3|s40|perera"]).max()
    print(f"latent check {model_name} SM_Test3 s40: max |diff| {diff:.2e}", flush=True); assert diff < 1e-5

rows = []
for evaluation, splits in (("public", PUBLIC),):
    for split in splits:
        hs = held_out(split)
        for model_name, lam in MODELS:
            for seed in SEEDS:
                z = public_latent(ckpt(model_name, split, seed, lam)); train = train_ligands(split, seed)
                for h in hs:
                    rows.append(dict(evaluation=evaluation, split=split, held_out=h, model=model_name, seed=seed, **placement_row(z, h, train)))
        print(split, hs, flush=True)

# ---- Mono-LOLO model (models/model_mono_lolo.py), one monophosphine ligand MLP
import train_mono_lolo as L   # noqa: E402
argv, targets, _ = L.pop_own_options(["--split", "SM_MonoLOLO_PtBu3", "--qm-targets", "delta", "--seeds", "40", "--epochs", "100",
                                      "--lambda-qm", "0.01", "--device", os.environ.get("QM_DEVICE", "mps")])
ml = L.load_model(argv, "SM_MonoLOLO_PtBu3"); L.configure(ml, targets)
M_SRC = ml.MONO_QM_SOURCE
MONO_LIGS = [n for n in LIGS if CLASS[n] == "mono"]
cache = torch.load(str(ml.ENCODER_CACHE_PATH), map_location="cpu", weights_only=True)["embeddings"]
def lolo_emb(s): return cache[s] if s in cache else cache[ml.canonicalize_smiles(s)]
E_lolo = torch.stack([lolo_emb(SMILES[n]) for n in MONO_LIGS]).float()

def lolo_latent(path, ml=ml):   # ml: the Mono-LOLO model module configured for the descriptor set of the checkpoint
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = ml.ReactionConditionModel(dropout=ml.DROPOUT, qm_sources=tuple(ck.get("qm_sources", (M_SRC,))), load_encoder=False)
    model.load_trainable_checkpoint(ck); model = model.to(ml.get_device()).eval()
    with torch.no_grad(): z = model.ligand_mlp_for(M_SRC)(E_lolo.to(ml.get_device())).cpu().double().numpy()
    return dict(zip(MONO_LIGS, z))

LOLO_Z, LOLO_X = {}, {}   # for descriptor_placement: Mono-LOLO latents by (model, split, seed), z-scored descriptors by descriptor set
for fold in MONO_FOLDS:
    split = f"SM_MonoLOLO_{fold}"; hs = held_out(split); assert len(hs) == 1, (split, hs)
    for model_name, lam in MODELS:
        for seed in SEEDS:
            z = lolo_latent(ckpt(model_name, split, seed, lam, family_tag="delta")); LOLO_Z[(model_name, split, seed)] = z
            rows.append(dict(evaluation="mono_lolo", split=split, held_out=hs[0], model=model_name, seed=seed,
                             **placement_row(z, hs[0], train_ligands(split, seed))))
    print(split, hs, flush=True)

# ---- reference rows: the descriptor targets and the encoder embedding themselves (Mono-LOLO training sets)
smiles_c, values = ml.external_qm_ligand_matrix(M_SRC)
mean, std, _ = ml.external_descriptor_statistics(values, M_SRC)
table = ml.read_monophosphine_table(str(ml.qm_cfg(M_SRC).csv)); cols = ml.selected_descriptor_columns(table, M_SRC)
assert len(cols) == 28, len(cols)
table["name"] = [NAME.get(ml.canonicalize_smiles(s)) if isinstance(s, str) and s else None for s in table.smiles]
P = table.dropna(subset=["name"]).drop_duplicates("name").set_index("name").loc[MONO_LIGS, cols].astype(float).to_numpy()
dz = (P - mean.numpy().astype(np.float64)) / std.numpy().astype(np.float64); LOLO_X["delta"] = dict(zip(MONO_LIGS, dz))
for ref_name, X in (("delta_descriptors", dz), ("molformer_embedding", E_lolo.double().numpy())):
    z = dict(zip(MONO_LIGS, X))
    for fold in MONO_FOLDS:
        split = f"SM_MonoLOLO_{fold}"; h = held_out(split)[0]
        rows.append(dict(evaluation="mono_lolo", split=split, held_out=h, model=ref_name, seed=-1,
                         **placement_row(z, h, train_ligands(split, 40))))
# public splits: the public model's own target statistics and encoder cache (held-out monophosphines; bisphosphines have < 3 training ligands)
_, values_p = mp.external_qm_ligand_matrix(P_MONO)
mean_p, std_p, _ = mp.external_descriptor_statistics(values_p, P_MONO)
table_p = mp.read_monophosphine_table(str(mp.qm_cfg(P_MONO).csv)); cols_p = mp.selected_descriptor_columns(table_p, P_MONO)
assert list(cols_p) == list(cols), (cols_p, cols)
table_p["name"] = [NAME.get(mp.canonicalize_smiles(s)) if isinstance(s, str) and s else None for s in table_p.smiles]
P_p = table_p.dropna(subset=["name"]).drop_duplicates("name").set_index("name").loc[MONO_LIGS, cols_p].astype(float).to_numpy()
dz_p = (P_p - mean_p.numpy().astype(np.float64)) / std_p.numpy().astype(np.float64)
E_pub_mono = E_pub[[LIGS.index(n) for n in MONO_LIGS]].double().numpy()
print("public vs Mono-LOLO reference inputs: max |diff| Delta z", float(np.abs(dz_p - dz).max()),
      "| MoLFormer", float(np.abs(E_pub_mono - E_lolo.double().numpy()).max()), flush=True)
for ref_name, X in (("delta_descriptors", dz_p), ("molformer_embedding", E_pub_mono)):
    z = dict(zip(MONO_LIGS, X))
    for split in PUBLIC:
        for h in held_out(split):
            if CLASS[h] != "mono": continue
            rows.append(dict(evaluation="public", split=split, held_out=h, model=ref_name, seed=-1,
                             **placement_row(z, h, train_ligands(split, 40))))

# ---- Mono-LOLO models trained with the other five Kraken subsets, appended after all other rows
for sub, n_cols in (("min", 28), ("max", 28), ("vburminconf", 28), ("boltz", 78), ("all", 190)):
    argv_s, targets_s, _ = L.pop_own_options(["--split", "SM_MonoLOLO_PtBu3", "--qm-targets", sub, "--seeds", "40", "--epochs", "100",
                                              "--lambda-qm", "0.01", "--device", os.environ.get("QM_DEVICE", "mps")])
    ms_ = L.load_model(argv_s, "SM_MonoLOLO_PtBu3"); L.configure(ms_, targets_s)
    _, values_s = ms_.external_qm_ligand_matrix(M_SRC); mean_s, std_s, _ = ms_.external_descriptor_statistics(values_s, M_SRC)
    table_s = ms_.read_monophosphine_table(str(ms_.qm_cfg(M_SRC).csv)); cols_s = ms_.selected_descriptor_columns(table_s, M_SRC)
    assert len(cols_s) == n_cols and (sub == "all" or all(c.endswith("_" + sub) for c in cols_s)), cols_s
    table_s["name"] = [NAME.get(ms_.canonicalize_smiles(s)) if isinstance(s, str) and s else None for s in table_s.smiles]
    P_s = table_s.dropna(subset=["name"]).drop_duplicates("name").set_index("name").loc[MONO_LIGS, cols_s].astype(float).to_numpy()
    z_s = dict(zip(MONO_LIGS, (P_s - mean_s.numpy().astype(np.float64)) / std_s.numpy().astype(np.float64))); LOLO_X[sub] = z_s
    for fold in MONO_FOLDS:
        split = f"SM_MonoLOLO_{fold}"; h = held_out(split)[0]
        for model_name in ("concerted_shuffled", "concerted_matched"):
            for seed in SEEDS:
                z = lolo_latent(ckpt(model_name, split, seed, "lam0.01", family_tag=sub), ms_); LOLO_Z[(f"{model_name}_{sub}", split, seed)] = z
                rows.append(dict(evaluation="mono_lolo", split=split, held_out=h, model=f"{model_name}_{sub}", seed=seed,
                                 **placement_row(z, h, train_ligands(split, seed))))
        rows.append(dict(evaluation="mono_lolo", split=split, held_out=h, model=f"{sub}_descriptors", seed=-1,
                         **placement_row(z_s, h, train_ligands(split, 40))))
    print("subset", sub, "done", flush=True)

# ---- Mono-LOLO models trained with the tmQMg-L descriptors (Axis 1, Fig. 4 & Table 1): electronic, all and steric sets of the same 958 corpus ligands,
# appended after all other rows. The models are those of codes/train_mono_lolo_tmqmg.py, whose configure() selects the table and the set.
import train_mono_lolo_tmqmg as T   # noqa: E402
cache_t = torch.load(str(T.CACHE), map_location="cpu", weights_only=True)["embeddings"]
E_t = torch.stack([cache_t[SMILES[n]] if SMILES[n] in cache_t else cache_t[ml.canonicalize_smiles(SMILES[n])] for n in MONO_LIGS]).float()
assert float((E_t - E_lolo).abs().max()) == 0.0   # the yield-data ligands have the embeddings of the other Mono-LOLO runs
for sub in ("tmqmg_electronic", "tmqmg_all", "tmqmg_steric"):
    mt = L.load_model(list(argv), "SM_MonoLOLO_PtBu3"); T.configure(mt, (sub,)); src_t = mt.MONO_QM_SOURCE
    _, values_t = mt.external_qm_ligand_matrix(src_t); mean_t, std_t, _ = mt.external_descriptor_statistics(values_t, src_t)
    table_t = mt.read_monophosphine_table(str(mt.qm_cfg(src_t).csv)); cols_t = mt.selected_descriptor_columns(table_t, src_t)
    assert len(values_t) == 958 and len(cols_t) == {"tmqmg_electronic": 23, "tmqmg_all": 32, "tmqmg_steric": 9}[sub], (len(values_t), len(cols_t))
    table_t["name"] = [NAME.get(mt.canonicalize_smiles(s)) if isinstance(s, str) and s else None for s in table_t.smiles]
    P_t = table_t.dropna(subset=["name"]).drop_duplicates("name").set_index("name").loc[MONO_LIGS, cols_t].astype(float).to_numpy()
    z_t = dict(zip(MONO_LIGS, (P_t - mean_t.numpy().astype(np.float64)) / std_t.numpy().astype(np.float64))); LOLO_X[sub] = z_t
    def tmqmg_latent(path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = mt.ReactionConditionModel(dropout=mt.DROPOUT, qm_sources=tuple(ck.get("qm_sources", (src_t,))), load_encoder=False)
        model.load_trainable_checkpoint(ck); model = model.to(mt.get_device()).eval()
        with torch.no_grad(): z = model.ligand_mlp_for(src_t)(E_t.to(mt.get_device())).cpu().double().numpy()
        return dict(zip(MONO_LIGS, z))
    for fold in MONO_FOLDS:
        split = f"SM_MonoLOLO_{fold}"; h = held_out(split)[0]
        for model_name in ("concerted_shuffled", "concerted_matched"):
            for seed in SEEDS:
                z = tmqmg_latent(ckpt(model_name, split, seed, "lam0.01", family_tag=sub)); LOLO_Z[(f"{model_name}_{sub}", split, seed)] = z
                rows.append(dict(evaluation="mono_lolo", split=split, held_out=h, model=f"{model_name}_{sub}", seed=seed,
                                 **placement_row(z, h, train_ligands(split, seed))))
        rows.append(dict(evaluation="mono_lolo", split=split, held_out=h, model=f"{sub}_descriptors", seed=-1,
                         **placement_row(z_t, h, train_ligands(split, 40))))
    print("set", sub, "done", flush=True)

d = pd.DataFrame(rows)
cols_out = ["evaluation", "split", "held_out", "ligand_class", "model", "seed", "n_train_same_class", "placement", "nearest", "r_nearest",
            "most_similar", "r_most_similar", "nearest_is_most_similar", "placement_msd"]
OUT.mkdir(parents=True, exist_ok=True); d[cols_out].to_csv(OUT / "heldout_placement.csv", index=False, float_format="%.6f")
print("wrote", OUT / "heldout_placement.csv", len(d))

# ---- summaries (per seed first, then means)
pd.set_option("display.width", 200)
mono = d[d.ligand_class == "mono"]
print("\nmean placement by evaluation and model (held-out monophosphines):")
print(mono.groupby(["evaluation", "model"]).placement.mean().unstack().round(3))
pv = mono[mono.seed >= 0].pivot_table(index=["evaluation", "split", "held_out", "seed"], columns="model", values="placement")
print("\nruns with placement(matched) > placement(shuffled) / > placement(single-task):")
print(pv.groupby(level="evaluation").apply(lambda g: f"{(g.concerted_matched > g.concerted_shuffled).sum()}/{len(g)}, "
                                                   f"{(g.concerted_matched > g.single_task).sum()}/{len(g)}"))
print("\nnearest training ligand (seed counts), Mono-LOLO:")
print(mono[(mono.evaluation == "mono_lolo") & (mono.seed >= 0)].groupby(["held_out", "model"]).nearest
      .agg(lambda s: dict(s.value_counts())).unstack())
gain = (pv.concerted_matched - pv.concerted_shuffled).groupby(level=["evaluation", "held_out"]).mean().round(6)
# rounded so that exact ties (placement is a multiple of 1/35 or 1/10 for 6 or 5 training ligands) stay ties for spearmanr,
# whether computed here or from the 6-decimal CSV (CataCXium A and XPhos on the public splits: both 12/35)
lolo = read(V6 / "analysis/mono_lolo_per_seed.csv").set_index(["config", "fold"])
sc = [f"seed{s}" for s in SEEDS]
comp_lolo = (lolo.loc["concerted_matched_delta"][sc].astype(float) - lolo.loc["concerted_shuffled_delta"][sc].astype(float)).mean(axis=1)
fold_name = {f: held_out(f"SM_MonoLOLO_{f}")[0] for f in MONO_FOLDS}
g = gain.loc["mono_lolo"]; c = comp_lolo.rename(index=fold_name).loc[g.index]
print("\nMono-LOLO per fold: placement gain (matched - shuffled) and matched-descriptor component")
print(pd.DataFrame({"placement_gain": g.round(3), "matched_descriptor": c.round(3)}))
print(f"Spearman across the 8 folds: {spearmanr(g, c)[0]:.2f}")
byl = read(V6 / "analysis/public_by_ligand_runs.csv"); byl["r2"] = byl.r2.astype(float)
pb = byl[byl.model.isin(["concerted_matched", "concerted_shuffled"])].pivot_table(index=["ligand", "seed"], columns="model", values="r2")
comp_pub = (pb.concerted_matched - pb.concerted_shuffled).groupby(level="ligand").mean()
gp = gain.loc["public"]; cp = comp_pub.loc[gp.index]
print("\npublic splits, held-out monophosphines: placement gain and matched-descriptor component")
print(pd.DataFrame({"placement_gain": gp.round(3), "matched_descriptor": cp.round(3)}))
print(f"Spearman across the 8 held-out monophosphines: {spearmanr(gp, cp)[0]:.2f}")
print("\nreference rows: mean placement")
print(d[d.seed < 0].groupby(["evaluation", "model"]).placement.mean().round(3))
print(d[(d.seed < 0) & (d.evaluation == "public")].pivot_table(index=["split", "held_out"], columns="model", values="placement").round(2))

# ---- Mono-LOLO pairwise yield similarity (-MSD across the 480 shared conditions): latent-yield correlation per model (mean over the eight held-out
# ligands per seed, then mean +- standard deviation over the seeds) and descriptor-yield correlation per descriptor set (mean over the eight)
ml_rows = d[d.evaluation == "mono_lolo"]
print("\nMono-LOLO, yield similarity = minus mean squared yield difference (placement_msd):")
for model_name in ml_rows[ml_rows.seed >= 0].model.unique():
    v = ml_rows[ml_rows.model == model_name].groupby("seed").placement_msd.mean()
    print(f"  latent-yield     {model_name:35s} {v.mean():+.3f} ± {v.std(ddof=1):.3f}")
for model_name in ml_rows[ml_rows.seed < 0].model.unique():
    print(f"  descriptor-yield {model_name:35s} {ml_rows[ml_rows.model == model_name].placement_msd.mean():+.3f}")

# ---- pairs of the eight monophosphines (Fig. S5a): closeness in the two reference inputs vs measured-yield similarity
REF_X = {"delta_descriptors": dict(zip(MONO_LIGS, dz)), "molformer_embedding": dict(zip(MONO_LIGS, E_lolo.double().numpy()))}
pairs = pd.DataFrame([dict(ligand_a=a, ligand_b=b, r_yield=float(R.loc[a, b]),
                           **{f"distance_{k}": float(np.linalg.norm(X[a] - X[b])) for k, X in REF_X.items()})
                      for a, b in itertools.combinations(MONO_LIGS, 2)])
pairs.to_csv(OUT / "monophosphine_pair_similarity.csv", index=False, float_format="%.6f")
print("\nwrote", OUT / "monophosphine_pair_similarity.csv", len(pairs))
print("pairs of the eight monophosphines: Spearman of minus the distance with r(a, b)")
for k in REF_X:
    print(f"  {k}: {spearmanr(-pairs[f'distance_{k}'], pairs.r_yield)[0]:.3f}")
print("  pairs at zero Delta distance:", pairs[pairs.distance_delta_descriptors == 0][["ligand_a", "ligand_b", "r_yield"]].round(3).values.tolist())

# ---- Held-out descriptor transfer rho_ZD (Axis 1, Fig. 4a & Table 1): Mono-LOLO latents against the z-scored descriptors of each set
prow = []
LOLO_HELD = {fold: held_out(f"SM_MonoLOLO_{fold}")[0] for fold in MONO_FOLDS}
LOLO_TRAIN = {(fold, seed): train_ligands(f"SM_MonoLOLO_{fold}", seed) for fold in MONO_FOLDS for seed in SEEDS}   # each train.csv is read once
for sub, x in LOLO_X.items():
    for fold in MONO_FOLDS:
        split = f"SM_MonoLOLO_{fold}"; h = LOLO_HELD[fold]
        for model_name, _lam in MODELS:
            for seed in SEEDS:
                key = model_name if model_name == "single_task" or sub == "delta" else f"{model_name}_{sub}"
                n, v = descriptor_placement(LOLO_Z[(key, split, seed)], x, h, LOLO_TRAIN[(fold, seed)])
                prow.append(dict(evaluation="mono_lolo", split=split, held_out=h, model=model_name, descriptor_set=sub, seed=seed,
                                 n_train_same_class=n, placement_descriptors=v))
dp = pd.DataFrame(prow); assert len(dp) == len(LOLO_X) * len(MONO_FOLDS) * len(MODELS) * len(SEEDS) and (dp.n_train_same_class == 7).all(), (len(dp), dp.n_train_same_class.unique())
dp.to_csv(OUT / "heldout_placement_descriptors.csv", index=False, float_format="%.6f")
print("\nwrote", OUT / "heldout_placement_descriptors.csv", len(dp))
print("placement against the descriptors, Mono-LOLO (mean over the eight held-out ligands per seed, then mean ± standard deviation over the seeds):")
ps = dp.groupby(["descriptor_set", "model", "seed"], sort=False).placement_descriptors.mean().unstack("model")
for sub in LOLO_X:
    q = ps.loc[sub]; up = q.concerted_matched - q.concerted_shuffled
    print(f"  {sub:17s} " + " | ".join(f"{m} {q[m].mean():+.3f} ± {q[m].std(ddof=1):.3f}" for m, _lam in MODELS)
          + f" | matched - shuffled {up.mean():+.3f} ± {up.std(ddof=1):.3f}, positive in {int((up > 0).sum())} of {len(SEEDS)} seeds")
