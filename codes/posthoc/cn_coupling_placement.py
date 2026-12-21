"""Where the error of each model lies and where each held-out aryl halide is placed in the latent (Ahneman C-N coupling).

Reads predictions/<model>/cn_coupling/ and checkpoints/<model>/ of the models trained by codes/run/cn_coupling.sh (whichever exist)
and data/. Runs on MPS.

1. Error of the held-out aryl halide, one value per run (fold, seed). With p the predicted and t the measured yields,
       1 - R2 = mean-yield part + yield-spread part + cell-order part
   mean-yield part   (mean p - mean t)^2 / var t
   yield-spread part [mean (sorted p - sorted t)^2 - (mean p - mean t)^2] / var t     (the two yield distributions, apart from their means)
   cell-order part   [mean (p - t)^2 - mean (sorted p - sorted t)^2] / var t          (which cell has which yield)
   The same parts are also given without dividing by var t (squared percentage points). The fold OMe_Cl has almost no yield
   variance, so its R2 is very negative and dominates the macro R2; the undivided parts and the per-fold table do not have that problem.
2. Placement of the held-out aryl halide among the 14 training aryl halides, in the aryl halide latent (Euclidean distance):
   near3_mean_yield    mean |difference in mean yield| to the 3 nearest training aryl halides (percentage points; lower = better)
   near3_r             mean Pearson r of the yields with the 3 nearest (higher = better)
   placement_mean_yield  Spearman correlation over the 14 between minus the distance and minus |difference in mean yield|
   placement_r         Spearman correlation over the 14 between minus the distance and r
   placement_msd       Spearman correlation over the 14 between minus the distance and minus the mean squared yield difference
                       (-MSD across the 281 complete condition cells, capturing mean level, spread, and condition ordering)
   placement_descriptors  Spearman correlation over the 14 between minus the distance in the latent and minus the distance in the
                       z-scored descriptors (held-out descriptor transfer rho_ZD, matching placement_descriptors in
                       analysis/heldout_placement_descriptors.csv for Mono-LOLO). In the reference
                       rows the latent is replaced by the MoLFormer embedding or the descriptors themselves (the latter gives 1)
   near3_same_halogen, near3_same_ring   share of the 3 nearest that have the halogen / the aryl group of the held-out one
   Mean yields and r use the cells measured with all 15 aryl halides. Reference rows: the MoLFormer embedding (the input) and the z-scored
   descriptors (the targets) in place of the latent, and the average over all 14 training aryl halides (no placement).

    python codes/posthoc/cn_coupling_placement.py [--qm-targets carbon] [--out-dir DIR]
        -> analysis/cn_coupling_error_parts.csv and analysis/cn_coupling_heldout_placement.csv (Fig. 5, Fig. S6, Table 1, and Table S6; a descriptor set other
           than carbon adds _<descriptor set> to both names)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]   # repository root
sys.path.insert(0, str(ROOT / "codes"))
import train_cn_coupling as train  # noqa: E402

TARGETS = sys.argv[sys.argv.index("--qm-targets") + 1] if "--qm-targets" in sys.argv else "carbon"
SEEDS = tuple(range(40, 50))
PARTS = ["mean_yield_part", "yield_spread_part", "cell_order_part"]
CELL = ["ligand", "base", "additive"]

m = train.load_model(["--lambda-qm", "0", "--seeds", "40", "--device", "mps"], "ArylHalide_CF3_Cl")
train.configure(m, TARGETS)
device = m.get_device()
NAMES = list(m.ARYL_HALIDE_NAMES.values())          # 15 aryl halides
SMILES = {n: s for s, n in m.ARYL_HALIDE_NAMES.items()}

# ---- measured yields
data = pd.read_csv(m.DATA_CSV)
table = data.pivot(index=CELL, columns="aryl_halide_name", values="YIELD")[NAMES]
common = table.dropna()
print(f"{len(data):,} reactions | {len(table)} cells, {len(common)} of them measured with all {len(NAMES)} aryl halides")
MEAN = common.mean()
R = common.corr()


def predictions(model: str) -> dict[tuple[str, int], Path]:
    folder = ROOT / "predictions" / model / "cn_coupling"
    files = folder.glob("*.npz") if model == "single_task" else (folder / TARGETS).glob("lam*/*.npz")
    out = {}
    for path in files:
        split, seed = path.stem.rsplit("_s", 1)
        key = (split.removeprefix("ArylHalide_"), int(seed))
        assert key not in out, f"two prediction files for {model} {key}"
        out[key] = path
    return out


def error_parts(p: np.ndarray, t: np.ndarray) -> dict:
    mse = np.mean((p - t) ** 2)
    sorted_mse = np.mean((np.sort(p) - np.sort(t)) ** 2)
    level = (p.mean() - t.mean()) ** 2
    parts = np.array([level, sorted_mse - level, mse - sorted_mse])
    return {"R2": 1 - mse / t.var(), **dict(zip(PARTS, parts / t.var())), **{f"{k}_pp2": v for k, v in zip(PARTS, parts)},
            "mean_yield_predicted": p.mean(), "mean_yield_measured": t.mean()}


# ---- 1. error parts
models = [(name, f) for name in ("single_task", "concerted_shuffled", "concerted_matched") if (f := predictions(name))]
if not models:
    raise SystemExit("no predictions found; train with codes/run/cn_coupling.sh first")
runs = {name: sorted(f) for name, f in models}
for name, keys in runs.items():
    print(f"{name}: {len(keys)} of {len(NAMES) * len(SEEDS)} runs")
rows = []
for name, files in models:
    for (fold, seed), path in files.items():
        z = np.load(path)
        assert set(z["aryl_halide"]) == {fold}
        truth = pd.read_csv(m.prepared_split_dir(f"ArylHalide_{fold}", seed) / "test.csv")["YIELD"].to_numpy()
        assert np.abs(z["true"] - truth).max() < 1e-3, path
        rows.append(dict(model=name, fold=fold, seed=seed, **error_parts(z["pred"], z["true"])))
err = pd.DataFrame(rows)
assert np.allclose(1 - err.R2, err[PARTS].sum(axis=1))


# ---- 2. placement
def placement_row(vectors: dict[str, np.ndarray], h: str) -> dict:
    train_names = [n for n in NAMES if n != h]
    distance = np.array([np.linalg.norm(vectors[h] - vectors[n]) for n in train_names])
    gap = np.array([abs(MEAN[h] - MEAN[n]) for n in train_names])
    r = np.array([R.loc[h, n] for n in train_names])
    msd = np.array([float(np.mean((common[h] - common[n]) ** 2)) for n in train_names])
    near = np.argsort(distance, kind="stable")[:3]
    ring, halogen = h.split("_")
    return dict(near3_mean_yield=gap[near].mean(), near3_r=r[near].mean(), placement_mean_yield=spearmanr(-distance, -gap)[0],
                placement_r=spearmanr(-distance, r)[0],
                near3_same_halogen=np.mean([train_names[i].split("_")[1] == halogen for i in near]),
                near3_same_ring=np.mean([train_names[i].split("_")[0] == ring for i in near]),
                nearest=" ".join(train_names[i] for i in near), placement_msd=spearmanr(-distance, -msd)[0])


cache = torch.load(str(m.ENCODER_CACHE_PATH), map_location="cpu", weights_only=True)["embeddings"]
E = torch.stack([cache[SMILES[n]] for n in NAMES]).float()


def latent(path: Path) -> dict[str, np.ndarray]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = m.ReactionConditionModel(dropout=m.DROPOUT, qm_sources=tuple(ck["qm_sources"]), load_encoder=False)
    model.load_trainable_checkpoint(ck)
    model = model.to(device).eval()
    with torch.no_grad():
        z = model.aryl_halide_mlp(E.to(device)).cpu().double().numpy()
    return dict(zip(NAMES, z))


rows = []
latents = {}   # row index -> latent of that run, for placement_descriptors once the descriptors are read below
for name, files in models:
    # the checkpoints of a model: one per (fold, seed); single_task has a head of its descriptor set (unused), always carbon
    tag = "single_task_carbon" if name == "single_task" else f"{name}_{TARGETS}"
    saved = m.QM_TABLES
    if name == "single_task":
        train.configure(m, "carbon")
    for fold, seed in files:
        hits = sorted((ROOT / "checkpoints" / name).glob(f"{tag}_ArylHalide_{fold}_s{seed}_lam*.pt"))
        assert len(hits) == 1, (name, fold, seed, hits)
        z = latent(hits[0]); latents[len(rows)] = z
        rows.append(dict(model=name, fold=fold, seed=seed, **placement_row(z, fold)))
    m.QM_TABLES = saved
smiles_c, values = m.external_descriptor_matrix()
mean, std, _ = m.external_descriptor_statistics(values, m.DESCRIPTOR_SOURCE)
desc = pd.read_csv(m.DESCRIPTOR_CSV).set_index("smiles")[m.selected_descriptor_names(m.DESCRIPTOR_SOURCE)]
dz = {n: (desc.loc[s].to_numpy(float) - mean.double().numpy()) / std.double().numpy() for n, s in SMILES.items()}


def descriptor_placement(vectors: dict[str, np.ndarray], h: str) -> float:
    train_names = [n for n in NAMES if n != h]
    dl = np.array([np.linalg.norm(vectors[h] - vectors[n]) for n in train_names])
    dd = np.array([np.linalg.norm(dz[h] - dz[n]) for n in train_names])
    return spearmanr(-dl, -dd)[0]


for i, z in latents.items():
    rows[i]["placement_descriptors"] = descriptor_placement(z, rows[i]["fold"])
for ref, vectors in (("molformer_embedding", dict(zip(NAMES, E.double().numpy()))), ("descriptors", dz)):
    rows.extend(dict(model=ref, fold=h, seed=-1, **placement_row(vectors, h), placement_descriptors=descriptor_placement(vectors, h))
                for h in NAMES)
for h in NAMES:
    others = [n for n in NAMES if n != h]
    rows.append(dict(model="all_training_aryl_halides", fold=h, seed=-1, near3_mean_yield=np.mean([abs(MEAN[h] - MEAN[n]) for n in others]),
                     near3_r=R.loc[h, others].mean()))
place = pd.DataFrame(rows)

out = Path(sys.argv[sys.argv.index("--out-dir") + 1]).resolve() if "--out-dir" in sys.argv else ROOT / "analysis"
out.mkdir(exist_ok=True)
suffix = "" if TARGETS == "carbon" else f"_{TARGETS}"   # default ArX_carbon uses unsuffixed filename; all/global append _all/_global
err.to_csv(out / f"cn_coupling_error_parts{suffix}.csv", index=False, float_format="%.6f")
place.to_csv(out / f"cn_coupling_heldout_placement{suffix}.csv", index=False, float_format="%.6f")

# ---- tables: average over the folds for each seed, then mean +- standard deviation over the seeds
pd.set_option("display.width", 220, "display.max_columns", 30)
ORDER = [name for name, _ in models]


def seed_table(frame: pd.DataFrame, columns: list[str], digits: int = 3) -> pd.DataFrame:
    per_seed = frame.groupby(["model", "seed"])[columns].mean()
    text = lambda s: f"{s.mean():.{digits}f} ± {s.std(ddof=1):.{digits}f}" if len(s) > 1 else f"{s.mean():.{digits}f}"   # noqa: E731
    return per_seed.groupby("model").agg(text)


PP2 = [f"{c}_pp2" for c in PARTS]
print("\nerror of the held-out aryl halide, divided by the yield variance of the fold (parts sum to 1 - R2)")
print(seed_table(err, ["R2", *PARTS]).loc[ORDER].T)
print("\nerror of the held-out aryl halide in squared percentage points (parts sum to the mean squared error)")
print(seed_table(err, PP2, 1).loc[ORDER].T)
share = err.groupby("model")[PP2].mean()
print("\nshare of the squared error (%)")
print((100 * share.div(share.sum(axis=1), axis=0)).round(0).loc[ORDER].T)
print("\nmedian R2 over the folds and R2 without OMe_Cl")
print(pd.DataFrame({"median R2": err.groupby(["model", "fold"]).R2.mean().groupby("model").median(),
                    "macro R2 without OMe_Cl": err[err.fold != "OMe_Cl"].groupby("model").R2.mean()}).loc[ORDER].round(3).T)
if len(ORDER) > 1:
    print("\nseed-paired differences in squared percentage points (negative = smaller error)")
    per = err.groupby(["model", "seed"])[PP2].mean()
    for a, b in (("concerted_shuffled", "single_task"), ("concerted_matched", "concerted_shuffled"), ("concerted_matched", "single_task")):
        if a in ORDER and b in ORDER:
            d = (per.loc[a] - per.loc[b]).dropna()
            print(f"  {a} - {b}: " + " | ".join(f"{c.removesuffix('_part_pp2')} {d[c].mean():+.1f} ± {d[c].std(ddof=1):.1f}" for c in PP2))
COLS = ["near3_mean_yield", "near3_r", "placement_mean_yield", "placement_r", "near3_same_halogen", "near3_same_ring", "placement_msd",
        "placement_descriptors"]
print("\nplacement")
refs = ["molformer_embedding", "descriptors", "all_training_aryl_halides"]
print(seed_table(place, COLS).loc[[*ORDER, *refs]].T)
print("\nper held-out aryl halide (mean over the seeds)")
wide = pd.concat({"|mean-yield error| (pp)": (err.assign(e=(err.mean_yield_predicted - err.mean_yield_measured).abs())
                                             .pivot_table(index="fold", columns="model", values="e")),
                  "near3_mean_yield (pp)": place[place.model.isin(ORDER)].pivot_table(index="fold", columns="model", values="near3_mean_yield"),
                  "R2": err.pivot_table(index="fold", columns="model", values="R2")}, axis=1).reindex(NAMES).dropna(how="all")
print(wide.round(2).to_string())
