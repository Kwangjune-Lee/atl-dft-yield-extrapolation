"""Prospective (zero-leakage) estimation of representation-relative alignment surplus (Delta-rho).

Evaluates two strictly training-only prospective estimators that never touch held-out reaction yields:
  1. In-train (zero-retraining): computes rho_DY^train and rho_ZY^in-train among training molecules
     using existing 10-seed Yield-only checkpoints (seeds 40-49). Demonstrates that training-set
     memorization inflates rho_ZY^in-train (~0.76-0.84) across all representations, breaking
     between-representation discrimination.
  2. Nested inner-CV (Yield-only inner-LOLO / inner-LOAO, zero DFT training): for each outer fold h,
     runs leave-one-molecule-out CV of the Yield-only baseline strictly inside the training set T_h
     across 3 uniform deterministic seeds (40, 41, 42):
       - SM Mono-LOLO (MoLFormer, MACCS, Morgan_ECFP4): all C(8,2) = 28 unordered pairs x 3 seeds = 252 runs
       - C-N LOAO (MoLFormer): all C(15,2) = 105 unordered pairs x 3 seeds = 315 runs
       - SM Public splits (Test1-Test4, MoLFormer): 6+5+7+6 = 24 training-mono holdouts x 3 seeds = 72 runs
     Total: 639 Yield-only models (zero external DFT corpus or held-out yields used).

Writes three CSV files into analysis/ (or --out-dir):
  - prospective_alignment_summary.csv   : all 14 primary configurations (post-hoc, in-train, nested inner-CV)
  - prospective_alignment_per_fold.csv  : fold-by-fold nested inner-CV estimates across 8 SM + 15 C-N folds
  - prospective_alignment_public.csv    : strictly prospective Test1-Test4 training-monophosphine estimates

Usage (from the repository root):
    python codes/posthoc/prospective_alignment.py [--device mps] [--workers 8] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from scipy.stats import spearmanr

V6 = Path(__file__).resolve().parents[2]
os.chdir(V6)
sys.path.insert(0, str(V6 / "codes"))

import train_cn_coupling as tcn  # noqa: E402
import train_fingerprint as tfp  # noqa: E402
import train_mono_lolo as L  # noqa: E402
import train_mono_lolo_tmqmg as T  # noqa: E402

SEEDS_SAVED = tuple(range(40, 50))
SEEDS_INNER = (40, 41, 42)
MONO_FOLDS = ("PtBu3", "PPh3", "AmPhos", "PCy3", "PoTol3", "CataCXiumA", "SPhos", "XPhos")
FOLD_TO_LIG = {
    "PtBu3": "P(tBu)3",
    "PPh3": "P(Ph)3",
    "AmPhos": "AmPhos",
    "PCy3": "P(Cy)3",
    "PoTol3": "P(o-Tol)3",
    "CataCXiumA": "CataCXium A",
    "SPhos": "SPhos",
    "XPhos": "XPhos",
}
KEY_SM = ["reactant_1", "reactant_2", "base", "solvent"]
SM_TARGETS = (
    "tmqmg_steric", "delta", "max", "all", "boltz",
    "vburminconf", "tmqmg_all", "min", "tmqmg_electronic",
)
CN_TARGETS = (("carbon", "ArX_carbon"), ("all", "ArX_all"), ("global", "ArX_global"))


class MLP(nn.Module):
    """Exact MLP specification of model_mono_lolo.py / model_cn_coupling.py."""

    def __init__(self, sizes: list[int], dropout: float = 0.1, activate_last: bool = False):
        super().__init__()
        layers: list[nn.Module] = []
        n = len(sizes) - 1
        for i in range(n):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < n - 1 or activate_last:
                layers.append(nn.GELU())
                layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class YieldOnlySM(nn.Module):
    def __init__(self, d_in: int, dropout: float = 0.1):
        super().__init__()
        self.e1 = MLP([d_in, 128, 64], dropout, activate_last=True)
        self.e2 = MLP([d_in, 128, 64], dropout, activate_last=True)
        self.lig = MLP([d_in, 128, 64], dropout, activate_last=True)
        self.base = MLP([d_in, 128, 64], dropout, activate_last=True)
        self.solv = MLP([d_in, 128, 64], dropout, activate_last=True)
        self.rxn = MLP([256, 128, 64], dropout, activate_last=True)
        self.head = MLP([256, 128, 1], dropout, activate_last=False)

    def forward(self, r1, r2, lg, bs, sv, ml_m, mb_m):
        z1, z2 = self.e1(r1), self.e2(r2)
        zl, zb, zs = self.lig(lg), self.base(bs), self.solv(sv)
        rxn = self.rxn(torch.cat([z1, z2, (z1 - z2).abs(), z1 * z2], dim=-1))
        cdt = zs + ml_m.unsqueeze(-1) * zl + mb_m.unsqueeze(-1) * zb
        return self.head(torch.cat([rxn, cdt, (rxn - cdt).abs(), rxn * cdt], dim=-1)).squeeze(-1)


class YieldOnlyCN(nn.Module):
    def __init__(self, d_in: int, dropout: float = 0.1):
        super().__init__()
        self.arx = MLP([d_in, 128, 64], dropout, activate_last=True)
        self.amine = MLP([d_in, 128, 64], dropout, activate_last=True)
        self.lig = MLP([d_in, 128, 64], dropout, activate_last=True)
        self.base = MLP([d_in, 128, 64], dropout, activate_last=True)
        self.add = MLP([d_in, 128, 64], dropout, activate_last=True)
        self.rxn = MLP([256, 128, 64], dropout, activate_last=True)
        self.head = MLP([256, 128, 1], dropout, activate_last=False)

    def forward(self, ax, am, lg, bs, ad):
        zx, zn = self.arx(ax), self.amine(am)
        zl, zb, za = self.lig(lg), self.base(bs), self.add(ad)
        rxn = self.rxn(torch.cat([zx, zn, (zx - zn).abs(), zx * zn], dim=-1))
        cdt = za + zl + zb
        return self.head(torch.cat([rxn, cdt, (rxn - cdt).abs(), rxn * cdt], dim=-1)).squeeze(-1)


_G: dict = {}


def _init_worker(shared: dict, device_str: str) -> None:
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    dev = torch.device(device_str)
    _G["device"] = dev
    sm_dev = {}
    for rkey, pack in shared["sm"].items():
        d = pack["mono_data"]
        sm_dev[rkey] = dict(
            E_table=pack["E_table"].to(dev),
            E_mono=pack["E_mono"].to(dev),
            mono_data=dict(
                cols=d["cols"].to(dev),
                ml_m=d["ml_m"].to(dev),
                mb_m=d["mb_m"].to(dev),
                y=d["y"].to(dev),
                lig_name=d["lig_name"],
            ),
        )
    cn = shared["cn"]
    _G["sm"] = sm_dev
    _G["cn"] = dict(
        E_table=cn["E_table"].to(dev),
        E_arx=cn["E_arx"].to(dev),
        cols=cn["cols"].to(dev),
        y=cn["y"].to(dev),
        arx_name=cn["arx_name"],
    )


def _train_sm_job(job: tuple) -> tuple:
    rep_key, exclude_ligs, seed, is_public, split_tag = job
    dev = _G["device"]
    pack = _G["sm"][rep_key]
    data = pack["mono_data"]
    mask = ~np.isin(data["lig_name"], list(exclude_ligs))
    idx_all = np.nonzero(mask)[0]
    n = len(idx_all)

    rng = np.random.default_rng(seed + 61_000)
    perm = idx_all[rng.permutation(n)]
    nv = int(round(0.1 * n))
    va_i = torch.from_numpy(perm[:nv]).to(dev)
    tr_i = torch.from_numpy(perm[nv:]).to(dev)

    E_tab = pack["E_table"]
    c = data["cols"]
    ml_m, mb_m, y = data["ml_m"], data["mb_m"], data["y"]

    r1_tr, r2_tr, lg_tr, bs_tr, sv_tr = E_tab[c[tr_i, 0]], E_tab[c[tr_i, 1]], E_tab[c[tr_i, 2]], E_tab[c[tr_i, 3]], E_tab[c[tr_i, 4]]
    ml_tr, mb_tr, y_tr = ml_m[tr_i], mb_m[tr_i], y[tr_i]
    r1_va, r2_va, lg_va, bs_va, sv_va = E_tab[c[va_i, 0]], E_tab[c[va_i, 1]], E_tab[c[va_i, 2]], E_tab[c[va_i, 3]], E_tab[c[va_i, 4]]
    ml_va, mb_va, y_va = ml_m[va_i], mb_m[va_i], y[va_i]

    torch.manual_seed(seed)
    if dev.type == "mps":
        torch.mps.manual_seed(seed)
    model = YieldOnlySM(d_in=E_tab.shape[1], dropout=0.1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)

    best_v = float("inf")
    best_lig_sd = None
    ntr = len(tr_i)
    gen = torch.Generator().manual_seed(seed + 20_000)
    for _ in range(100):
        model.train()
        order = torch.randperm(ntr, generator=gen).to(dev)
        for start in range(0, ntr, 32):
            b = order[start : start + 32]
            opt.zero_grad(set_to_none=True)
            pred = model(r1_tr[b], r2_tr[b], lg_tr[b], bs_tr[b], sv_tr[b], ml_tr[b], mb_tr[b])
            F.mse_loss(pred, y_tr[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vp = model(r1_va, r2_va, lg_va, bs_va, sv_va, ml_va, mb_va)
            vl = float(F.mse_loss(vp, y_va).item())
            if vl < best_v:
                best_v = vl
                best_lig_sd = {k: v.detach().clone() for k, v in model.lig.state_dict().items()}

    model.lig.load_state_dict(best_lig_sd)
    model.eval()
    with torch.no_grad():
        z_mono = model.lig(pack["E_mono"]).detach().cpu().double().numpy()
    return (rep_key, exclude_ligs, seed, is_public, split_tag, z_mono)


def _train_cn_job(job: tuple) -> tuple:
    exclude_pair, seed = job
    dev = _G["device"]
    pack = _G["cn"]
    mask = ~np.isin(pack["arx_name"], list(exclude_pair))
    idx_all = np.nonzero(mask)[0]
    n = len(idx_all)

    rng = np.random.default_rng(seed + 61_000)
    perm = idx_all[rng.permutation(n)]
    nv = int(round(0.1 * n))
    va_i = torch.from_numpy(perm[:nv]).to(dev)
    tr_i = torch.from_numpy(perm[nv:]).to(dev)

    E_tab = pack["E_table"]
    c = pack["cols"]
    y = pack["y"]

    x0_tr, x1_tr, x2_tr, x3_tr, x4_tr = E_tab[c[tr_i, 0]], E_tab[c[tr_i, 1]], E_tab[c[tr_i, 2]], E_tab[c[tr_i, 3]], E_tab[c[tr_i, 4]]
    y_tr = y[tr_i]
    x0_va, x1_va, x2_va, x3_va, x4_va = E_tab[c[va_i, 0]], E_tab[c[va_i, 1]], E_tab[c[va_i, 2]], E_tab[c[va_i, 3]], E_tab[c[va_i, 4]]
    y_va = y[va_i]

    torch.manual_seed(seed)
    if dev.type == "mps":
        torch.mps.manual_seed(seed)
    model = YieldOnlyCN(d_in=E_tab.shape[1], dropout=0.1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)

    best_v = float("inf")
    best_arx_sd = None
    ntr = len(tr_i)
    gen = torch.Generator().manual_seed(seed + 20_000)
    for _ in range(100):
        model.train()
        order = torch.randperm(ntr, generator=gen).to(dev)
        for start in range(0, ntr, 32):
            b = order[start : start + 32]
            opt.zero_grad(set_to_none=True)
            pred = model(x0_tr[b], x1_tr[b], x2_tr[b], x3_tr[b], x4_tr[b])
            F.mse_loss(pred, y_tr[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vp = model(x0_va, x1_va, x2_va, x3_va, x4_va)
            vl = float(F.mse_loss(vp, y_va).item())
            if vl < best_v:
                best_v = vl
                best_arx_sd = {k: v.detach().clone() for k, v in model.arx.state_dict().items()}

    model.arx.load_state_dict(best_arx_sd)
    model.eval()
    with torch.no_grad():
        z_arx = model.arx(pack["E_arx"]).detach().cpu().double().numpy()
    return (exclude_pair, seed, z_arx)


def spearman_against(vecs: dict[str, np.ndarray], msd: dict[str, dict[str, float]], target: str, refs: list[str]) -> float:
    d = np.array([np.linalg.norm(vecs[target] - vecs[r]) for r in refs])
    m = np.array([msd[target][r] for r in refs])
    return float(spearmanr(-d, -m)[0])


def row_spearman_on_set(vecs: dict[str, np.ndarray], msd: dict[str, dict[str, float]], subset: list[str]) -> float:
    return float(np.mean([spearman_against(vecs, msd, a, [b for b in subset if b != a]) for a in subset]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=V6 / "analysis")
    args = parser.parse_args()
    if args.device == "mps":
        assert torch.backends.mps.is_available(), "Apple MPS is unavailable"
    dev_main = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    summary = pd.read_csv(V6 / "analysis/unified_pooled_r2_summary.csv")

    # =========================================================================
    # 1. Load Perera Suzuki-Miyaura data, descriptors, and cached embeddings
    # =========================================================================
    argv, targets, _ = L.pop_own_options([
        "--split", "SM_MonoLOLO_PtBu3", "--qm-targets", "delta",
        "--seeds", "40", "--epochs", "100", "--lambda-qm", "0.0", "--device", "cpu",
    ])
    ml = L.load_model(argv, "SM_MonoLOLO_PtBu3")
    L.configure(ml, targets)
    M_SRC = ml.MONO_QM_SOURCE
    name_map = {ml.canonicalize_smiles(s) if s else s: n for s, n in ml.PERERA_LIGAND_SMILES_TO_NAME.items()}
    smiles_map = {n: s for s, n in ml.PERERA_LIGAND_SMILES_TO_NAME.items() if n != "None"}
    mono_ligs = [n for n, s in smiles_map.items() if sum(a.GetSymbol() == "P" for a in Chem.MolFromSmiles(s).GetAtoms()) == 1]

    full_sm = pd.concat(
        [pd.read_csv(V6 / f"data/splits/SM_Test1/seed40/{fn}.csv", keep_default_na=False) for fn in ("train", "validation", "test")],
        ignore_index=True,
    )
    full_sm["lig_name"] = ["None" if not s else name_map[ml.canonicalize_smiles(s)] for s in full_sm.ligand]
    Y_sm = full_sm.pivot_table(index=KEY_SM, columns="lig_name", values="YIELD", aggfunc="mean")[mono_ligs].astype(float)
    msd_sm = {a: {b: float(((Y_sm[a] - Y_sm[b]) ** 2).mean()) for b in mono_ligs} for a in mono_ligs}
    mono_df = full_sm[full_sm["lig_name"].isin(mono_ligs)].reset_index(drop=True)

    SM_D: dict[str, dict[str, np.ndarray]] = {}
    for sub in SM_TARGETS:
        if sub.startswith("tmqmg"):
            m_ = L.load_model(list(argv), "SM_MonoLOLO_PtBu3")
            T.configure(m_, (sub,))
            src = m_.MONO_QM_SOURCE
        else:
            av, tg, _ = L.pop_own_options([
                "--split", "SM_MonoLOLO_PtBu3", "--qm-targets", sub,
                "--seeds", "40", "--epochs", "100", "--lambda-qm", "0.01", "--device", "cpu",
            ])
            m_ = L.load_model(av, "SM_MonoLOLO_PtBu3")
            L.configure(m_, tg)
            src = M_SRC
        _, vals = m_.external_qm_ligand_matrix(src)
        mu, sd, _ = m_.external_descriptor_statistics(vals, src)
        tbl = m_.read_monophosphine_table(str(m_.qm_cfg(src).csv))
        cols = m_.selected_descriptor_columns(tbl, src)
        tbl["name"] = [name_map.get(m_.canonicalize_smiles(s)) if isinstance(s, str) and s else None for s in tbl.smiles]
        P = tbl.dropna(subset=["name"]).drop_duplicates("name").set_index("name").loc[mono_ligs, cols].astype(float).to_numpy()
        SM_D[sub] = dict(zip(mono_ligs, (P - mu.numpy().astype(float)) / sd.numpy().astype(float)))

    def encode_sm_table(cache_dict: dict[str, torch.Tensor], df: pd.DataFrame):
        uniq = list(cache_dict.keys())
        idx_of = {k: i for i, k in enumerate(uniq)}
        E_table = torch.stack([cache_dict[k].float() for k in uniq])
        cols = np.zeros((len(df), 5), dtype=np.int64)
        for ci, col in enumerate(("reactant_1", "reactant_2", "ligand", "base", "solvent")):
            for ri, s in enumerate(df[col]):
                k = ml.EMPTY_SMILES if not s else ml.canonicalize_smiles(s)
                cols[ri, ci] = idx_of[k] if k in idx_of else idx_of[s]
        ml_m = torch.tensor([0.0 if not s else 1.0 for s in df["ligand"]], dtype=torch.float32)
        mb_m = torch.tensor([0.0 if not s else 1.0 for s in df["base"]], dtype=torch.float32)
        y = torch.tensor(df["YIELD"].to_numpy(float) / 100.0, dtype=torch.float32)
        return E_table, dict(cols=torch.from_numpy(cols), ml_m=ml_m, mb_m=mb_m, y=y, lig_name=df["lig_name"].to_numpy())

    sm_shared = {}
    mol_cache = torch.load(str(ml.ENCODER_CACHE_PATH), map_location="cpu", weights_only=True)["embeddings"]
    E_tab_mol, mono_data_mol = encode_sm_table(mol_cache, mono_df)
    E_mono_mol = torch.stack([mol_cache[ml.canonicalize_smiles(smiles_map[n])].float() for n in mono_ligs])
    sm_shared["MoLFormer"] = dict(E_table=E_tab_mol, mono_data=mono_data_mol, E_mono=E_mono_mol)

    all_sm_smiles = sorted({
        ml.EMPTY_SMILES if not s else ml.canonicalize_smiles(s)
        for c in ("reactant_1", "reactant_2", "ligand", "base", "solvent")
        for s in full_sm[c]
    })
    for rep, rkey in (("maccs", "MACCS"), ("morgan", "Morgan_ECFP4")):
        fpc = tfp.build_fp_cache(rep, [s for s in all_sm_smiles if s != ml.EMPTY_SMILES], empty_key=ml.EMPTY_SMILES)
        E_tab_fp, mono_data_fp = encode_sm_table(fpc, mono_df)
        E_mono_fp = torch.stack([fpc[ml.canonicalize_smiles(smiles_map[n])].float() for n in mono_ligs])
        sm_shared[rkey] = dict(E_table=E_tab_fp, mono_data=mono_data_fp, E_mono=E_mono_fp)

    # =========================================================================
    # 2. Load Ahneman C-N data, descriptors, and cached embeddings
    # =========================================================================
    m_cn = tcn.load_model(["--lambda-qm", "0", "--seeds", "40", "--device", "cpu"], "ArylHalide_CF3_Cl")
    tcn.configure(m_cn, "carbon")
    CN_NAMES = list(m_cn.ARYL_HALIDE_NAMES.values())
    CN_SMILES = {n: s for s, n in m_cn.ARYL_HALIDE_NAMES.items()}
    cn_df = pd.read_csv(m_cn.DATA_CSV, keep_default_na=False)
    cn_common = cn_df.pivot(index=["ligand", "base", "additive"], columns="aryl_halide_name", values="YIELD")[CN_NAMES].dropna()
    msd_cn = {a: {b: float(np.mean((cn_common[a] - cn_common[b]) ** 2)) for b in CN_NAMES} for a in CN_NAMES}

    CN_D = {}
    for tname, label in CN_TARGETS:
        tcn.configure(m_cn, tname)
        _, vals = m_cn.external_descriptor_matrix()
        mu, sd, _ = m_cn.external_descriptor_statistics(vals, m_cn.DESCRIPTOR_SOURCE)
        desc = pd.read_csv(m_cn.DESCRIPTOR_CSV).set_index("smiles")[m_cn.selected_descriptor_names(m_cn.DESCRIPTOR_SOURCE)]
        CN_D[label] = {n: (desc.loc[s].to_numpy(float) - mu.double().numpy()) / sd.double().numpy() for n, s in CN_SMILES.items()}

    tcn.configure(m_cn, "carbon")
    cn_cache = torch.load(str(m_cn.ENCODER_CACHE_PATH), map_location="cpu", weights_only=True)["embeddings"]
    cn_uniq = list(cn_cache.keys())
    cn_idx = {k: i for i, k in enumerate(cn_uniq)}
    E_tab_cn = torch.stack([cn_cache[k].float() for k in cn_uniq])
    cn_cols = np.zeros((len(cn_df), 5), dtype=np.int64)
    for ci, col in enumerate(("aryl_halide", "amine", "ligand", "base", "additive")):
        for ri, s in enumerate(cn_df[col]):
            k = m_cn.EMPTY_SMILES if not s else s
            cn_cols[ri, ci] = cn_idx[k] if k in cn_idx else cn_idx[m_cn.canonicalize_smiles(s)]
    E_arx = torch.stack([cn_cache[CN_SMILES[n]].float() for n in CN_NAMES])
    cn_shared = dict(
        E_table=E_tab_cn,
        cols=torch.from_numpy(cn_cols),
        y=torch.tensor(cn_df["YIELD"].to_numpy(float) / 100.0, dtype=torch.float32),
        arx_name=cn_df["aryl_halide_name"].to_numpy(),
        E_arx=E_arx,
    )

    # =========================================================================
    # 3. Part A: In-train (zero-retraining) rho_ZY on saved 10-seed checkpoints
    # =========================================================================
    print(f"Part A: Computing in-train rho_ZY on saved 10-seed Yield-only checkpoints ({args.device})...", flush=True)
    in_train_zy = {}  # (dataset, rep) -> 10-seed mean across folds
    # SM MoLFormer
    vals_in = []
    E_mono_mol_dev = E_mono_mol.to(dev_main)
    for f in MONO_FOLDS:
        h = FOLD_TO_LIG[f]
        tr = [n for n in mono_ligs if n != h]
        for s in SEEDS_SAVED:
            hits = sorted((V6 / "checkpoints/single_task").glob(f"single_task_delta_*SM_MonoLOLO_{f}_s{s}_lam0_*.pt"))
            assert len(hits) == 1, hits
            ck = torch.load(hits[0], map_location="cpu", weights_only=False)
            model = ml.ReactionConditionModel(dropout=ml.DROPOUT, qm_sources=tuple(ck.get("qm_sources", (M_SRC,))), load_encoder=False)
            model.load_trainable_checkpoint(ck)
            model = model.to(dev_main).eval()
            with torch.no_grad():
                z = model.ligand_mlp_for(M_SRC)(E_mono_mol_dev).detach().cpu().double().numpy()
            vals_in.append(row_spearman_on_set(dict(zip(mono_ligs, z)), msd_sm, tr))
    in_train_zy[("SM_MonoLOLO", "MoLFormer")] = float(np.mean(vals_in))

    # SM MACCS & Morgan
    for rep, rkey in (("maccs", "MACCS"), ("morgan", "Morgan_ECFP4")):
        m_fp = tfp.load_lolo_module(rep, "delta", "single_task", "SM_MonoLOLO_PtBu3", lam=0.0, seeds=(40,), save=0, device=args.device)
        E_fp_mono_dev = sm_shared[rkey]["E_mono"].to(dev_main)
        vals_in = []
        for f in MONO_FOLDS:
            h = FOLD_TO_LIG[f]
            tr = [n for n in mono_ligs if n != h]
            for s in SEEDS_SAVED:
                hits = sorted((V6 / "checkpoints/single_task").glob(f"{rep}_single_task_delta_SM_MonoLOLO_{f}_s{s}_lam0_*.pt"))
                assert len(hits) == 1, hits
                ck = torch.load(hits[0], map_location="cpu", weights_only=False)
                model = m_fp.ReactionConditionModel(dropout=m_fp.DROPOUT, qm_sources=tuple(ck["qm_sources"]), load_encoder=False)
                model.load_trainable_checkpoint(ck)
                model = model.to(dev_main).eval()
                with torch.no_grad():
                    z = model.ligand_mlp_for(m_fp.MONO_QM_SOURCE)(E_fp_mono_dev).detach().cpu().double().numpy()
                vals_in.append(row_spearman_on_set(dict(zip(mono_ligs, z)), msd_sm, tr))
        in_train_zy[("SM_MonoLOLO", rkey)] = float(np.mean(vals_in))

    # C-N MoLFormer
    vals_in = []
    E_arx_dev = E_arx.to(dev_main)
    for f in CN_NAMES:
        tr = [n for n in CN_NAMES if n != f]
        for s in SEEDS_SAVED:
            hits = sorted((V6 / "checkpoints/single_task").glob(f"single_task_carbon_ArylHalide_{f}_s{s}_lam*.pt"))
            assert len(hits) == 1, hits
            ck = torch.load(hits[0], map_location="cpu", weights_only=False)
            model = m_cn.ReactionConditionModel(dropout=m_cn.DROPOUT, qm_sources=tuple(ck["qm_sources"]), load_encoder=False)
            model.load_trainable_checkpoint(ck)
            model = model.to(dev_main).eval()
            with torch.no_grad():
                z = model.aryl_halide_mlp(E_arx_dev).detach().cpu().double().numpy()
            vals_in.append(row_spearman_on_set(dict(zip(CN_NAMES, z)), msd_cn, tr))
    in_train_zy[("CN_LOAO", "MoLFormer")] = float(np.mean(vals_in))
    print("Part A complete:", {k: round(v, 3) for k, v in in_train_zy.items()}, flush=True)

    # =========================================================================
    # 4. Part B: Strictly zero-leakage Nested Inner-CV (uniform seeds 40, 41, 42)
    # =========================================================================
    sm_pairs = list(itertools.combinations(mono_ligs, 2))  # 28 pairs
    cn_pairs = list(itertools.combinations(CN_NAMES, 2))   # 105 pairs

    sm_jobs = []
    for rkey in ("MoLFormer", "MACCS", "Morgan_ECFP4"):
        for pair in sm_pairs:
            for s in SEEDS_INNER:
                sm_jobs.append((rkey, pair, s, False, "mono_lolo"))

    pub_info = {}
    for sp in ("SM_Test1", "SM_Test2", "SM_Test3", "SM_Test4"):
        tr_df = pd.read_csv(V6 / f"data/splits/{sp}/seed40/train.csv", keep_default_na=False)
        tr_monos = sorted({"None" if not s else name_map[ml.canonicalize_smiles(s)] for s in tr_df.ligand} & set(mono_ligs))
        ho_monos = sorted(set(mono_ligs) - set(tr_monos))
        pub_info[sp] = (tr_monos, ho_monos)
        for inner_h in tr_monos:
            excl = tuple(sorted(set(ho_monos) | {inner_h}))
            for s in SEEDS_INNER:
                sm_jobs.append(("MoLFormer", excl, s, True, f"{sp}|{inner_h}"))

    cn_jobs = [(pair, s) for pair in cn_pairs for s in SEEDS_INNER]

    print(
        f"Part B: Running {len(sm_jobs)} SM jobs + {len(cn_jobs)} CN jobs across {args.workers} {args.device.upper()} workers "
        f"(seeds {SEEDS_INNER})...",
        flush=True,
    )
    shared = dict(sm=sm_shared, cn=cn_shared)
    sm_res, pub_res, cn_res = {}, {}, {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(shared, args.device)) as ex:
        t1 = time.time()
        done_sm = 0
        for rkey, excl, seed, is_pub, stag, z_mono in ex.map(_train_sm_job, sm_jobs, chunksize=2):
            if is_pub:
                pub_res[(stag, seed)] = dict(zip(mono_ligs, z_mono))
            else:
                sm_res[(rkey, excl, seed)] = dict(zip(mono_ligs, z_mono))
            done_sm += 1
            if done_sm % 60 == 0 or done_sm == len(sm_jobs):
                print(f"  SM progress: {done_sm}/{len(sm_jobs)} ({time.time() - t1:.1f}s)", flush=True)

        t2 = time.time()
        done_cn = 0
        for pair, seed, z_arx in ex.map(_train_cn_job, cn_jobs, chunksize=2):
            cn_res[(pair, seed)] = dict(zip(CN_NAMES, z_arx))
            done_cn += 1
            if done_cn % 60 == 0 or done_cn == len(cn_jobs):
                print(f"  CN progress: {done_cn}/{len(cn_jobs)} ({time.time() - t2:.1f}s)", flush=True)

    # =========================================================================
    # 5. Aggregate per-fold, per-seed, and summary CSVs
    # =========================================================================
    def sm_inner_zy_fold_seed(rkey: str, h: str, s: int) -> float:
        tr = [n for n in mono_ligs if n != h]
        vals = []
        for t in tr:
            pair = (h, t) if mono_ligs.index(h) < mono_ligs.index(t) else (t, h)
            refs = [u for u in tr if u != t]
            vals.append(spearman_against(sm_res[(rkey, pair, s)], msd_sm, t, refs))
        return float(np.mean(vals))

    def cn_inner_zy_fold_seed(h: str, s: int) -> float:
        tr = [n for n in CN_NAMES if n != h]
        vals = []
        for t in tr:
            pair = (h, t) if CN_NAMES.index(h) < CN_NAMES.index(t) else (t, h)
            refs = [u for u in tr if u != t]
            vals.append(spearman_against(cn_res[(pair, s)], msd_cn, t, refs))
        return float(np.mean(vals))

    def sm_inner_dy_fold(sub: str, h: str) -> float:
        tr = [n for n in mono_ligs if n != h]
        return row_spearman_on_set(SM_D[sub], msd_sm, tr)

    def cn_inner_dy_fold(label: str, h: str) -> float:
        tr = [n for n in CN_NAMES if n != h]
        return row_spearman_on_set(CN_D[label], msd_cn, tr)

    per_fold_rows = []
    summary_rows = []
    per_seed_dRho = {s: [] for s in SEEDS_INNER}

    # Axis 1: 9 SM MoLFormer targets
    for sub in SM_TARGETS:
        m_row = summary[(summary.dataset == "SM_MonoLOLO") & (summary.representation == "MoLFormer") & (summary.target_set == sub)].iloc[0]
        seed_zy, seed_dr = [], []
        fold_dr_means = []
        for h in mono_ligs:
            dy_h = sm_inner_dy_fold(sub, h)
            zy_h_seeds = [sm_inner_zy_fold_seed("MoLFormer", h, s) for s in SEEDS_INNER]
            dr_h_seeds = [dy_h - z for z in zy_h_seeds]
            fold_dr_means.append(float(np.mean(dr_h_seeds)))
            per_fold_rows.append(dict(
                axis="Axis1", dataset="SM_MonoLOLO", representation="MoLFormer", target_set=sub, fold=h,
                inner_rho_DY=dy_h, inner_rho_ZY_mean=float(np.mean(zy_h_seeds)), inner_rho_ZY_sd=float(np.std(zy_h_seeds, ddof=1)),
                inner_delta_rho_mean=float(np.mean(dr_h_seeds)), inner_delta_rho_sd=float(np.std(dr_h_seeds, ddof=1)),
            ))
        for s in SEEDS_INNER:
            zy_s = float(np.mean([sm_inner_zy_fold_seed("MoLFormer", h, s) for h in mono_ligs]))
            dy_m = float(np.mean([sm_inner_dy_fold(sub, h) for h in mono_ligs]))
            seed_zy.append(zy_s)
            seed_dr.append(dy_m - zy_s)
            per_seed_dRho[s].append(dy_m - zy_s)
        dy_mean = float(np.mean([sm_inner_dy_fold(sub, h) for h in mono_ligs]))
        zy_in_tr = in_train_zy[("SM_MonoLOLO", "MoLFormer")]
        summary_rows.append(dict(
            axis="Axis1", dataset="SM_MonoLOLO", representation="MoLFormer", target_set=sub, lambda_qm=0.01,
            ho_rho_DY=float(m_row.rho_dy), ho_rho_ZY=float(m_row.rho_zy_single), ho_delta_rho=float(m_row.delta_rho),
            in_train_rho_ZY=zy_in_tr, in_train_delta_rho=dy_mean - zy_in_tr,
            inner_rho_DY=dy_mean,
            inner_rho_ZY_mean=float(np.mean(seed_zy)), inner_rho_ZY_sd=float(np.std(seed_zy, ddof=1)),
            inner_delta_rho_mean=float(np.mean(seed_dr)), inner_delta_rho_sd=float(np.std(seed_dr, ddof=1)),
            inner_delta_rho_fold_min=float(np.min(fold_dr_means)), inner_delta_rho_fold_max=float(np.max(fold_dr_means)),
            inner_folds_pos=int(sum(x > 0 for x in fold_dr_means)), n_folds=len(mono_ligs),
            effect_pooled_mean=float(m_row.effect_pooled_mean), effect_pooled_sd=float(m_row.effect_pooled_std),
            effect_seeds_pos=int(m_row.effect_pooled_pos),
        ))

    # Axis 2: 3 C-N MoLFormer targets
    for _, label in CN_TARGETS:
        m_row = summary[(summary.dataset == "CN_LOAO") & (summary.target_set == label)].iloc[0]
        seed_zy, seed_dr = [], []
        fold_dr_means = []
        for h in CN_NAMES:
            dy_h = cn_inner_dy_fold(label, h)
            zy_h_seeds = [cn_inner_zy_fold_seed(h, s) for s in SEEDS_INNER]
            dr_h_seeds = [dy_h - z for z in zy_h_seeds]
            fold_dr_means.append(float(np.mean(dr_h_seeds)))
            per_fold_rows.append(dict(
                axis="Axis2", dataset="CN_LOAO", representation="MoLFormer", target_set=label, fold=h,
                inner_rho_DY=dy_h, inner_rho_ZY_mean=float(np.mean(zy_h_seeds)), inner_rho_ZY_sd=float(np.std(zy_h_seeds, ddof=1)),
                inner_delta_rho_mean=float(np.mean(dr_h_seeds)), inner_delta_rho_sd=float(np.std(dr_h_seeds, ddof=1)),
            ))
        for s in SEEDS_INNER:
            zy_s = float(np.mean([cn_inner_zy_fold_seed(h, s) for h in CN_NAMES]))
            dy_m = float(np.mean([cn_inner_dy_fold(label, h) for h in CN_NAMES]))
            seed_zy.append(zy_s)
            seed_dr.append(dy_m - zy_s)
            per_seed_dRho[s].append(dy_m - zy_s)
        dy_mean = float(np.mean([cn_inner_dy_fold(label, h) for h in CN_NAMES]))
        zy_in_tr = in_train_zy[("CN_LOAO", "MoLFormer")]
        summary_rows.append(dict(
            axis="Axis2", dataset="CN_LOAO", representation="MoLFormer", target_set=label, lambda_qm=0.01,
            ho_rho_DY=float(m_row.rho_dy), ho_rho_ZY=float(m_row.rho_zy_single), ho_delta_rho=float(m_row.delta_rho),
            in_train_rho_ZY=zy_in_tr, in_train_delta_rho=dy_mean - zy_in_tr,
            inner_rho_DY=dy_mean,
            inner_rho_ZY_mean=float(np.mean(seed_zy)), inner_rho_ZY_sd=float(np.std(seed_zy, ddof=1)),
            inner_delta_rho_mean=float(np.mean(seed_dr)), inner_delta_rho_sd=float(np.std(seed_dr, ddof=1)),
            inner_delta_rho_fold_min=float(np.min(fold_dr_means)), inner_delta_rho_fold_max=float(np.max(fold_dr_means)),
            inner_folds_pos=int(sum(x > 0 for x in fold_dr_means)), n_folds=len(CN_NAMES),
            effect_pooled_mean=float(m_row.effect_pooled_mean), effect_pooled_sd=float(m_row.effect_pooled_std),
            effect_seeds_pos=int(m_row.effect_pooled_pos),
        ))

    # Axis 3: MACCS & Morgan (primary lambda_qm = 0.1)
    for rkey in ("MACCS", "Morgan_ECFP4"):
        m_row = summary[(summary.dataset == "SM_MonoLOLO") & (summary.representation == rkey) & (summary.lambda_qm == 0.1)].iloc[0]
        seed_zy, seed_dr = [], []
        fold_dr_means = []
        for h in mono_ligs:
            dy_h = sm_inner_dy_fold("delta", h)
            zy_h_seeds = [sm_inner_zy_fold_seed(rkey, h, s) for s in SEEDS_INNER]
            dr_h_seeds = [dy_h - z for z in zy_h_seeds]
            fold_dr_means.append(float(np.mean(dr_h_seeds)))
            per_fold_rows.append(dict(
                axis="Axis3", dataset="SM_MonoLOLO", representation=rkey, target_set="delta", fold=h,
                inner_rho_DY=dy_h, inner_rho_ZY_mean=float(np.mean(zy_h_seeds)), inner_rho_ZY_sd=float(np.std(zy_h_seeds, ddof=1)),
                inner_delta_rho_mean=float(np.mean(dr_h_seeds)), inner_delta_rho_sd=float(np.std(dr_h_seeds, ddof=1)),
            ))
        for s in SEEDS_INNER:
            zy_s = float(np.mean([sm_inner_zy_fold_seed(rkey, h, s) for h in mono_ligs]))
            dy_m = float(np.mean([sm_inner_dy_fold("delta", h) for h in mono_ligs]))
            seed_zy.append(zy_s)
            seed_dr.append(dy_m - zy_s)
            per_seed_dRho[s].append(dy_m - zy_s)
        dy_mean = float(np.mean([sm_inner_dy_fold("delta", h) for h in mono_ligs]))
        zy_in_tr = in_train_zy[("SM_MonoLOLO", rkey)]
        summary_rows.append(dict(
            axis="Axis3", dataset="SM_MonoLOLO", representation=rkey, target_set="delta", lambda_qm=0.1,
            ho_rho_DY=float(m_row.rho_dy), ho_rho_ZY=float(m_row.rho_zy_single), ho_delta_rho=float(m_row.delta_rho),
            in_train_rho_ZY=zy_in_tr, in_train_delta_rho=dy_mean - zy_in_tr,
            inner_rho_DY=dy_mean,
            inner_rho_ZY_mean=float(np.mean(seed_zy)), inner_rho_ZY_sd=float(np.std(seed_zy, ddof=1)),
            inner_delta_rho_mean=float(np.mean(seed_dr)), inner_delta_rho_sd=float(np.std(seed_dr, ddof=1)),
            inner_delta_rho_fold_min=float(np.min(fold_dr_means)), inner_delta_rho_fold_max=float(np.max(fold_dr_means)),
            inner_folds_pos=int(sum(x > 0 for x in fold_dr_means)), n_folds=len(mono_ligs),
            effect_pooled_mean=float(m_row.effect_pooled_mean), effect_pooled_sd=float(m_row.effect_pooled_std),
            effect_seeds_pos=int(m_row.effect_pooled_pos),
        ))

    # Public splits Test1-Test4
    pub_rows = []
    for sp in ("SM_Test1", "SM_Test2", "SM_Test3", "SM_Test4"):
        tr_monos, ho_monos = pub_info[sp]
        zy_seeds = []
        for s in SEEDS_INNER:
            zy_seeds.append(float(np.mean([
                spearman_against(pub_res[(f"{sp}|{t}", s)], msd_sm, t, [u for u in tr_monos if u != t])
                for t in tr_monos
            ])))
        zy_mean, zy_sd = float(np.mean(zy_seeds)), float(np.std(zy_seeds, ddof=1))
        for sub in ("delta", "max", "boltz", "tmqmg_steric", "tmqmg_electronic"):
            dy_tr = row_spearman_on_set(SM_D[sub], msd_sm, tr_monos)
            dy_ho = float(np.mean([spearman_against(SM_D[sub], msd_sm, h, tr_monos) for h in ho_monos]))
            pub_rows.append(dict(
                split=sp, k_train_mono=len(tr_monos), held_out_monos=";".join(ho_monos), target_set=sub,
                inner_rho_DY=dy_tr, heldout_rho_DY=dy_ho,
                inner_rho_ZY_mean=zy_mean, inner_rho_ZY_sd=zy_sd,
                inner_delta_rho_mean=dy_tr - zy_mean, inner_delta_rho_sd=zy_sd,
            ))

    df_sum = pd.DataFrame(summary_rows)
    df_sum.insert(0, "device", args.device)
    df_fold = pd.DataFrame(per_fold_rows)
    df_pub = pd.DataFrame(pub_rows)

    df_sum.to_csv(args.out_dir / "prospective_alignment_summary.csv", index=False, float_format="%.6f")
    df_fold.to_csv(args.out_dir / "prospective_alignment_per_fold.csv", index=False, float_format="%.6f")
    df_pub.to_csv(args.out_dir / "prospective_alignment_public.csv", index=False, float_format="%.6f")

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    print(f"\nDone in {time.time() - t0:.1f}s. Saved CSVs to {args.out_dir}/")
    print("\n=== PROSPECTIVE ALIGNMENT SUMMARY (14 PRIMARY CONFIGS, 3 SEEDS 40-42) ===")
    cols_show = [
        "axis", "representation", "target_set", "ho_rho_DY", "inner_rho_DY",
        "ho_rho_ZY", "in_train_rho_ZY", "inner_rho_ZY_mean", "inner_rho_ZY_sd",
        "ho_delta_rho", "inner_delta_rho_mean", "inner_delta_rho_sd", "inner_folds_pos", "n_folds", "effect_pooled_mean",
    ]
    print(df_sum[cols_show].round(3).to_string(index=False))

    print("\n=== CORRELATIONS ACROSS 14 CONFIGS ===")
    sp_d = spearmanr(df_sum.inner_delta_rho_mean, df_sum.ho_delta_rho)[0]
    pr_d = np.corrcoef(df_sum.inner_delta_rho_mean, df_sum.ho_delta_rho)[0, 1]
    mae_d = float(np.mean(np.abs(df_sum.inner_delta_rho_mean - df_sum.ho_delta_rho)))
    sp_e = spearmanr(df_sum.inner_delta_rho_mean, df_sum.effect_pooled_mean)[0]
    pr_e = np.corrcoef(df_sum.inner_delta_rho_mean, df_sum.effect_pooled_mean)[0, 1]
    sp_ho_e = spearmanr(df_sum.ho_delta_rho, df_sum.effect_pooled_mean)[0]
    pr_ho_e = np.corrcoef(df_sum.ho_delta_rho, df_sum.effect_pooled_mean)[0, 1]
    sp_in_zy = spearmanr(df_sum.in_train_rho_ZY, df_sum.ho_rho_ZY)[0]
    pr_in_zy = np.corrcoef(df_sum.in_train_rho_ZY, df_sum.ho_rho_ZY)[0, 1]
    sp_in_dr = spearmanr(df_sum.in_train_delta_rho, df_sum.effect_pooled_mean)[0]

    print(f"  inner_dRho vs ho_dRho     : Spearman = {sp_d:+.4f}, Pearson = {pr_d:+.4f}, MAE = {mae_d:.4f}")
    print(f"  inner_dRho vs effect      : Spearman = {sp_e:+.4f}, Pearson = {pr_e:+.4f}")
    print(f"  ho_dRho    vs effect      : Spearman = {sp_ho_e:+.4f}, Pearson = {pr_ho_e:+.4f}")
    print(f"  in_train_ZY vs ho_ZY      : Spearman = {sp_in_zy:+.4f}, Pearson = {pr_in_zy:+.4f}")
    print(f"  in_train_dRho vs effect   : Spearman = {sp_in_dr:+.4f}")
    seed_sp_d = [spearmanr(per_seed_dRho[s], df_sum.ho_delta_rho)[0] for s in SEEDS_INNER]
    seed_sp_e = [spearmanr(per_seed_dRho[s], df_sum.effect_pooled_mean)[0] for s in SEEDS_INNER]
    print(f"  Per-seed inner_dRho vs ho_dRho : {[round(x, 4) for x in seed_sp_d]} (mean {np.mean(seed_sp_d):+.4f} ± {np.std(seed_sp_d, ddof=1):.4f})")
    print(f"  Per-seed inner_dRho vs effect  : {[round(x, 4) for x in seed_sp_e]} (mean {np.mean(seed_sp_e):+.4f} ± {np.std(seed_sp_e, ddof=1):.4f})")

    print("\n=== PUBLIC SPLITS (Test1-Test4) PROSPECTIVE INNER-LOLO ===")
    print(df_pub.round(3).to_string(index=False))

    print("\n=== PER-FOLD BREAKDOWN FOR KRAKEN DELTA (SM MoLFormer) ===")
    print(df_fold[(df_fold.axis == "Axis1") & (df_fold.target_set == "delta")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
