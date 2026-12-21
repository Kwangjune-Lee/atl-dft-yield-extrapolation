"""Post-hoc analysis for the formal 10-seed Morgan ECFP4 (2048-bit) and MACCS (167-bit) fingerprint experiments.

Reads saved predictions and checkpoints in the repository root (read-only, Apple MPS inference) and writes:
  1. analysis/fingerprint_mono_lolo_runs.csv       : per (rep, target_set, lam, model, fold, seed) R2, RMSE, MAE
  2. analysis/fingerprint_mono_lolo_per_seed.csv   : per (rep, target_set, lam, model, seed) out-of-fold pooled_r2 & macro_r2
  3. analysis/fingerprint_mono_lolo_placement.csv  : held-out rho_ZY (MSD & Pearson r), held-out rho_ZD, and reference rows (seed -1)
  4. analysis/fingerprint_mono_lolo_summary.csv    : concise 10-seed summary table across morgan (lam=0.1, 0.01) and maccs (lam=0.01)
  5. analysis/fingerprint_test3_maccs_runs.csv     : per (model, seed) MACCS SM_Test3 R2, per-ligand R2/pred means, and bisphosphine corpus PR/PC1

Usage (from the repository root):
    python codes/posthoc/fingerprint_analysis.py [--out-dir DIR]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from scipy.stats import spearmanr

V6 = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[sys.argv.index("--out-dir") + 1]).resolve() if "--out-dir" in sys.argv else V6 / "analysis"
os.chdir(V6)
sys.path.insert(0, str(V6 / "codes"))

import train_fingerprint as tfp  # noqa: E402

SEEDS = tuple(range(40, 50))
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
MONO_CONFIGS = (
    ("morgan", "delta", 0.1),
    ("morgan", "delta", 0.01),
    ("maccs", "delta", 0.1),
    ("maccs", "delta", 0.01),
)
MODELS = ("single_task", "concerted_shuffled", "concerted_matched")
KEY = ["reactant_1", "reactant_2", "base", "solvent"]


def calc_metrics(pred: np.ndarray, true: np.ndarray) -> tuple[float, float, float]:
    diff = pred - true
    mse = float(np.mean(diff ** 2))
    var = float(np.var(true))
    r2 = float(1.0 - mse / var)
    return r2, float(np.sqrt(mse)), float(np.mean(np.abs(diff)))


def load_yield_matrices(ml):
    name_map = {ml.canonicalize_smiles(s) if s else s: n for s, n in ml.PERERA_LIGAND_SMILES_TO_NAME.items()}
    smiles_map = {n: s for s, n in ml.PERERA_LIGAND_SMILES_TO_NAME.items() if n != "None"}
    mono_ligs = [n for n, s in smiles_map.items() if sum(a.GetSymbol() == "P" for a in Chem.MolFromSmiles(s).GetAtoms()) == 1]

    full = pd.concat(
        [pd.read_csv(V6 / f"data/splits/SM_Test1/seed40/{fn}.csv", keep_default_na=False) for fn in ("train", "validation", "test")],
        ignore_index=True,
    )
    full["name"] = ["None" if not s else name_map[ml.canonicalize_smiles(s)] for s in full.ligand]
    Y = full.pivot_table(index=KEY, columns="name", values="YIELD", aggfunc="mean")[mono_ligs].astype(float)
    assert Y.shape == (480, 8), Y.shape
    msd = {a: {b: float(((Y[a] - Y[b]) ** 2).mean()) for b in mono_ligs} for a in mono_ligs}
    corr = Y.corr()
    return name_map, smiles_map, mono_ligs, msd, corr


def delta_descriptor_vectors(ml, name_map: dict[str, str], mono_ligs: list[str]) -> dict[str, np.ndarray]:
    _, values = ml.external_qm_ligand_matrix(ml.MONO_QM_SOURCE)
    mu, sd, _ = ml.external_descriptor_statistics(values, ml.MONO_QM_SOURCE)
    table = ml.read_monophosphine_table(str(ml.qm_cfg(ml.MONO_QM_SOURCE).csv))
    cols = ml.selected_descriptor_columns(table, ml.MONO_QM_SOURCE)
    assert len(cols) == 28, len(cols)
    table["name"] = [name_map.get(ml.canonicalize_smiles(s)) if isinstance(s, str) and s else None for s in table.smiles]
    P = table.dropna(subset=["name"]).drop_duplicates("name").set_index("name").loc[mono_ligs, cols].astype(float).to_numpy()
    dz = (P - mu.numpy().astype(np.float64)) / sd.numpy().astype(np.float64)
    return dict(zip(mono_ligs, dz))


def find_mono_ckpt(rep: str, model_name: str, target_set: str, fold: str, seed: int, lam: float) -> Path:
    shuf = "_shufqm" if model_name == "concerted_shuffled" else ""
    ltag = "lam0" if model_name == "single_task" else tfp.lam_tag(lam)
    pat = f"{rep}_{model_name}_{target_set}_SM_MonoLOLO_{fold}_s{seed}_{ltag}{shuf}_*.pt"
    hits = sorted((V6 / "checkpoints" / model_name).glob(pat))
    assert len(hits) == 1, (pat, hits)
    return hits[0]


def find_public_ckpt(rep: str, model_name: str, split: str, seed: int, lam: float) -> Path:
    shuf = "_shufqm" if model_name == "concerted_shuffled" else ""
    ltag = "lam0" if model_name == "single_task" else tfp.lam_tag(lam)
    pat = f"{rep}_{model_name}__mdelta_*_{split}_s{seed}_{ltag}{shuf}_*.pt"
    hits = sorted((V6 / "checkpoints" / model_name).glob(pat))
    assert len(hits) == 1, (pat, hits)
    return hits[0]


def spearman_neg_dist(vec: dict[str, np.ndarray], held_out: str, mono_ligs: list[str], target_sim: dict[str, float]) -> float:
    tr = [n for n in mono_ligs if n != held_out]
    d = np.array([np.linalg.norm(vec[held_out] - vec[n]) for n in tr])
    sim = np.array([target_sim[n] for n in tr])
    return float(spearmanr(-d, sim)[0])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # 1) Mono-LOLO runs & per-seed pooled/macro R2
    run_rows = []
    per_seed_rows = []
    seen_single: set[str] = set()

    for rep, target_set, lam in MONO_CONFIGS:
        for model_name in MODELS:
            use_lam = 0.0 if model_name == "single_task" else lam
            if model_name == "single_task":
                if rep in seen_single:
                    continue
                seen_single.add(rep)
            pdir = tfp.prediction_dir(rep, "mono_lolo", model_name, target_set, use_lam)
            for s in SEEDS:
                ts, ps, fold_r2s = [], [], []
                for f in MONO_FOLDS:
                    z = np.load(pdir / f"SM_MonoLOLO_{f}_s{s}.npz")
                    t, p = z["true"].astype(np.float64), z["pred"].astype(np.float64)
                    r2, rmse, mae = calc_metrics(p, t)
                    run_rows.append(
                        dict(
                            rep=rep,
                            target_set=target_set,
                            lambda_qm=use_lam,
                            model=model_name,
                            fold=f,
                            held_out=FOLD_TO_LIG[f],
                            seed=s,
                            r2=r2,
                            rmse=rmse,
                            mae=mae,
                        )
                    )
                    ts.append(t)
                    ps.append(p)
                    fold_r2s.append(r2)
                pooled_r2, pooled_rmse, pooled_mae = calc_metrics(np.concatenate(ps), np.concatenate(ts))
                per_seed_rows.append(
                    dict(
                        rep=rep,
                        target_set=target_set,
                        lambda_qm=use_lam,
                        model=model_name,
                        seed=s,
                        pooled_r2=pooled_r2,
                        pooled_rmse=pooled_rmse,
                        pooled_mae=pooled_mae,
                        macro_r2=float(np.mean(fold_r2s)),
                    )
                )

    df_runs = pd.DataFrame(run_rows)
    df_seed = pd.DataFrame(per_seed_rows)
    df_runs.to_csv(OUT / "fingerprint_mono_lolo_runs.csv", index=False)
    df_seed.to_csv(OUT / "fingerprint_mono_lolo_per_seed.csv", index=False)

    # 2) Mono-LOLO held-out placement (MPS inference from checkpoints)
    ml_ref = tfp.load_lolo_module("morgan", "delta", "single_task", "SM_MonoLOLO_PtBu3", lam=0.0, seeds=(40,), save=0)
    dev = ml_ref.get_device()
    name_map, smiles_map, mono_ligs, msd, corr = load_yield_matrices(ml_ref)
    dz = delta_descriptor_vectors(ml_ref, name_map, mono_ligs)

    place_rows = []
    # Reference delta descriptors row (shared across reps)
    for f in MONO_FOLDS:
        h = FOLD_TO_LIG[f]
        place_rows.append(
            dict(
                rep="reference",
                target_set="delta",
                lambda_qm=-1.0,
                model="delta_descriptors",
                fold=f,
                held_out=h,
                seed=-1,
                rho_zy_msd=spearman_neg_dist(dz, h, mono_ligs, {n: -msd[h][n] for n in mono_ligs}),
                rho_zy_r=spearman_neg_dist(dz, h, mono_ligs, {n: float(corr.loc[h, n]) for n in mono_ligs}),
                rho_zd=1.0,
            )
        )

    seen_rep_input: set[str] = set()
    seen_rep_st_place: set[str] = set()
    for rep, target_set, lam in MONO_CONFIGS:
        ml = tfp.load_lolo_module(rep, target_set, "single_task", "SM_MonoLOLO_PtBu3", lam=0.0, seeds=(40,), save=0)
        fpcache = tfp.build_fp_cache(rep, [ml.canonicalize_smiles(smiles_map[n]) for n in mono_ligs], empty_key=ml.EMPTY_SMILES)
        E_mono = torch.stack([fpcache[ml.canonicalize_smiles(smiles_map[n])] for n in mono_ligs]).float().to(dev)

        if rep not in seen_rep_input:
            seen_rep_input.add(rep)
            raw_map = {n: fpcache[ml.canonicalize_smiles(smiles_map[n])].double().numpy() for n in mono_ligs}
            for f in MONO_FOLDS:
                h = FOLD_TO_LIG[f]
                place_rows.append(
                    dict(
                        rep=rep,
                        target_set=target_set,
                        lambda_qm=-1.0,
                        model=f"{rep}_input",
                        fold=f,
                        held_out=h,
                        seed=-1,
                        rho_zy_msd=spearman_neg_dist(raw_map, h, mono_ligs, {n: -msd[h][n] for n in mono_ligs}),
                        rho_zy_r=spearman_neg_dist(raw_map, h, mono_ligs, {n: float(corr.loc[h, n]) for n in mono_ligs}),
                        rho_zd=spearman_neg_dist(
                            raw_map, h, mono_ligs, {n: -float(np.linalg.norm(dz[h] - dz[n])) for n in mono_ligs}
                        ),
                    )
                )

        for model_name in MODELS:
            use_lam = 0.0 if model_name == "single_task" else lam
            if model_name == "single_task":
                if rep in seen_rep_st_place:
                    continue
                seen_rep_st_place.add(rep)
            for f in MONO_FOLDS:
                h = FOLD_TO_LIG[f]
                msd_sim = {n: -msd[h][n] for n in mono_ligs}
                r_sim = {n: float(corr.loc[h, n]) for n in mono_ligs}
                d_sim = {n: -float(np.linalg.norm(dz[h] - dz[n])) for n in mono_ligs}
                for s in SEEDS:
                    ck_path = find_mono_ckpt(rep, model_name, target_set, f, s, use_lam)
                    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
                    model = ml.ReactionConditionModel(dropout=ml.DROPOUT, qm_sources=tuple(ck["qm_sources"]), load_encoder=False)
                    model.load_trainable_checkpoint(ck)
                    model = model.to(dev).eval()
                    with torch.no_grad():
                        z = model.ligand_mlp_for(ml.MONO_QM_SOURCE)(E_mono).cpu().double().numpy()
                    zmap = dict(zip(mono_ligs, z))
                    place_rows.append(
                        dict(
                            rep=rep,
                            target_set=target_set,
                            lambda_qm=use_lam,
                            model=model_name,
                            fold=f,
                            held_out=h,
                            seed=s,
                            rho_zy_msd=spearman_neg_dist(zmap, h, mono_ligs, msd_sim),
                            rho_zy_r=spearman_neg_dist(zmap, h, mono_ligs, r_sim),
                            rho_zd=spearman_neg_dist(zmap, h, mono_ligs, d_sim),
                        )
                    )

    df_place = pd.DataFrame(place_rows)
    df_place.to_csv(OUT / "fingerprint_mono_lolo_placement.csv", index=False)

    # 3) Mono-LOLO summary table
    rho_dy_mean = float(df_place[df_place.model == "delta_descriptors"].rho_zy_msd.mean())
    sum_rows = []
    for rep, target_set, lam in MONO_CONFIGS:
        st_s = df_seed[(df_seed.rep == rep) & (df_seed.model == "single_task")].set_index("seed")
        sh_s = df_seed[(df_seed.rep == rep) & (df_seed.lambda_qm == lam) & (df_seed.model == "concerted_shuffled")].set_index("seed")
        ma_s = df_seed[(df_seed.rep == rep) & (df_seed.lambda_qm == lam) & (df_seed.model == "concerted_matched")].set_index("seed")

        eff_p = ma_s.pooled_r2 - sh_s.pooled_r2
        eff_m = ma_s.macro_r2 - sh_s.macro_r2

        p_in = float(df_place[(df_place.rep == rep) & (df_place.model == f"{rep}_input")].rho_zy_msd.mean())
        p_st = df_place[(df_place.rep == rep) & (df_place.model == "single_task")].groupby("seed").rho_zy_msd.mean()
        p_sh_zy = df_place[(df_place.rep == rep) & (df_place.lambda_qm == lam) & (df_place.model == "concerted_shuffled")].groupby("seed").rho_zy_msd.mean()
        p_ma_zy = df_place[(df_place.rep == rep) & (df_place.lambda_qm == lam) & (df_place.model == "concerted_matched")].groupby("seed").rho_zy_msd.mean()
        p_st_zd = df_place[(df_place.rep == rep) & (df_place.model == "single_task")].groupby("seed").rho_zd.mean()
        p_sh_zd = df_place[(df_place.rep == rep) & (df_place.lambda_qm == lam) & (df_place.model == "concerted_shuffled")].groupby("seed").rho_zd.mean()
        p_ma_zd = df_place[(df_place.rep == rep) & (df_place.lambda_qm == lam) & (df_place.model == "concerted_matched")].groupby("seed").rho_zd.mean()
        dzd = p_ma_zd - p_sh_zd
        dzy = p_ma_zy - p_sh_zy

        sum_rows.append(
            dict(
                rep=rep,
                target_set=target_set,
                lambda_qm=lam,
                n_seeds=len(SEEDS),
                rho_xy_input=p_in,
                rho_dy=rho_dy_mean,
                rho_zy_single_mean=float(p_st.mean()),
                rho_zy_single_std=float(p_st.std(ddof=1)),
                delta_rho=rho_dy_mean - float(p_st.mean()),
                rho_zy_shuf_mean=float(p_sh_zy.mean()),
                rho_zy_match_mean=float(p_ma_zy.mean()),
                delta_rho_zy_mean=float(dzy.mean()),
                delta_rho_zy_std=float(dzy.std(ddof=1)),
                delta_rho_zy_pos=int((dzy > 0).sum()),
                rho_zd_single_mean=float(p_st_zd.mean()),
                rho_zd_shuf_mean=float(p_sh_zd.mean()),
                rho_zd_match_mean=float(p_ma_zd.mean()),
                delta_rho_zd_mean=float(dzd.mean()),
                delta_rho_zd_std=float(dzd.std(ddof=1)),
                delta_rho_zd_pos=int((dzd > 0).sum()),
                pooled_r2_single_mean=float(st_s.pooled_r2.mean()),
                pooled_r2_single_std=float(st_s.pooled_r2.std(ddof=1)),
                pooled_r2_shuf_mean=float(sh_s.pooled_r2.mean()),
                pooled_r2_shuf_std=float(sh_s.pooled_r2.std(ddof=1)),
                pooled_r2_match_mean=float(ma_s.pooled_r2.mean()),
                pooled_r2_match_std=float(ma_s.pooled_r2.std(ddof=1)),
                effect_pooled_mean=float(eff_p.mean()),
                effect_pooled_std=float(eff_p.std(ddof=1)),
                effect_pooled_pos=int((eff_p > 0).sum()),
                macro_r2_single_mean=float(st_s.macro_r2.mean()),
                macro_r2_shuf_mean=float(sh_s.macro_r2.mean()),
                macro_r2_match_mean=float(ma_s.macro_r2.mean()),
                effect_macro_mean=float(eff_m.mean()),
                effect_macro_std=float(eff_m.std(ddof=1)),
                effect_macro_pos=int((eff_m > 0).sum()),
            )
        )
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT / "fingerprint_mono_lolo_summary.csv", index=False)

    # 4) Public MACCS SM_Test3 runs + bisphosphine corpus effective dimension
    mp = tfp.load_public_module("maccs", "single_task", "SM_Test3", lam=0.0, seeds=(40,), save=0)
    dev_p = mp.get_device()
    bis_smiles, _ = mp.external_qm_ligand_matrix(mp.BIDENTATE_QM_SOURCE)
    bis_cache = tfp.build_fp_cache("maccs", bis_smiles, empty_key=mp.EMPTY_SMILES)
    X_bis = torch.stack([bis_cache[s] for s in bis_smiles]).float().to(dev_p)

    t3_rows = []
    for model_name in MODELS:
        use_lam = 0.0 if model_name == "single_task" else 0.01
        pdir = tfp.prediction_dir("maccs", "public", model_name, "delta", use_lam)
        for s in SEEDS:
            z = np.load(pdir / f"SM_Test3_s{s}.npz")
            t, p, lig = z["true"].astype(np.float64), z["pred"].astype(np.float64), z["ligand"]
            r2, rmse, mae = calc_metrics(p, t)
            row = dict(rep="maccs", split="SM_Test3", lambda_qm=use_lam, model=model_name, seed=s, r2=r2, rmse=rmse, mae=mae)
            for l_name, col_tag in (("P(tBu)3", "PtBu3"), ("dppf", "dppf"), ("dtbpf", "dtbpf")):
                mask = lig == l_name
                lr2, _, _ = calc_metrics(p[mask], t[mask])
                row[f"r2_{col_tag}"] = lr2
                row[f"pred_mean_{col_tag}"] = float(p[mask].mean())
                row[f"true_mean_{col_tag}"] = float(t[mask].mean())
            ck_path = find_public_ckpt("maccs", model_name, "SM_Test3", s, use_lam)
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            model = mp.ReactionConditionModel(dropout=mp.DROPOUT, qm_sources=tuple(ck["qm_sources"]), load_encoder=False)
            model.load_trainable_checkpoint(ck)
            model = model.to(dev_p).eval()
            with torch.no_grad():
                Z = model.bidentate_ligand_mlp(X_bis).cpu().numpy().astype(np.float32)
            sv2 = np.linalg.svd(Z - Z.mean(axis=0), compute_uv=False).astype(np.float64) ** 2
            row["bis_corpus_pr"] = float((sv2.sum() ** 2) / (sv2 ** 2).sum())
            row["bis_corpus_pc1"] = float(sv2[0] / sv2.sum())
            t3_rows.append(row)

    df_t3 = pd.DataFrame(t3_rows)
    df_t3.to_csv(OUT / "fingerprint_test3_maccs_runs.csv", index=False)

    # Print verification summary
    print("=== FINGERPRINT MONO-LOLO SUMMARY (10 SEEDS) ===")
    for _, r in df_sum.iterrows():
        print(
            f"  {r.rep:6s} lam={r.lambda_qm:<4g} | rho_DY={r.rho_dy:+.3f} rho_ZYs={r.rho_zy_single_mean:+.3f} "
            f"dRho={r.delta_rho:+.3f} | dRho_ZD={r.delta_rho_zd_mean:+.3f}±{r.delta_rho_zd_std:.3f} ({int(r.delta_rho_zd_pos)}/10) | "
            f"Pooled {r.pooled_r2_single_mean:.3f}/{r.pooled_r2_shuf_mean:.3f}/{r.pooled_r2_match_mean:.3f} | "
            f"Eff(Pooled)={r.effect_pooled_mean:+.4f}±{r.effect_pooled_std:.4f} ({int(r.effect_pooled_pos)}/10) | "
            f"Eff(Macro)={r.effect_macro_mean:+.4f}±{r.effect_macro_std:.4f} ({int(r.effect_macro_pos)}/10)"
        )

    print("\n=== MACCS PUBLIC SM_Test3 SUMMARY (10 SEEDS, lam=0.01) ===")
    piv = df_t3.pivot(index="seed", columns="model", values="r2")
    for mn in MODELS:
        sub = df_t3[df_t3.model == mn]
        print(
            f"  {mn:20s} | R2={sub.r2.mean():+.4f}±{sub.r2.std(ddof=1):.4f} | "
            f"PtBu3={sub.r2_PtBu3.mean():+.3f} dppf={sub.r2_dppf.mean():+.3f} ({sub.pred_mean_dppf.mean():.1f}%) "
            f"dtbpf={sub.r2_dtbpf.mean():+.3f} ({sub.pred_mean_dtbpf.mean():.1f}%) | "
            f"bis_PR={sub.bis_corpus_pr.mean():.2f}±{sub.bis_corpus_pr.std(ddof=1):.2f}"
        )
    sh_st = piv["concerted_shuffled"] - piv["single_task"]
    ma_sh = piv["concerted_matched"] - piv["concerted_shuffled"]
    print(f"  shuf - single : {sh_st.mean():+.4f} ± {sh_st.std(ddof=1):.4f} (pos {int((sh_st > 0).sum())}/10)")
    print(f"  match - shuf  : {ma_sh.mean():+.4f} ± {ma_sh.std(ddof=1):.4f} (pos {int((ma_sh > 0).sum())}/10)")


if __name__ == "__main__":
    main()
