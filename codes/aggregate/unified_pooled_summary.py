"""Unified 10-seed out-of-fold Pooled R2 master summary & Public-split flat(8) held-out monophosphine summary.

Reads ONLY from saved predictions (.npz) and canonical post-hoc CSVs in analysis/ (CPU, read-only):
  1. analysis/unified_pooled_r2_summary.csv : all 16 reported 10-seed configurations (14 primary + 2 fixed-weight
     controls, matching Table 1 of the manuscript):
       - Axis 1 (SM Mono-LOLO / MoLFormer): 9 DFT descriptor sets (6 kraken + 3 tmQMg-L, lambda*=0.01)
       - Axis 2 (C-N LOAO / MoLFormer): 3 aryl-halide DFT sets (ArX_carbon, ArX_all, ArX_global, lambda*=0.01)
       - Axis 3 (SM Mono-LOLO / 2D Fingerprints + Kraken Delta): MACCS & Morgan ECFP4 at primary lambda*=0.1
         plus fixed-weight sensitivity controls at lambda=0.01
     Every set-level R2 and descriptor-specific effect is unified on out-of-fold Pooled R2;
     every placement metric uses the held-out molecule definition (rho_ZD) and MSD yield similarity.
  2. analysis/public_flat8_monophosphine.csv : canonical flat(8) summary over the 8 held-out monophosphines
     across SM_Test1-Test4 (Table S4b, ESI).

Usage (from the repository root):
    python codes/aggregate/unified_pooled_summary.py [--out-dir DIR]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

V6 = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[sys.argv.index("--out-dir") + 1]).resolve() if "--out-dir" in sys.argv else V6 / "analysis"
SEEDS = tuple(range(40, 50))
MONO_FOLDS = ("PtBu3", "PPh3", "AmPhos", "PCy3", "PoTol3", "CataCXiumA", "SPhos", "XPhos")
CN_FOLDS = tuple(f"{r}_{x}" for r in ("CF3", "OMe", "Et", "2Py", "3Py") for x in ("Cl", "Br", "I"))
SM_DFT_SETS = ("tmqmg_steric", "delta", "max", "all", "boltz", "vburminconf", "tmqmg_all", "min", "tmqmg_electronic")


def r2_score(pred: np.ndarray, true: np.ndarray) -> float:
    return float(1.0 - np.mean((pred - true) ** 2) / np.var(true))


def mono_molformer_pooled(tset: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    st, sh, ma = [], [], []
    for s in SEEDS:
        for mn, lst in (("single_task", st), ("concerted_shuffled", sh), ("concerted_matched", ma)):
            ts, ps = [], []
            for f in MONO_FOLDS:
                if mn == "single_task":
                    p = V6 / f"predictions/single_task/mono_lolo/lam0/SM_MonoLOLO_{f}_s{s}.npz"
                    if not p.exists():
                        p = V6 / f"predictions/single_task/mono_lolo/SM_MonoLOLO_{f}_s{s}.npz"
                elif tset == "delta":
                    p = V6 / f"predictions/{mn}/mono_lolo/lam0.01/SM_MonoLOLO_{f}_s{s}.npz"
                else:
                    p = V6 / f"predictions/{mn}/mono_lolo/{tset}/lam0.01/SM_MonoLOLO_{f}_s{s}.npz"
                z = np.load(p)
                ts.append(z["true"].astype(np.float64))
                ps.append(z["pred"].astype(np.float64))
            lst.append(r2_score(np.concatenate(ps), np.concatenate(ts)))
    return np.array(st), np.array(sh), np.array(ma)


def cn_molformer_pooled(tset: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    st, sh, ma = [], [], []
    for s in SEEDS:
        for mn, lst in (("single_task", st), ("concerted_shuffled", sh), ("concerted_matched", ma)):
            ts, ps = [], []
            for f in CN_FOLDS:
                if mn == "single_task":
                    p = V6 / f"predictions/single_task/cn_coupling/ArylHalide_{f}_s{s}.npz"
                else:
                    p = V6 / f"predictions/{mn}/cn_coupling/{tset}/lam0.01/ArylHalide_{f}_s{s}.npz"
                z = np.load(p)
                ts.append(z["true"].astype(np.float64))
                ps.append(z["pred"].astype(np.float64))
            lst.append(r2_score(np.concatenate(ps), np.concatenate(ts)))
    return np.array(st), np.array(sh), np.array(ma)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    A = V6 / "analysis"

    pl = pd.read_csv(A / "heldout_placement.csv")
    pl_m = pl[pl.evaluation == "mono_lolo"].copy()
    pzd_m = pd.read_csv(A / "heldout_placement_descriptors.csv")
    rzys_mf_s = pl_m[pl_m.model == "single_task"].groupby("seed").placement_msd.mean()
    rzys_mf = float(rzys_mf_s.mean())

    rows = []

    # 1) SM Mono-LOLO / MoLFormer 9 DFT sets
    for tset in SM_DFT_SETS:
        st, sh, ma = mono_molformer_pooled(tset)
        eff = ma - sh
        rdy = float(pl_m[pl_m.model == f"{tset}_descriptors"].placement_msd.mean())
        zy_sh = pl_m[pl_m.model == ("concerted_shuffled" if tset == "delta" else f"concerted_shuffled_{tset}")].groupby("seed").placement_msd.mean()
        zy_ma = pl_m[pl_m.model == ("concerted_matched" if tset == "delta" else f"concerted_matched_{tset}")].groupby("seed").placement_msd.mean()
        zd_sh = pzd_m[(pzd_m.descriptor_set == tset) & (pzd_m.model == "concerted_shuffled")].groupby("seed").placement_descriptors.mean()
        zd_ma = pzd_m[(pzd_m.descriptor_set == tset) & (pzd_m.model == "concerted_matched")].groupby("seed").placement_descriptors.mean()
        dzd = zd_ma - zd_sh
        dzy = zy_ma - zy_sh
        rows.append(
            dict(
                dataset="SM_MonoLOLO",
                representation="MoLFormer",
                target_set=tset,
                lambda_qm=0.01,
                n_seeds=len(SEEDS),
                rho_dy=rdy,
                rho_zy_single=rzys_mf,
                delta_rho=rdy - rzys_mf,
                delta_rho_zd_mean=float(dzd.mean()),
                delta_rho_zd_std=float(dzd.std(ddof=1)),
                delta_rho_zd_pos=int((dzd > 0).sum()),
                delta_rho_zy_mean=float(dzy.mean()),
                delta_rho_zy_std=float(dzy.std(ddof=1)),
                delta_rho_zy_pos=int((dzy > 0).sum()),
                pooled_r2_single=float(st.mean()),
                pooled_r2_shuf=float(sh.mean()),
                pooled_r2_match=float(ma.mean()),
                effect_pooled_mean=float(eff.mean()),
                effect_pooled_std=float(eff.std(ddof=1)),
                effect_pooled_pos=int((eff > 0).sum()),
            )
        )

    # 2) SM Mono-LOLO / Fingerprint intervention (MACCS & Morgan ECFP4)
    fp_sum = pd.read_csv(A / "fingerprint_mono_lolo_summary.csv")
    rep_label = {"maccs": "MACCS", "morgan": "Morgan_ECFP4"}
    for _, r in fp_sum.iterrows():
        rows.append(
            dict(
                dataset="SM_MonoLOLO",
                representation=rep_label[r.rep],
                target_set=r.target_set,
                lambda_qm=float(r.lambda_qm),
                n_seeds=int(r.n_seeds),
                rho_dy=float(r.rho_dy),
                rho_zy_single=float(r.rho_zy_single_mean),
                delta_rho=float(r.delta_rho),
                delta_rho_zd_mean=float(r.delta_rho_zd_mean),
                delta_rho_zd_std=float(r.delta_rho_zd_std),
                delta_rho_zd_pos=int(r.delta_rho_zd_pos),
                delta_rho_zy_mean=float(r.delta_rho_zy_mean),
                delta_rho_zy_std=float(r.delta_rho_zy_std),
                delta_rho_zy_pos=int(r.delta_rho_zy_pos),
                pooled_r2_single=float(r.pooled_r2_single_mean),
                pooled_r2_shuf=float(r.pooled_r2_shuf_mean),
                pooled_r2_match=float(r.pooled_r2_match_mean),
                effect_pooled_mean=float(r.effect_pooled_mean),
                effect_pooled_std=float(r.effect_pooled_std),
                effect_pooled_pos=int(r.effect_pooled_pos),
            )
        )

    # 3) C-N LOAO / MoLFormer 3 ArX descriptor sets
    for tset, suffix in (("carbon", ""), ("all", "_all"), ("global", "_global")):
        cn_pl = pd.read_csv(A / f"cn_coupling_heldout_placement{suffix}.csv")
        rdy = float(cn_pl[cn_pl.model == "descriptors"].placement_msd.mean())
        rzys = float(cn_pl[cn_pl.model == "single_task"].placement_msd.mean())
        dzd = (
            cn_pl[cn_pl.model == "concerted_matched"].groupby("seed").placement_descriptors.mean()
            - cn_pl[cn_pl.model == "concerted_shuffled"].groupby("seed").placement_descriptors.mean()
        )
        dzy = (
            cn_pl[cn_pl.model == "concerted_matched"].groupby("seed").placement_msd.mean()
            - cn_pl[cn_pl.model == "concerted_shuffled"].groupby("seed").placement_msd.mean()
        )
        st, sh, ma = cn_molformer_pooled(tset)
        eff = ma - sh
        rows.append(
            dict(
                dataset="CN_LOAO",
                representation="MoLFormer",
                target_set=f"ArX_{tset}",
                lambda_qm=0.01,
                n_seeds=len(SEEDS),
                rho_dy=rdy,
                rho_zy_single=rzys,
                delta_rho=rdy - rzys,
                delta_rho_zd_mean=float(dzd.mean()),
                delta_rho_zd_std=float(dzd.std(ddof=1)),
                delta_rho_zd_pos=int((dzd > 0).sum()),
                delta_rho_zy_mean=float(dzy.mean()),
                delta_rho_zy_std=float(dzy.std(ddof=1)),
                delta_rho_zy_pos=int((dzy > 0).sum()),
                pooled_r2_single=float(st.mean()),
                pooled_r2_shuf=float(sh.mean()),
                pooled_r2_match=float(ma.mean()),
                effect_pooled_mean=float(eff.mean()),
                effect_pooled_std=float(eff.std(ddof=1)),
                effect_pooled_pos=int((eff > 0).sum()),
            )
        )

    df_master = pd.DataFrame(rows)
    df_master.to_csv(OUT / "unified_pooled_r2_summary.csv", index=False)

    # 4) Public splits flat(8) held-out monophosphines
    pub = pl[(pl.evaluation == "public") & (pl.ligand_class == "mono")].copy()
    byl = pd.read_csv(A / "public_by_ligand_runs.csv", keep_default_na=False)
    monos = sorted(pub[pub.model == "delta_descriptors"].held_out.unique())
    assert len(monos) == 8, monos
    byl_m = byl[byl.ligand.isin(monos)]
    pv = byl_m.pivot_table(index=["ligand", "seed"], columns="model", values="r2")

    f8_rows = []
    for lig in monos:
        sub_p = pub[pub.held_out == lig]
        split_name = str(sub_p.split.iloc[0])
        n_tr = int(sub_p.n_train_same_class.iloc[0])
        rdy = float(sub_p[sub_p.model == "delta_descriptors"].placement_msd.iloc[0])
        zy_st = sub_p[sub_p.model == "single_task"].set_index("seed").placement_msd
        zy_sh = sub_p[sub_p.model == "concerted_shuffled"].set_index("seed").placement_msd
        zy_ma = sub_p[sub_p.model == "concerted_matched"].set_index("seed").placement_msd
        eff_l = pv.loc[lig, "concerted_matched"] - pv.loc[lig, "concerted_shuffled"]
        f8_rows.append(
            dict(
                held_out=lig,
                split=split_name,
                n_train_mono=n_tr,
                rho_dy=rdy,
                rho_zy_single_mean=float(zy_st.mean()),
                rho_zy_single_std=float(zy_st.std(ddof=1)),
                delta_rho=rdy - float(zy_st.mean()),
                rho_zy_shuf_mean=float(zy_sh.mean()),
                rho_zy_match_mean=float(zy_ma.mean()),
                r2_single_mean=float(pv.loc[lig, "single_task"].mean()),
                r2_shuf_mean=float(pv.loc[lig, "concerted_shuffled"].mean()),
                r2_match_mean=float(pv.loc[lig, "concerted_matched"].mean()),
                effect_mean=float(eff_l.mean()),
                effect_std=float(eff_l.std(ddof=1)),
                effect_pos=int((eff_l > 0).sum()),
            )
        )

    # Seed-level flat(8) aggregate row
    st_s = pub[pub.model == "single_task"].groupby("seed").placement_msd.mean()
    sh_s = pub[pub.model == "concerted_shuffled"].groupby("seed").placement_msd.mean()
    ma_s = pub[pub.model == "concerted_matched"].groupby("seed").placement_msd.mean()
    rdy_f8 = float(pub[pub.model == "delta_descriptors"].placement_msd.mean())
    eff_f8_s = (pv.concerted_matched - pv.concerted_shuffled).groupby("seed").mean()
    sp_s = []
    for s in SEEDS:
        dr_i, ef_i = [], []
        for lig in monos:
            rdy_l = float(pub[(pub.model == "delta_descriptors") & (pub.held_out == lig)].placement_msd.iloc[0])
            rzys_l = float(pub[(pub.model == "single_task") & (pub.held_out == lig) & (pub.seed == s)].placement_msd.iloc[0])
            dr_i.append(rdy_l - rzys_l)
            ef_i.append(float(pv.loc[(lig, s), "concerted_matched"] - pv.loc[(lig, s), "concerted_shuffled"]))
        sp_s.append(float(spearmanr(dr_i, ef_i)[0]))
    f8_rows.append(
        dict(
            held_out="flat8_mean",
            split="SM_Test1-4",
            n_train_mono=-1,
            rho_dy=rdy_f8,
            rho_zy_single_mean=float(st_s.mean()),
            rho_zy_single_std=float(st_s.std(ddof=1)),
            delta_rho=rdy_f8 - float(st_s.mean()),
            rho_zy_shuf_mean=float(sh_s.mean()),
            rho_zy_match_mean=float(ma_s.mean()),
            r2_single_mean=float(pv.single_task.groupby("seed").mean().mean()),
            r2_shuf_mean=float(pv.concerted_shuffled.groupby("seed").mean().mean()),
            r2_match_mean=float(pv.concerted_matched.groupby("seed").mean().mean()),
            effect_mean=float(eff_f8_s.mean()),
            effect_std=float(eff_f8_s.std(ddof=1)),
            effect_pos=int((eff_f8_s > 0).sum()),
        )
    )
    df_f8 = pd.DataFrame(f8_rows)
    df_f8.to_csv(OUT / "public_flat8_monophosphine.csv", index=False)

    print(f"=== UNIFIED 10-SEED POOLED R2 MASTER TABLE ({len(df_master)} CONFIGS) ===")
    for _, r in df_master.iterrows():
        print(
            f"  {r.dataset:11s} {r.representation:12s} {r.target_set:16s} lam={r.lambda_qm:<4g} | "
            f"rho_DY={r.rho_dy:+.3f} rho_ZYs={r.rho_zy_single:+.3f} dRho={r.delta_rho:+.3f} dRho_ZD={r.delta_rho_zd_mean:+.3f} | "
            f"Pooled {r.pooled_r2_single:.3f}/{r.pooled_r2_shuf:.3f}/{r.pooled_r2_match:.3f} | "
            f"Eff={r.effect_pooled_mean:+.4f}±{r.effect_pooled_std:.4f} ({int(r.effect_pooled_pos):2d}/10)"
        )
    print(
        f"\n=== PUBLIC FLAT(8) MONOPHOSPHINES ===\n"
        f"  rho_DY={rdy_f8:+.3f}, rho_ZYs={st_s.mean():+.3f}±{st_s.std(ddof=1):.3f}, dRho={rdy_f8 - st_s.mean():+.3f}, "
        f"rho_ZY_match={ma_s.mean():+.3f}±{ma_s.std(ddof=1):.3f} | "
        f"mean per-ligand dR2={eff_f8_s.mean():+.4f}±{eff_f8_s.std(ddof=1):.4f} ({int((eff_f8_s > 0).sum())}/10) | "
        f"Spearman(dRho, eff)={np.mean(sp_s):+.3f}±{np.std(sp_s, ddof=1):.3f} ({int((np.array(sp_s) > 0).sum())}/10)"
    )


if __name__ == "__main__":
    main()
