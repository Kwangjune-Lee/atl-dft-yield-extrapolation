"""Counterfactual latent decomposition for bisphosphine de-collapse / baseline-shrinkage analysis
(SM_Test3 dppf/dtbpf and SM_Test1 Xantphos on MoLFormer; SM_Test3 dppf/dtbpf on MACCS, seeds 40-49).

Evaluates each saved checkpoint on Apple MPS with counterfactual fixed ligand latents:
  - z_actual : actual held-out bisphosphine latent z_h
  - z_zero   : zero vector (z_l = 0, equivalent to no ligand)
  - z_train  : training bisphosphine anchor (Xantphos in SM_Test3; dppf in SM_Test1)
  - z_proj   : alpha * z_train, where alpha = (z_h . z_train) / ||z_train||^2
  - z_perp   : z_h - z_proj (component orthogonal to z_train)
  - z_corp   : mean latent of the 547 non-Perera bisphosphine corpus ligands

Writes analysis/bisphosphine_decollapse_counterfactual.csv. Read-only on everything else.
Usage (from the repository root):
    python codes/posthoc/bisphosphine_decollapse_counterfactual.py [--out-dir DIR]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

V6 = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[sys.argv.index("--out-dir") + 1]).resolve() if "--out-dir" in sys.argv else V6 / "analysis"
os.chdir(V6)
sys.path.insert(0, str(V6 / "codes"))

import train_fingerprint as tfp  # noqa: E402
import train_public as tp  # noqa: E402

SEEDS = tuple(range(40, 50))


def r2_score(pred: np.ndarray, true: np.ndarray) -> float:
    return float(1.0 - np.mean((pred - true) ** 2) / np.var(true))


def eval_with_fixed_zl(m, model, loader, z_fixed: torch.Tensor, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    preds, labels = [], []
    with torch.no_grad():
        for electrophile, organoboron, _ligand, base, solvent, _m_l, m_b, _m_bi, y in loader:
            z_e = model.electrophile_mlp(electrophile)
            z_o = model.organoboron_mlp(organoboron)
            z_b = model.base_mlp(base)
            z_s = model.solvent_mlp(solvent)
            z_rxn = torch.cat([z_e, z_o, (z_e - z_o).abs(), z_e * z_o], dim=-1)
            rxn = model.reactant_mlp(z_rxn)
            zl = z_fixed.unsqueeze(0).expand(len(z_s), -1)
            ones = torch.ones((len(z_s), 1), device=device, dtype=z_s.dtype)
            cdt = model.fuse_cdt(zl, z_b, z_s, ones, m_b.reshape(-1, 1))
            head_in = torch.cat([rxn, cdt, (rxn - cdt).abs(), rxn * cdt], dim=-1)
            out = model.yield_regressor(head_in).squeeze(-1)
            preds.append((out * m.YIELD_SCALE).cpu().double().numpy())
            labels.append((y * m.YIELD_SCALE).cpu().double().numpy())
    return np.concatenate(preds), np.concatenate(labels)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    # ---- 1) MoLFormer SM_Test3 and SM_Test1
    mp = tp.load_base(["SM_Test3", *tp.TARGETS, "--lambda-qm", "0.01"])
    mp._configure_all_descriptor_candidates()
    dev = mp.get_device()
    cache = torch.load(str(mp.ENCODER_CACHE_PATH), map_location="cpu", weights_only=True)["embeddings"]
    name_map = {mp.canonicalize_smiles(s) if s else s: n for s, n in mp.PERERA_LIGAND_SMILES_TO_NAME.items()}
    smiles_map = {n: s for s, n in mp.PERERA_LIGAND_SMILES_TO_NAME.items() if n != "None"}

    def emb(smi: str) -> torch.Tensor:
        return cache[smi] if smi in cache else cache[mp.canonicalize_smiles(smi)]

    bis_smiles, _ = mp.external_qm_ligand_matrix(mp.BIDENTATE_QM_SOURCE)
    X_bis_corp = torch.stack([emb(s) for s in bis_smiles]).float().to(dev)
    X_3 = {n: emb(smiles_map[n]).float().to(dev) for n in ("Xantphos", "dppf", "dtbpf")}

    for split, held_ligs, train_bis in [("SM_Test3", ("dppf", "dtbpf"), "Xantphos"), ("SM_Test1", ("Xantphos",), "dppf")]:
        for mn, lam in (("single_task", "lam0"), ("concerted_shuffled", "lam0.01"), ("concerted_matched", "lam0.01")):
            shuf = "_shufqm" if mn == "concerted_shuffled" else ""
            for s in SEEDS:
                _, _, te = mp.load_prepared_role_split(split, s)
                hits = sorted((mp.ROOT / "checkpoints" / mn).glob(f"{mn}_mdelta_*_{split}_s{s}_{lam}{shuf}_*.pt"))
                assert len(hits) == 1, (mn, split, s, hits)
                ck = torch.load(hits[0], map_location="cpu", weights_only=False)
                model = mp.ReactionConditionModel(
                    dropout=mp.DROPOUT,
                    qm_sources=tuple(ck.get("qm_sources", (mp.MONO_QM_SOURCE, mp.BIDENTATE_QM_SOURCE))),
                    load_encoder=False,
                )
                model.load_trainable_checkpoint(ck)
                model = model.to(dev).eval()
                with torch.no_grad():
                    z_corp_mean = model.bidentate_ligand_mlp(X_bis_corp).mean(0)
                    z_tr = model.bidentate_ligand_mlp(X_3[train_bis].unsqueeze(0))[0]
                    z_zero = torch.zeros_like(z_tr)
                for h in held_ligs:
                    sub_te = te[te["ligand"].map(lambda x: name_map.get(mp.canonicalize_smiles(x), "") if x else "") == h].reset_index(drop=True)
                    ldr = mp.make_loader(mp.make_role_dataset(sub_te), cache, 128, False, seed=s, device=dev)
                    with torch.no_grad():
                        z_h = model.bidentate_ligand_mlp(X_3[h].unsqueeze(0))[0]
                    alpha = float(torch.dot(z_h, z_tr) / torch.dot(z_tr, z_tr))
                    cos_tr = float(torch.dot(z_h, z_tr) / (z_h.norm() * z_tr.norm()))
                    z_proj = alpha * z_tr
                    z_perp = z_h - z_proj
                    p_act, t = eval_with_fixed_zl(mp, model, ldr, z_h, dev)
                    p_zero, _ = eval_with_fixed_zl(mp, model, ldr, z_zero, dev)
                    p_tr, _ = eval_with_fixed_zl(mp, model, ldr, z_tr, dev)
                    p_proj, _ = eval_with_fixed_zl(mp, model, ldr, z_proj, dev)
                    p_perp, _ = eval_with_fixed_zl(mp, model, ldr, z_perp, dev)
                    p_corp, _ = eval_with_fixed_zl(mp, model, ldr, z_corp_mean, dev)
                    rows.append(
                        dict(
                            representation="MoLFormer",
                            split=split,
                            held_out=h,
                            train_anchor=train_bis,
                            model=mn,
                            seed=s,
                            norm_held=float(z_h.norm()),
                            norm_train=float(z_tr.norm()),
                            norm_perp=float(z_perp.norm()),
                            norm_corp_mean=float(z_corp_mean.norm()),
                            cos_to_train=cos_tr,
                            alpha_proj=alpha,
                            pred_mean_actual=float(p_act.mean()),
                            r2_actual=r2_score(p_act, t),
                            pred_mean_zero=float(p_zero.mean()),
                            r2_zero=r2_score(p_zero, t),
                            pred_mean_proj=float(p_proj.mean()),
                            r2_proj=r2_score(p_proj, t),
                            pred_mean_perp=float(p_perp.mean()),
                            r2_perp=r2_score(p_perp, t),
                            pred_mean_corp=float(p_corp.mean()),
                            pred_mean_train=float(p_tr.mean()),
                            rmse_act_vs_zero=float(np.sqrt(np.mean((p_act - p_zero) ** 2))),
                            rmse_act_vs_train=float(np.sqrt(np.mean((p_act - p_tr) ** 2))),
                            r_act_vs_zero=float(np.corrcoef(p_act, p_zero)[0, 1]),
                            r_act_vs_train=float(np.corrcoef(p_act, p_tr)[0, 1]),
                        )
                    )

    # ---- 2) MACCS SM_Test3
    m_mac = tfp.load_public_module("maccs", "single_task", "SM_Test3", lam=0.0, seeds=(40,), save=0)
    dev_m = m_mac.get_device()
    all_smis = set(bis_smiles) | set(smiles_map.values())
    for s in SEEDS:
        tr, va, te = m_mac.load_prepared_role_split("SM_Test3", s)
        for df in (tr, va, te):
            ds = m_mac.make_role_dataset(df)
            for col in (ds.electrophiles, ds.organoborons, ds.ligands, ds.bases, ds.solvents):
                all_smis.update(m_mac.cache_key(x) for x in col)
    fpc = tfp.build_fp_cache("maccs", list(all_smis), empty_key=m_mac.EMPTY_SMILES)
    X_bis_m = torch.stack([fpc[s] for s in bis_smiles]).float().to(dev_m)
    X_3m = {n: fpc[m_mac.canonicalize_smiles(smiles_map[n])].float().to(dev_m) for n in ("Xantphos", "dppf", "dtbpf")}

    for mn, lam in (("single_task", "lam0"), ("concerted_shuffled", "lam0.01"), ("concerted_matched", "lam0.01")):
        shuf = "_shufqm" if mn == "concerted_shuffled" else ""
        for s in SEEDS:
            _, _, te = m_mac.load_prepared_role_split("SM_Test3", s)
            hits = sorted((tfp.ROOT / "checkpoints" / mn).glob(f"maccs_{mn}__mdelta_*_SM_Test3_s{s}_{lam}{shuf}_*.pt"))
            assert len(hits) == 1, (mn, s, hits)
            ck = torch.load(hits[0], map_location="cpu", weights_only=False)
            model = m_mac.ReactionConditionModel(dropout=m_mac.DROPOUT, qm_sources=tuple(ck["qm_sources"]), load_encoder=False)
            model.load_trainable_checkpoint(ck)
            model = model.to(dev_m).eval()
            with torch.no_grad():
                z_corp_mean = model.bidentate_ligand_mlp(X_bis_m).mean(0)
                z_tr = model.bidentate_ligand_mlp(X_3m["Xantphos"].unsqueeze(0))[0]
                z_zero = torch.zeros_like(z_tr)
            for h in ("dppf", "dtbpf"):
                sub_te = te[te["ligand"].map(lambda x: name_map.get(m_mac.canonicalize_smiles(x), "") if x else "") == h].reset_index(drop=True)
                ldr = m_mac.make_loader(m_mac.make_role_dataset(sub_te), fpc, 128, False, seed=s, device=dev_m)
                with torch.no_grad():
                    z_h = model.bidentate_ligand_mlp(X_3m[h].unsqueeze(0))[0]
                alpha = float(torch.dot(z_h, z_tr) / torch.dot(z_tr, z_tr))
                cos_tr = float(torch.dot(z_h, z_tr) / (z_h.norm() * z_tr.norm()))
                z_proj = alpha * z_tr
                z_perp = z_h - z_proj
                p_act, t = eval_with_fixed_zl(m_mac, model, ldr, z_h, dev_m)
                p_zero, _ = eval_with_fixed_zl(m_mac, model, ldr, z_zero, dev_m)
                p_tr, _ = eval_with_fixed_zl(m_mac, model, ldr, z_tr, dev_m)
                p_proj, _ = eval_with_fixed_zl(m_mac, model, ldr, z_proj, dev_m)
                p_perp, _ = eval_with_fixed_zl(m_mac, model, ldr, z_perp, dev_m)
                p_corp, _ = eval_with_fixed_zl(m_mac, model, ldr, z_corp_mean, dev_m)
                rows.append(
                    dict(
                        representation="MACCS",
                        split="SM_Test3",
                        held_out=h,
                        train_anchor="Xantphos",
                        model=mn,
                        seed=s,
                        norm_held=float(z_h.norm()),
                        norm_train=float(z_tr.norm()),
                        norm_perp=float(z_perp.norm()),
                        norm_corp_mean=float(z_corp_mean.norm()),
                        cos_to_train=cos_tr,
                        alpha_proj=alpha,
                        pred_mean_actual=float(p_act.mean()),
                        r2_actual=r2_score(p_act, t),
                        pred_mean_zero=float(p_zero.mean()),
                        r2_zero=r2_score(p_zero, t),
                        pred_mean_proj=float(p_proj.mean()),
                        r2_proj=r2_score(p_proj, t),
                        pred_mean_perp=float(p_perp.mean()),
                        r2_perp=r2_score(p_perp, t),
                        pred_mean_corp=float(p_corp.mean()),
                        pred_mean_train=float(p_tr.mean()),
                        rmse_act_vs_zero=float(np.sqrt(np.mean((p_act - p_zero) ** 2))),
                        rmse_act_vs_train=float(np.sqrt(np.mean((p_act - p_tr) ** 2))),
                        r_act_vs_zero=float(np.corrcoef(p_act, p_zero)[0, 1]),
                        r_act_vs_train=float(np.corrcoef(p_act, p_tr)[0, 1]),
                    )
                )

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "bisphosphine_decollapse_counterfactual.csv", index=False)
    print(
        df.groupby(["representation", "split", "held_out", "model"])[
            ["alpha_proj", "r2_actual", "r2_zero", "r2_proj", "rmse_act_vs_zero", "r_act_vs_zero"]
        ]
        .mean()
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
