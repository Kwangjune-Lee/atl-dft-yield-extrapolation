"""Latent-vector ablation of every held-out ligand of the public splits (11 ligands, MoLFormer, seeds 40-49). Reads the saved checkpoints on Apple MPS, no training.

For a held-out ligand with latent z_h and the training ligands of its class with latents z_tr,k (the rows of T):
  z_par = projection of z_h on span(T) (through the origin), z_perp = z_h - z_par, z_l = 0 is the prediction without a ligand.
Each vector replaces the ligand latent in the 480 test reactions of that ligand: yhat(z_h), yhat(0), yhat(z_par), yhat(z_perp).
Also records the combined training-subspace decomposition S_tr^all = span(S_tr^mono U S_tr^bis) (dimension 8-9, *_all columns; ESI Section S3).
Scaling z_par down along t*z_par for t in (1.0, 0.8, 0.6, 0.4, 0.2, 0.0) records rmse_par_{08,06,04,02}_zero and checks strict monotonic
decrease of RMSE(yhat(t*z_par), yhat(0)) in par_scale_monotonic (Section 2.3: 220/220 trajectories across yield-only and ATL-shuffled).

rmse_unit_par, rmse_unit_perp and rmse_unit_rand give the sensitivity of the prediction to a direction: the RMSE between yhat(0) and yhat(u) for the
unit vector u along z_par, along z_perp and along 20 random directions orthogonal to the training ligands (mean over them).
rmse_held_train compares yhat(z_h) with the mean of the predictions that the training ligands of the class get in the same reactions.

Plane (SM_Test3, dppf and dtbpf): Xantphos is the only training bisphosphine, so z_h = x*u_par + y*u_perp with the unit vectors along z_par and
z_perp. The RMSE between yhat(x*u_par + y*u_perp) and yhat(0) is computed on a grid of (x, y) for every seed.

Writes heldout_latent_ablation.csv and heldout_latent_plane.npz to analysis/ (or --out-dir DIR). Usage (from the repository root):
    python codes/posthoc/heldout_latent_ablation.py [--out-dir DIR]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

V6 = next(p for p in (Path(__file__).resolve().parents[2], Path.cwd()) if (p / "codes" / "train_public.py").is_file())
OUT = Path(sys.argv[sys.argv.index("--out-dir") + 1]).resolve() if "--out-dir" in sys.argv else V6 / "analysis"
os.chdir(V6)
sys.path.insert(0, str(V6 / "codes"))

import train_public as tp  # noqa: E402

SEEDS = tuple(range(40, 50))
MODELS = (("single_task", "lam0", ""), ("concerted_shuffled", "lam0.01", "_shufqm"), ("concerted_matched", "lam0.01", ""))
HELD = {
    "SM_Test1": ("AmPhos", "CataCXium A", "Xantphos"),
    "SM_Test2": ("P(Ph)3", "P(Cy)3", "P(o-Tol)3"),
    "SM_Test3": ("P(tBu)3", "dppf", "dtbpf"),
    "SM_Test4": ("SPhos", "XPhos"),
}
BIS = ("Xantphos", "dppf", "dtbpf")

GRID_X, GRID_Y = np.linspace(-1.0, 9.0, 51), np.linspace(-1.0, 5.0, 31)
SCALE_T = (1.0, 0.8, 0.6, 0.4, 0.2, 0.0)


def r2(p, t): return float(1.0 - np.mean((p - t) ** 2) / np.var(t))
def rmse(p, q): return float(np.sqrt(np.mean((p - q) ** 2)))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    m = tp.load_base(["SM_Test3", *tp.TARGETS, "--lambda-qm", "0.01"])
    m._configure_all_descriptor_candidates()
    dev = m.get_device(); assert dev.type == "mps"
    cache = torch.load(str(m.ENCODER_CACHE_PATH), map_location="cpu", weights_only=True)["embeddings"]
    name = {m.canonicalize_smiles(s): n for s, n in m.PERERA_LIGAND_SMILES_TO_NAME.items() if s}
    smi = {n: s for s, n in name.items()}; assert len(smi) == 11, smi
    X = {n: cache[s].float().to(dev) for n, s in smi.items()}
    assert sorted(h for v in HELD.values() for h in v) == sorted(smi)

    rows, plane = [], {}; rng = np.random.default_rng(0); rng_all = np.random.default_rng(1); canon = {}
    for split, held in HELD.items():
        for mn, lam, tag in MODELS:
            for seed in SEEDS:
                tr, va, te = m.load_prepared_role_split(split, seed)
                nm = lambda d: d["ligand"].map(lambda x: "" if not x else canon.setdefault(x, name[m.canonicalize_smiles(x)]))
                train = set(nm(tr)) | set(nm(va)); assert not train & set(held)
                hits = sorted((m.ROOT / "checkpoints" / mn).glob(f"{mn}_mdelta_*_{split}_s{seed}_{lam}{tag}_*.pt")); assert len(hits) == 1, hits
                ck = torch.load(hits[0], map_location="cpu", weights_only=False)
                model = m.ReactionConditionModel(dropout=m.DROPOUT, qm_sources=tuple(ck.get("qm_sources", (m.MONO_QM_SOURCE, m.BIDENTATE_QM_SOURCE))), load_encoder=False)
                model.load_trainable_checkpoint(ck); model = model.to(dev).eval()
                anchors_all = sorted(n for n in train if n)
                with torch.no_grad():
                    Td_all = torch.stack([(model.bidentate_ligand_mlp if a in BIS else model.mono_ligand_mlp)(X[a].unsqueeze(0))[0] for a in anchors_all]).cpu().double().numpy()
                for h in held:
                    mlp = model.bidentate_ligand_mlp if h in BIS else model.mono_ligand_mlp
                    anchors = sorted(n for n in train if n and (n in BIS) == (h in BIS))
                    sub = te[nm(te) == h].reset_index(drop=True); assert len(sub) == 480
                    with torch.no_grad():
                        z = mlp(X[h].unsqueeze(0))[0]; T = mlp(torch.stack([X[a] for a in anchors]))
                        Td, zd = T.cpu().double().numpy(), z.cpu().double().numpy()
                        par = Td.T @ np.linalg.lstsq(Td.T, zd, rcond=None)[0]; perp = zd - par
                        par_all = Td_all.T @ np.linalg.lstsq(Td_all.T, zd, rcond=None)[0]; perp_all = zd - par_all
                        parts = []
                        for e, o, _l, b, s, _ml, mb, _mbi, y in m.make_loader(m.make_role_dataset(sub), cache, 480, False, seed=seed, device=dev):
                            ze, zo = model.electrophile_mlp(e), model.organoboron_mlp(o)
                            rxn = model.reactant_mlp(torch.cat([ze, zo, (ze - zo).abs(), ze * zo], dim=-1))
                            parts.append((rxn, model.solvent_mlp(s) + mb.reshape(-1, 1) * model.base_mlp(b), y * m.YIELD_SCALE))
                        rxn, base, y = (torch.cat(q) for q in zip(*parts)); t = y.cpu().double().numpy()

                        def yhat(v):
                            c = base + torch.as_tensor(v, dtype=base.dtype, device=dev)
                            return (model.yield_regressor(torch.cat([rxn, c, (rxn - c).abs(), rxn * c], dim=-1)).squeeze(-1) * m.YIELD_SCALE).cpu().double().numpy()

                        ph, p0, pp, pq = yhat(zd), yhat(np.zeros_like(zd)), yhat(par), yhat(perp)
                        pp_all, pq_all = yhat(par_all), yhat(perp_all)
                        rmse_t = {t_s: (rmse(pp, p0) if t_s == 1.0 else 0.0 if t_s == 0.0 else rmse(yhat(t_s * par), p0)) for t_s in SCALE_T}
                        mono = all(rmse_t[SCALE_T[i]] > rmse_t[SCALE_T[i + 1]] for i in range(len(SCALE_T) - 1))
                        pt = np.mean([yhat(v) for v in Td], axis=0)   # mean prediction of the training ligands of the class
                        if split == "SM_Test3" and h in BIS and mn != "concerted_matched":
                            a, b = par/np.linalg.norm(par), perp/np.linalg.norm(perp)
                            plane[f"{mn}|{h}|{seed}"] = np.array([[rmse(yhat(x*a + y_*b), p0) for x in GRID_X] for y_ in GRID_Y])
                            plane[f"point|{mn}|{h}|{seed}"] = np.array([np.linalg.norm(par), np.linalg.norm(perp), float(Td[0] @ a), rmse(ph, p0)])   # held-out ligand, Xantphos
                        unit = lambda v: rmse(yhat(v/np.linalg.norm(v)), p0)
                        Q = np.linalg.qr(Td.T)[0]; rand = rng.normal(size=(20, len(zd))); rand -= (rand @ Q) @ Q.T
                        up, uq, ur = unit(par), unit(perp), float(np.mean([unit(v) for v in rand]))
                        Q_all = np.linalg.qr(Td_all.T)[0]; rand_all = rng_all.normal(size=(20, len(zd))); rand_all -= (rand_all @ Q_all) @ Q_all.T
                        up_all, uq_all, ur_all = unit(par_all), unit(perp_all), float(np.mean([unit(v) for v in rand_all]))
                    rows.append(dict(representation="MoLFormer", split=split, held_out=h, ligand_class="bis" if h in BIS else "mono", n_train=len(anchors), model=mn, seed=seed,
                                     norm_held=np.linalg.norm(zd), norm_par=np.linalg.norm(par), norm_perp=np.linalg.norm(perp), measured_mean=t.mean(),
                                     mean_held=ph.mean(), mean_zero=p0.mean(), mean_par=pp.mean(), mean_perp=pq.mean(),
                                     r2_held=r2(ph, t), r2_zero=r2(p0, t), r2_par=r2(pp, t), r2_perp=r2(pq, t),
                                     rmse_held_zero=rmse(ph, p0), rmse_par_zero=rmse(pp, p0), rmse_perp_zero=rmse(pq, p0), rmse_held_train=rmse(ph, pt), rmse_unit_par=up, rmse_unit_perp=uq, rmse_unit_rand=ur, r_held_zero=float(np.corrcoef(ph, p0)[0, 1]),
                                     rmse_par_08_zero=rmse_t[0.8], rmse_par_06_zero=rmse_t[0.6], rmse_par_04_zero=rmse_t[0.4], rmse_par_02_zero=rmse_t[0.2], par_scale_monotonic=bool(mono),
                                     n_train_all=len(anchors_all), norm_par_all=np.linalg.norm(par_all), norm_perp_all=np.linalg.norm(perp_all),
                                     mean_par_all=pp_all.mean(), mean_perp_all=pq_all.mean(), r2_par_all=r2(pp_all, t), r2_perp_all=r2(pq_all, t),
                                     rmse_par_zero_all=rmse(pp_all, p0), rmse_perp_zero_all=rmse(pq_all, p0),
                                     rmse_unit_par_all=up_all, rmse_unit_perp_all=uq_all, rmse_unit_rand_all=ur_all))
            print(split, mn, "done", flush=True)
    d = pd.DataFrame(rows); d.to_csv(OUT / "heldout_latent_ablation.csv", index=False)
    np.savez_compressed(OUT / "heldout_latent_plane.npz", grid_x=GRID_X, grid_y=GRID_Y, **plane)
    for mn, _, _ in MODELS:
        s_m = d[d.model == mn]
        print(f"z_par scaling monotonic ({mn}): {int(s_m.par_scale_monotonic.sum())}/{len(s_m)}")
    s_2 = d[d.model.isin(("single_task", "concerted_shuffled"))]
    print(f"z_par scaling monotonic (yield-only + ATL-shuffled): {int(s_2.par_scale_monotonic.sum())}/{len(s_2)}")


if __name__ == "__main__":
    main()
