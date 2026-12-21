"""Self-contained reproduction check: regenerate every result table from the run stdouts in the repository root and compare
the headline numbers with the reference values written below. Exit code 1 on any mismatch.
Run from the repository root:  python codes/aggregate/rebuild_and_verify.py          (CPU, < 1 min; does not retrain anything)"""
import subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import torch
V6 = Path(__file__).resolve().parents[2]; A = V6 / "analysis"
PY = sys.executable
def run(*cmd):
    r = subprocess.run([PY, *cmd], cwd=V6, capture_output=True, text=True)
    if r.returncode: raise SystemExit(f"{cmd} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
for model in ("single_task", "concerted_matched", "concerted_shuffled", "input_feature", "input_feature_molformer",
              "concerted_bis_only", "concerted_mono_only", "concerted_bis_only_shuffled", "concerted_mono_only_shuffled"):
    run("codes/aggregate/public_runs.py", model)
for s in (["codes/aggregate/cell_mean_baseline.py"], ["codes/aggregate/public_table.py"], ["codes/aggregate/public_by_ligand.py"],
          ["codes/aggregate/public_bis_only_shuffled.py"],
          ["codes/aggregate/input_feature_molformer_runs.py"], ["codes/aggregate/descriptor_training_loss.py"],
          ["codes/aggregate/start_point_rule_public.py"], ["codes/aggregate/start_point_rule_lolo.py"],
          ["codes/aggregate/mono_lolo_table.py"],
          ["codes/aggregate/ligand_mean_yield.py"], ["codes/posthoc/ligand_latent_dimension.py"],
          ["codes/aggregate/unified_pooled_summary.py"]): run(*s)
fails = []
def check(name, got, want, tol=5e-4):
    ok = abs(float(got) - float(want)) <= tol
    print(f"{'OK  ' if ok else 'FAIL'} {name}: {float(got):.4f} (expected {want})")
    if not ok: fails.append(name)
# Public splits (Fig. 2 / Table S3) macro & Test3
t1 = pd.read_csv(A / "public_table.csv").set_index("model")
for lab, want in (("cell_mean", 0.443), ("single_task λ=0", 0.401), ("concerted_matched λ*=0.01", 0.515), ("concerted_shuffled λ*", 0.472),
                  ("input_feature", 0.480), ("concerted_bis_only", 0.498),
                  ("concerted_mono_only", 0.401)):
    check(f"Public macro {lab}", t1.loc[lab, "macro"], want)
for lab, col, want in (("concerted_matched λ*=0.01", "SM_Test3", 0.541), ("single_task λ=0", "SM_Test3", 0.153)):
    check(f"Public {lab} {col}", float(str(t1.loc[lab, col]).split(" ± ")[0]), want)
c1 = pd.read_csv(A / "public_contrasts.csv").set_index("contrast")
for lab, want in (("concerted_matched−single_task total gain", 0.115),
                  ("concerted_matched−concerted_shuffled matched-descriptor component", 0.043),
                  ("concerted_shuffled−single_task descriptor-task component", 0.071), ("concerted_bis_only−single_task", 0.097)):
    check(f"contrast {lab} macro", c1.loc[lab, "macro Δ"], want)
check("contrast concerted_matched−single_task Test3", c1.loc["concerted_matched−single_task total gain", "SM_Test3"], 0.389)
# λ* rule (§2): λ* of every split (public, Mono-LOLO) is 0.01
for name, frame in (("public", pd.read_csv(A / "start_point_rule_public.csv")), ("LOLO", pd.read_csv(A / "start_point_rule_lolo.csv"))):
    for split, lam in zip(frame.split, frame.lambda_split):
        check(f"lambda* {name} {split}", lam, 0.01, 1e-9)
# SI bisphosphine-only task with shuffled targets
c5 = pd.read_csv(A / "public_bis_only_shuffled_contrasts.csv").set_index("contrast")
check("concerted_bis_only_shuffled−single_task Test3",
      c5.loc["concerted_bis_only_shuffled−single_task bisphosphine descriptor-task component", "SM_Test3"], 0.353)
check("concerted_bis_only−concerted_bis_only_shuffled Test3",
      c5.loc["concerted_bis_only−concerted_bis_only_shuffled bisphosphine matched-descriptor component", "SM_Test3"], 0.026)
# Mono-LOLO (Table S5, 8-fold macro means) and contrasts
e2 = pd.read_csv(A / "mono_lolo_descriptor_sets.csv").set_index("fold").loc["mean"]
for cfg, want in (("concerted_matched_all", 0.641), ("concerted_matched_boltz", 0.637), ("concerted_matched_delta", 0.6545),
                  ("concerted_matched_vburminconf", 0.620), ("concerted_matched_min", 0.608), ("concerted_matched_max", 0.655),
                  ("concerted_shuffled_delta", 0.586), ("single_task", 0.577)):
    check(f"Mono-LOLO 8-fold mean {cfg}", e2[cfg], want)
e2c = pd.read_csv(A / "mono_lolo_contrasts.csv").set_index("contrast")
for lab, want in (("concerted_matched_delta − single_task", 0.078), ("concerted_matched_delta − concerted_shuffled_delta", 0.068),
                  ("concerted_matched_delta − concerted_matched_all", 0.014), ("concerted_matched_delta − concerted_matched_max", 0.000),
                  ("concerted_matched_delta − concerted_matched_min", 0.047)):
    check(f"Mono-LOLO contrast {lab}", e2c.loc[lab, "mean_delta"], want)
# descriptor-specific effect (matched − shuffled) of every descriptor set
for s, want in (("max", 0.069), ("all", 0.057), ("boltz", 0.056), ("vburminconf", 0.032), ("min", 0.020),
                ("tmqmg_steric", 0.043), ("tmqmg_all", 0.010), ("tmqmg_electronic", -0.003)):
    check(f"Mono-LOLO descriptor-specific effect {s}", e2c.loc[f"concerted_matched_{s} − concerted_shuffled_{s}", "mean_delta"], want)
# Per-ligand public-split spot checks (Table S4a)
lig = pd.read_csv(A / "public_by_ligand_runs.csv").groupby(["model", "split", "ligand"]).r2.mean()
check("Table S4a single_task dtbpf", lig.loc[("single_task", "SM_Test3", "dtbpf")], -0.324)
check("Table S4a concerted_bis_only dtbpf", lig.loc[("concerted_bis_only", "SM_Test3", "dtbpf")], 0.548)
check("Table S4a concerted_matched P(o-Tol)3", lig.loc[("concerted_matched", "SM_Test2", "P(o-Tol)3")], 0.689)
# Table 1 unified 16-row pooled R2 master summary (14 primary + 2 fixed-weight controls)
u = pd.read_csv(A / "unified_pooled_r2_summary.csv")
check("Table 1 row count (14 primary + 2 controls)", len(u), 16, 1e-9)
u_idx = u.set_index(["dataset", "representation", "target_set", "lambda_qm"])
for key, want_dr, want_eff, want_pos in (
    (("SM_MonoLOLO", "MoLFormer", "tmqmg_steric", 0.01), 0.363, 0.038, 10),
    (("SM_MonoLOLO", "MoLFormer", "delta", 0.01), 0.262, 0.061, 10),
    (("SM_MonoLOLO", "MoLFormer", "max", 0.01), 0.234, 0.062, 10),
    (("SM_MonoLOLO", "MoLFormer", "all", 0.01), 0.221, 0.052, 10),
    (("SM_MonoLOLO", "MoLFormer", "boltz", 0.01), 0.167, 0.052, 10),
    (("SM_MonoLOLO", "MoLFormer", "vburminconf", 0.01), 0.113, 0.030, 10),
    (("SM_MonoLOLO", "MoLFormer", "tmqmg_all", 0.01), -0.172, 0.006, 8),
    (("SM_MonoLOLO", "MoLFormer", "min", 0.01), -0.177, 0.019, 9),
    (("SM_MonoLOLO", "MoLFormer", "tmqmg_electronic", 0.01), -0.382, -0.005, 3),
    (("CN_LOAO", "MoLFormer", "ArX_carbon", 0.01), -0.320, -0.009, 4),
    (("CN_LOAO", "MoLFormer", "ArX_all", 0.01), -0.423, -0.014, 3),
    (("CN_LOAO", "MoLFormer", "ArX_global", 0.01), -0.680, -0.083, 0),
    (("SM_MonoLOLO", "MACCS", "delta", 0.1), 0.012, 0.018, 5),
    (("SM_MonoLOLO", "Morgan_ECFP4", "delta", 0.1), -0.001, -0.003, 4),
    (("SM_MonoLOLO", "MACCS", "delta", 0.01), 0.012, 0.008, 6),
    (("SM_MonoLOLO", "Morgan_ECFP4", "delta", 0.01), -0.001, -0.070, 2),
):
    row = u_idx.loc[key]
    label = f"{key[1]} {key[2]} lam={key[3]}"
    check(f"Table 1 dRho {label}", row.delta_rho, want_dr, 6e-4)
    check(f"Table 1 effect {label}", row.effect_pooled_mean, want_eff, 6e-4)
    check(f"Table 1 pos seeds {label}", row.effect_pooled_pos, want_pos, 1e-9)
# Section S8 prospective nested inner-CV summary (14 primary configs, Apple Silicon MPS)
pr = pd.read_csv(A / "prospective_alignment_summary.csv")
check("Table S8 row count", len(pr), 14, 1e-9)
check("Section S8 MPS device consistency", int((pr.device == "mps").all()), 1, 1e-9)
check("Section S8 Spearman(dRho_inner, dRho)", spearmanr(pr.inner_delta_rho_mean, pr.ho_delta_rho)[0], 1.0000, 5e-4)
check("Section S8 Spearman(dRho_inner, effect)", spearmanr(pr.inner_delta_rho_mean, pr.effect_pooled_mean)[0], 0.9165, 5e-4)
check("Section S8 C-N positive inner folds", int(pr[pr.dataset == "CN_LOAO"].inner_folds_pos.sum()), 0, 1e-9)
# MPS consistency check on all MoLFormer encoder caches
for cp in sorted((V6 / "data/encoder_cache").glob("*.pt")):
    ident = torch.load(cp, map_location="cpu", weights_only=True).get("identity", {})
    check(f"Encoder cache MPS device ({cp.name})", 1 if ident.get("device") == "mps" else 0, 1, 1e-9)
print(f"\n{len(fails)} mismatches" if fails else "\nALL REFERENCE NUMBERS REPRODUCED"); sys.exit(1 if fails else 0)
