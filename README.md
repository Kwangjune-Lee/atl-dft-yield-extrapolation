# ATL-DFT Reaction Yield Extrapolation

Reproducible codebase, deterministic data splits, out-of-sample prediction archives, and aggregated analysis pipeline for auxiliary-task learning (ATL) with density functional theory (DFT) descriptors in out-of-sample reaction yield prediction.

*(Manuscript citation details will be added upon formal publication.)*

---

## 1. Quick Verification (CPU, < 1 min, No Retraining)

Verify all aggregated result tables, primary 10-seed benchmark configurations, prospective nested inner-CV summaries, and Apple Silicon MPS encoder-cache provenance directly from the archived run logs and predictions:

```bash
python codes/aggregate/rebuild_and_verify.py
```

Expected final line: `ALL REFERENCE NUMBERS REPRODUCED`.

---

## 2. Repository Structure

```text
atl-dft-yield-extrapolation/
├── README.md                  # Repository overview and pipeline quickstart
├── codes/
│   ├── README.md              # Detailed CLI reference and script inventory
│   ├── data/                  # Stage 1: canonicalization, overlap checks, and deterministic splits
│   ├── models/                # Stage 2 (core): neural architectures (SM public, SM Mono-LOLO, C–N LOAO)
│   ├── train_*.py             # Stage 2 (CLI): training entry points + start_point_rule.py
│   ├── run/                   # Stage 2 (runners): reproducible shell pipelines on Apple Silicon MPS
│   ├── aggregate/             # Stage 3: log/prediction aggregation and rebuild_and_verify.py
│   └── posthoc/               # Stage 4: latent ablation, placement/alignment, fingerprints, prospective CV
├── data/                      # Raw/canonicalized reaction tables, external DFT libraries, splits, MPS caches
├── logs/                      # Run logs and stdout records (seeds 40–49)
├── predictions/               # Out-of-sample test predictions (3,680 .npz archives, seeds 40–49)
└── analysis/                  # Aggregated CSV/NPZ tables backing all benchmark and mechanistic analyses
```

*(Trained `.pt` model weights in `checkpoints/` can be regenerated locally via Stage 2 below; all out-of-sample predictions and aggregated latent/alignment tables are included in `predictions/` and `analysis/`.)*

---

## 3. Model Regime Terminology

| Regime | Codebase run tag | Description |
|---|---|---|
| **Yield-only** | `single_task` | Yield MSE only ($\lambda_{qm} = 0$) |
| **ATL-matched** | `concerted_matched` | Joint yield + linear auxiliary DFT head ($L = L_{\mathrm{yield}} + \lambda_{qm}^* L_{qm}$) |
| **ATL-shuffled** | `concerted_shuffled` | Target-permutation control (molecule–descriptor rows permuted once per seed) |
| **Input feature** | `input_feature` | Direct DFT descriptors supplied as model inputs (inference-time DFT required) |
| **Input feature + MoLFormer** | `input_feature_molformer` | Direct DFT descriptors concatenated with frozen MoLFormer embeddings |

---

## 4. Reproducible 4-Stage Pipeline

### Environment & Hardware Provenance
- **Reference environment**: Python `3.13.11`, PyTorch `2.11.0`, Transformers `5.6.2`, RDKit `2026.09.1`, NumPy `2.4.2`, Pandas `3.0.2`, SciPy `1.18.1`, scikit-learn `1.9.1`.
- **Device consistency (100% Apple Silicon MPS)**:
  - All `3,760` primary training runs (`3,720` checkpointed runs plus `40` log/prediction-only diagnostic shuffled ablation runs; `3,680` `.npz` out-of-sample prediction archives across `public`, `mono_lolo`, `cn_coupling`, and `fingerprints`, deterministic seeds `40–49`), all `4` MoLFormer encoder caches (`data/encoder_cache/*.pt`), and all `639` prospective nested inner-CV models (`codes/posthoc/prospective_alignment.py`, uniform deterministic seeds `40–42`) were trained and evaluated consistently on **Apple Silicon MPS** (`device = "mps"`) in the reference environment above.

### Stage 1 — Data Preparation & Overlap Verification
```bash
python codes/data/prepare_data.py
python codes/data/prepare_data_cn_coupling.py
```

### Stage 2 — Model Training (Apple Silicon MPS, Seeds 40–49)
```bash
zsh codes/run/public_models.sh                                  # SM Test1–Test4 (9 model families)
zsh codes/run/mono_lolo.sh                                      # SM Mono-LOLO (9 DFT sets, MoLFormer)
zsh codes/run/cn_coupling.sh carbon single_task                 # C–N LOAO Yield-only (15 folds)
zsh codes/run/cn_coupling.sh carbon concerted_matched concerted_shuffled
zsh codes/run/cn_coupling.sh all    concerted_matched concerted_shuffled
zsh codes/run/cn_coupling.sh global concerted_matched concerted_shuffled
zsh codes/run/fingerprints.sh                                   # MACCS & Morgan ECFP4 (SM Mono-LOLO & Test3)
```

### Stage 3 — Aggregation & Reference Verification
```bash
python codes/aggregate/rebuild_and_verify.py
```

### Stage 4 — Mechanistic & Prospective Post-hoc Analyses
```bash
python codes/posthoc/ligand_latents.py                          # Extract 64-d ligand latents (public splits)
python codes/posthoc/ligand_latent_dimension.py                 # Effective dimensionality PR & PC1
python codes/posthoc/heldout_latent_ablation.py                 # Subspace ablation z_||, z_perp, y(0) (class & combined *_all)
python codes/posthoc/bisphosphine_decollapse_counterfactual.py  # Bisphosphine counterfactual checks
python codes/posthoc/heldout_prediction_tracking.py             # Condition-wise yield tracking
python codes/posthoc/bis_level_offset.py                        # Bisphosphine mean-offset decomposition
python codes/posthoc/heldout_placement.py                       # SM held-out rho_ZY, rho_ZD, rho_DY
python codes/posthoc/cn_coupling_placement.py --qm-targets carbon  # Repeat with --qm-targets all / global
python codes/posthoc/fingerprint_analysis.py                    # MACCS/Morgan Mono-LOLO & Test3
python codes/aggregate/unified_pooled_summary.py                # Unified 16-config summary & flat(8) monophosphine table
python codes/posthoc/prospective_alignment.py --device mps --workers 8  # Prospective zero-leakage nested inner CV
```

---

## 5. Analysis Outputs Summary

| Analysis group | Generating script(s) | Output file(s) in `analysis/` |
|---|---|---|
| **SM Public splits (Test1–Test4) benchmarks** | `aggregate/public_table.py`, `aggregate/public_runs.py` | `public_table.csv`, `public_all_runs.csv`, `public_contrasts.csv`, `public_bis_only_shuffled_contrasts.csv` |
| **Subspace ablation & origin-shift decomposition** | `posthoc/heldout_latent_ablation.py`, `bis_level_offset.py`, `heldout_prediction_tracking.py`, `bisphosphine_decollapse_counterfactual.py` | `heldout_latent_ablation.csv`, `heldout_latent_plane.npz`, `bis_level_offset.csv`, `heldout_prediction_tracking.csv`, `bisphosphine_decollapse_counterfactual.csv` |
| **External-corpus effective dimensionality (PR / PC1)** | `posthoc/ligand_latents.py`, `ligand_latent_dimension.py` | `ligand_latents.npz`, `ligand_latent_dimension.csv` |
| **Loss-scale balancing rule ($\lambda_{qm}^*$)** | `aggregate/start_point_rule_{public,lolo}.py` | `start_point_rule_{public,lolo}.csv` |
| **Auxiliary head training loss ($L_{qm}$) dynamics** | `aggregate/descriptor_training_loss.py` | `aux_head_training_loss.csv` |
| **Axis 1: SM Mono-LOLO (9 DFT sets)** | `posthoc/heldout_placement.py`, `aggregate/mono_lolo_table.py`, `aggregate/unified_pooled_summary.py` | `heldout_placement.csv`, `heldout_placement_descriptors.csv`, `mono_lolo_per_seed.csv`, `mono_lolo_descriptor_sets.csv`, `public_flat8_monophosphine.csv` |
| **Axis 2: C–N LOAO (3 ArX sets)** | `posthoc/cn_coupling_placement.py`, `aggregate/unified_pooled_summary.py` | `cn_coupling_error_parts{,_all,_global}.csv`, `cn_coupling_heldout_placement{,_all,_global}.csv` |
| **Axis 3: 2D Fingerprint swaps & unified 16-config summary** | `posthoc/fingerprint_analysis.py`, `aggregate/unified_pooled_summary.py` | `fingerprint_mono_lolo_*.csv`, `fingerprint_test3_maccs_runs.csv`, `unified_pooled_r2_summary.csv` |
| **Prospective zero-leakage nested inner CV** | `posthoc/prospective_alignment.py` | `prospective_alignment_{summary,per_fold,public}.csv` |
