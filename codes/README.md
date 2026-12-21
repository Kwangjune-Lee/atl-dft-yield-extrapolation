# `codes/` — Pipeline & Script Reference

All scripts are executed from the repository root (`atl-dft-yield-extrapolation/`) and read/write under `data/`, `logs/`, `predictions/`, `checkpoints/`, and `analysis/`.

---

## 1. Execution Environment & Apple Silicon MPS Consistency

- **Reference software versions**: Python `3.13.11`, PyTorch `2.11.0`, Transformers `5.6.2`, RDKit `2026.09.1`, NumPy `2.4.2`, Pandas `3.0.2`, SciPy `1.18.1`, scikit-learn `1.9.1` (set `QM_PYTHON=/path/to/python` when running `codes/run/*.sh` if not active on `PATH`).
- **Apple Silicon MPS consistency**:
  - All `3,760` primary training runs (`3,720` retained `.pt` checkpoints + `40` diagnostic single-corpus shuffled ablation runs; `3,680` `.npz` out-of-sample test prediction archives), all `4` MoLFormer encoder caches (`data/encoder_cache/*.pt`), and all `639` prospective nested inner-CV Yield-only models (`posthoc/prospective_alignment.py`) were trained and evaluated on **Apple Silicon MPS (`--device mps`)**.
- **Encoder cache note (`data/encoder_cache/*.pt`)**: `models/model*.py` verifies cache provenance and regenerates the cache if executed on a different device or package version; back up `data/encoder_cache/*.pt` before running `train_*.py` on non-MPS hardware.

---

## 2. Four-Stage Pipeline Inventory

### Stage 1. Data Preparation & Split Construction (`codes/data/`)
| Script | Purpose |
|---|---|
| `data/prepare_data.py` | Canonicalizes Perera Suzuki–Miyaura yields and external kraken/Dotson DFT libraries, verifies zero overlap, and writes deterministic SM public & Mono-LOLO splits (`tmQMg-L` filtering/deduplication runs at load time in `train_mono_lolo_tmqmg.py`) |
| `data/prepare_data_cn_coupling.py` | Canonicalizes Ahneman Buchwald–Hartwig C–N yields and Gao aryl-halide DFT descriptors, verifies zero overlap, and writes deterministic 15-fold C–N LOAO splits |

### Stage 2. Model Architectures, CLI Entry Points & Runners (`codes/models/`, `codes/train_*.py`, `codes/run/`)
| Script | Purpose |
|---|---|
| `models/model.py` | SM Public splits (`SM_Test1–Test4`) architecture (separate monophosphine/bisphosphine MLPs + additive condition pooling) |
| `models/model_mono_lolo.py` | SM Mono-LOLO 8-fold architecture (monophosphine MLP) |
| `models/model_cn_coupling.py` | Ahneman C–N LOAO 15-fold architecture (aryl-halide MLP + additive condition pooling) |
| `start_point_rule.py` | Automatic 1-epoch seed-40 loss-scale balancing rule $\lambda_{qm}^* = 10^{\lfloor \log_{10}(L_{\mathrm{yield}}/L_{qm})\rfloor}$ |
| `train_public.py` | SM Public splits training entry point (`single_task`, `concerted_matched`, `concerted_shuffled`, `input_feature`, `input_feature_molformer`, mono/bis-only) |
| `train_mono_lolo.py` | SM Mono-LOLO training entry point (6 kraken descriptor sets) |
| `train_mono_lolo_tmqmg.py` | SM Mono-LOLO training entry point (3 tmQMg-L descriptor sets: `tmqmg_steric`, `tmqmg_electronic`, `tmqmg_all`) |
| `train_cn_coupling.py` | Ahneman C–N LOAO training entry point (3 Gao ArX sets: `carbon`, `all`, `global`) |
| `train_fingerprint.py` | 2D fingerprint (`maccs` 167-bit, `morgan` ECFP4 2048-bit) training wrapper (SM Mono-LOLO & Test3) |
| `run/public_models.sh` | Runs all 9 SM Public-split model families × 10 seeds on MPS |
| `run/mono_lolo.sh` | Runs all 9 SM Mono-LOLO DFT sets × 10 seeds on MPS |
| `run/cn_coupling.sh` | Runs all 3 C–N LOAO ArX sets × 10 seeds on MPS |
| `run/fingerprints.sh` | Runs MACCS & Morgan ECFP4 (SM Mono-LOLO $\lambda_{qm}^*=0.1$, $\lambda_{qm}=0.01$ and MACCS Test3) × 10 seeds on MPS |

### Stage 3. Result Aggregation & End-to-End Verification (`codes/aggregate/`)
```bash
python codes/aggregate/rebuild_and_verify.py
```
| Script | Purpose |
|---|---|
| `aggregate/rebuild_and_verify.py` | Rebuilds aggregated CSV tables from run stdouts/predictions and verifies all reference numbers and MPS cache provenance |
| `aggregate/unified_pooled_summary.py` | Builds unified 16-config master summary (`unified_pooled_r2_summary.csv`) and flat(8) monophosphine summary (`public_flat8_monophosphine.csv`) |
| `aggregate/public_runs.py` | Parses per-seed Public-split stdouts → `public_<model>_runs.csv` |
| `aggregate/public_table.py` | Builds Public-split comparison and paired-contrast tables (`public_table.csv`, `public_all_runs.csv`, `public_contrasts.csv`) |
| `aggregate/public_by_ligand.py` | Per-ligand test $R^2$ on Public splits (`public_by_ligand.csv`, `public_by_ligand_runs.csv`) |
| `aggregate/public_bis_only_shuffled.py` | Bisphosphine-only shuffled control contrasts (`public_bis_only_shuffled_contrasts.csv`) |
| `aggregate/input_feature_molformer_runs.py` | Aggregates `input_feature_molformer` runs (`public_input_feature_molformer*.csv`) |
| `aggregate/cell_mean_baseline.py` | Model-free condition cell-mean baseline (`public_cell_mean.csv`) |
| `aggregate/ligand_mean_yield.py` | Perera per-ligand measured yield summary (`ligand_mean_yield.csv`) |
| `aggregate/mono_lolo_runs.py` | Single-configuration Mono-LOLO stdout summary |
| `aggregate/mono_lolo_table.py` | Mono-LOLO 9-set per-seed, fold-mean, and contrast tables (`mono_lolo_{descriptor_sets,contrasts,per_seed}.csv`) |
| `aggregate/descriptor_training_loss.py` | Per-epoch auxiliary training loss $L_{qm}$ trajectories (`aux_head_training_loss.csv`) |
| `aggregate/start_point_rule_public.py` | Public-split 1-epoch pilot loss-ratio table (`start_point_rule_public.csv`) |
| `aggregate/start_point_rule_lolo.py` | Mono-LOLO 1-epoch pilot loss-ratio table (`start_point_rule_lolo.csv`) |

### Stage 4. Mechanistic, Alignment & Prospective Post-hoc Scripts (`codes/posthoc/`)
| Script | Purpose |
|---|---|
| `posthoc/ligand_latents.py` | Exports 64-d ligand-MLP latents on Public splits (`ligand_latents.npz`, `ligand_latents_index.csv`; requires `checkpoints/`) |
| `posthoc/ligand_latent_dimension.py` | Computes external-corpus effective dimensionality PR & PC1 (`ligand_latent_dimension.csv`) |
| `posthoc/heldout_latent_ablation.py` | Subspace decomposition ($z_\parallel, z_\perp, \hat{y}(0)$; class-specific $S_{\mathrm{tr}}^{\mathrm{cls}}$ and combined $S_{\mathrm{tr}}^{\mathrm{all}}$ `*_all` columns; `heldout_latent_ablation.csv`, `heldout_latent_plane.npz`; requires `checkpoints/`) |
| `posthoc/bisphosphine_decollapse_counterfactual.py` | Bisphosphine counterfactual latent checks (`bisphosphine_decollapse_counterfactual.csv`; requires `checkpoints/`) |
| `posthoc/heldout_prediction_tracking.py` | Condition-wise Pearson tracking of held-out ligand predictions (`heldout_prediction_tracking.csv`) |
| `posthoc/bis_level_offset.py` | Bisphosphine $1 - R^2$ mean-offset decomposition (`bis_level_offset.csv`) |
| `posthoc/heldout_placement.py` | SM Mono-LOLO & Public held-out $\rho_{ZY}, \rho_{ZD}, \rho_{DY}$ (`heldout_placement*.csv`, `monophosphine_pair_similarity.csv`; requires `checkpoints/`) |
| `posthoc/cn_coupling_placement.py` | C–N LOAO error decomposition & $\rho_{ZY}, \rho_{ZD}, \rho_{DY}$ (`cn_coupling_{error_parts,heldout_placement}*.csv`; requires `checkpoints/`) |
| `posthoc/fingerprint_analysis.py` | MACCS & Morgan ECFP4 Mono-LOLO and MACCS Test3 post-hoc analysis (`fingerprint_*.csv`; requires `checkpoints/`) |
| `posthoc/prospective_alignment.py` | Zero-leakage nested inner-CV and in-train contrast (`prospective_alignment_*.csv`; Part A reads `checkpoints/`, Part B trains 639 Yield-only models from cached embeddings) |
| `posthoc/test_predictions_from_checkpoints.py` | Utility to regenerate `.npz` test predictions from saved `.pt` checkpoints without retraining |
