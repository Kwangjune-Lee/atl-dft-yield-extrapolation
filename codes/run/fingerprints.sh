#!/bin/zsh
# Non-transformer fingerprint experiments (Morgan ECFP4 2048-bit & MACCS 167-bit) on Apple MPS, seeds 40-49:
#   - morgan_mono_lolo_lam0.1   : Mono-LOLO Delta-28 single_task + concerted_{matched,shuffled} at lambda*=0.1 (240 runs)
#   - morgan_mono_lolo_lam0.01  : Mono-LOLO Delta-28 concerted_{matched,shuffled} at lambda=0.01 (160 runs)
#   - maccs_mono_lolo_lam0.1    : Mono-LOLO Delta-28 single_task + concerted_{matched,shuffled} at lambda*=0.1 (240 runs)
#   - maccs_mono_lolo_lam0.01   : Mono-LOLO Delta-28 concerted_{matched,shuffled} at lambda=0.01 (160 runs)
#   - maccs_public_test3        : Public SM_Test3 single_task + concerted_{matched,shuffled} at lambda*=0.01 (30 runs)
# Skips any (config, fold, model, seed) whose prediction npz already exists.
# Usage: zsh codes/run/fingerprints.sh [config ...]
set -u
cd "$(dirname "$0")/../.."   # repository root
PY=${QM_PYTHON:-$(command -v python3 || command -v python)}
"$PY" -c 'import sys, torch, transformers, numpy, pandas, rdkit
v = (sys.version.split()[0], torch.__version__, transformers.__version__, numpy.__version__, pandas.__version__, rdkit.__version__)
assert v == ("3.13.11", "2.11.0", "5.6.2", "2.4.2", "3.0.2", "2026.09.1"), f"not the paper environment: {v}"
assert torch.backends.mps.is_available(), "Apple MPS is unavailable"' || exit 1

CONFIGS=("$@")
(( ${#CONFIGS} == 0 )) && CONFIGS=(morgan_mono_lolo_lam0.1 morgan_mono_lolo_lam0.01 maccs_mono_lolo_lam0.1 maccs_mono_lolo_lam0.01 maccs_public_test3)
FOLDS=(PtBu3 PPh3 AmPhos PCy3 PoTol3 CataCXiumA SPhos XPhos)

run_mono() {
  local rep=$1 lam=$2
  shift 2
  local models=("$@")
  mkdir -p logs/fingerprints/${rep}_mono_lolo
  for model in "${models[@]}"; do
    for slug in "${FOLDS[@]}"; do
      local pdir
      if [[ $model == single_task ]]; then
        pdir=predictions/single_task/mono_lolo/${rep}/lam0
      else
        pdir=predictions/${model}/mono_lolo/${rep}_delta/lam${lam}
      fi
      local missing=()
      for s in 40 41 42 43 44 45 46 47 48 49; do
        [[ -e "$pdir/SM_MonoLOLO_${slug}_s${s}.npz" ]] || missing+=($s)
      done
      (( ${#missing} == 0 )) && continue
      local seeds_csv=${(j:,:)missing}
      local log=logs/fingerprints/${rep}_mono_lolo/${rep}_${model}_delta_lam${lam}_${slug}.log
      if [[ $model == single_task ]]; then
        "$PY" codes/train_fingerprint.py --rep "$rep" --eval mono_lolo --model single_task \
          --split "SM_MonoLOLO_${slug}" --qm-targets delta --seeds "$seeds_csv" --epochs 100 --save 2 --device mps \
          >> "$log" 2>&1 || echo "FAILED: $log"
      else
        "$PY" codes/train_fingerprint.py --rep "$rep" --eval mono_lolo --model "$model" \
          --split "SM_MonoLOLO_${slug}" --qm-targets delta --lambda-qm "$lam" --seeds "$seeds_csv" --epochs 100 --save 2 --device mps \
          >> "$log" 2>&1 || echo "FAILED: $log"
      fi
    done
  done
}

run_maccs_test3() {
  mkdir -p logs/fingerprints/maccs_public_test3
  for model in single_task concerted_matched concerted_shuffled; do
    local pdir
    if [[ $model == single_task ]]; then
      pdir=predictions/single_task/public/maccs
    else
      pdir=predictions/${model}/public/maccs/lam0.01
    fi
    local missing=()
    for s in 40 41 42 43 44 45 46 47 48 49; do
      [[ -e "$pdir/SM_Test3_s${s}.npz" ]] || missing+=($s)
    done
    (( ${#missing} == 0 )) && continue
    local seeds_csv=${(j:,:)missing}
    local log=logs/fingerprints/maccs_public_test3/maccs_${model}_SM_Test3.log
    if [[ $model == single_task ]]; then
      "$PY" codes/train_fingerprint.py --rep maccs --eval public --model single_task \
        --split SM_Test3 --seeds "$seeds_csv" --epochs 100 --save 2 --device mps \
        >> "$log" 2>&1 || echo "FAILED: $log"
    else
      "$PY" codes/train_fingerprint.py --rep maccs --eval public --model "$model" \
        --split SM_Test3 --lambda-qm 0.01 --seeds "$seeds_csv" --epochs 100 --save 2 --device mps \
        >> "$log" 2>&1 || echo "FAILED: $log"
    fi
  done
}

for cfg in "${CONFIGS[@]}"; do
  case "$cfg" in
    morgan_mono_lolo_lam0.1)  run_mono morgan 0.1  single_task concerted_matched concerted_shuffled ;;
    morgan_mono_lolo_lam0.01) run_mono morgan 0.01 concerted_matched concerted_shuffled ;;
    maccs_mono_lolo_lam0.1)   run_mono maccs  0.1  single_task concerted_matched concerted_shuffled ;;
    maccs_mono_lolo_lam0.01)  run_mono maccs  0.01 concerted_matched concerted_shuffled ;;
    maccs_public_test3)       run_maccs_test3 ;;
    *) echo "unknown config: $cfg"; exit 1 ;;
  esac
done
echo "FINGERPRINTS ALL DONE"
