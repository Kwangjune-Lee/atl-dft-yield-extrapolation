#!/bin/zsh
# Public splits SM_Test1-4 on Apple MPS, seeds 40-49: models sequentially, one process per seed, five seeds at a time
# (one GPU; deterministic on MPS). The concerted models get lambda_qm* of each split from the start-point rule, which
# train_public.py runs before training (one-epoch pilot per split; the 'start-point rule |' lines of the stdout).
# --save 2: checkpoints/<model>/, predictions/<model>/public/[lam<l>/].
# stdout -> logs/<model>/public/<model>_s<seed>.stdout (run log in the same folder).
# A run writes <stdout>.part, which becomes <stdout> when the run has finished; a run whose stdout exists is skipped.
# Usage: codes/run/public_models.sh [model ...]
#   default: single_task concerted_matched concerted_shuffled input_feature input_feature_molformer
#            concerted_bis_only concerted_mono_only concerted_bis_only_shuffled concerted_mono_only_shuffled
set -u
cd "$(dirname "$0")/../.."   # repository root
# Reference environment (codes/README.md); set QM_PYTHON to override the interpreter path.
PY=${QM_PYTHON:-$(command -v python3 || command -v python)}
"$PY" -c 'import sys, torch, transformers, numpy, pandas, rdkit
v = (sys.version.split()[0], torch.__version__, transformers.__version__, numpy.__version__, pandas.__version__, rdkit.__version__)
assert v == ("3.13.11", "2.11.0", "5.6.2", "2.4.2", "3.0.2", "2026.09.1"), f"not the paper environment: {v}"
assert torch.backends.mps.is_available(), "Apple MPS is unavailable"' || exit 1
models=("$@"); [[ ${#models} -eq 0 ]] && models=(single_task concerted_matched concerted_shuffled input_feature input_feature_molformer concerted_bis_only concerted_mono_only concerted_bis_only_shuffled concerted_mono_only_shuffled)
for model in $models; do
  R=logs/$model/public; mkdir -p $R
  start=$(date +%s)
  for block in "40 41 42 43 44" "45 46 47 48 49"; do
    for seed in ${=block}; do
      out=$R/${model}_s${seed}.stdout
      [[ -e $out ]] && continue
      { QM_DEVICE=mps QM_SEEDS=$seed "$PY" codes/train_public.py --model $model SM_All --save 2 > $out.part 2>&1 && mv $out.part $out || echo "FAILED: $out.part" } &
      sleep 2
    done
    wait
  done
  echo "[$model] finished in $(( ($(date +%s) - start) / 60 )) min"; "$PY" codes/aggregate/public_runs.py $model
done
echo "PUBLIC MODELS ALL DONE"
