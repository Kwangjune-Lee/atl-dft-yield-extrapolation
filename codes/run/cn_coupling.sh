#!/bin/zsh
# Ahneman C-N coupling, leave one aryl halide out: 15 folds x seeds 40-49 for each model given, 100 epochs, MPS, --save 2.
# One process per fold, model and block of five seeds (40-44, 45-49), 8 at a time. The concerted models find the lambda_qm* of
# their fold by the start-point rule. stdout -> logs/<model>/cn_coupling/<model>_<descriptor set>_<fold>_s<40-44|45-49>.stdout ;
# progress -> logs/cn_coupling_run.progress
# A run writes <stdout>.part, which becomes <stdout> when the run has finished; a run whose stdout exists is skipped.
# Usage: codes/run/cn_coupling.sh <descriptor set> <model> [<model> ...]
#   codes/run/cn_coupling.sh carbon single_task                              150 runs
#   codes/run/cn_coupling.sh carbon concerted_matched concerted_shuffled    300 runs
set -u
cd "$(dirname "$0")/../.."   # repository root
export PY=${QM_PYTHON:-$(command -v python3 || command -v python)}
if [[ ${1:-} == one ]]; then            # codes/run/cn_coupling.sh one <descriptor set> <model> <fold> <seed block>
  out=logs/$3/cn_coupling/${3}_$2_$4_s$5.stdout
  [[ $5 == 40-44 ]] && seeds=40,41,42,43,44 || seeds=45,46,47,48,49
  [[ -e $out ]] && { echo "exists, skipped: $out" >> logs/cn_coupling_run.progress; exit 0 }
  t0=$(date +%s)
  "$PY" codes/train_cn_coupling.py --model $3 --split $4 --qm-targets $2 --seeds $seeds --epochs 100 --save 2 --device mps > $out.part 2>&1
  rc=$?; (( rc == 0 )) && mv $out.part $out
  echo "$(date +%H:%M:%S) | exit $rc | $4 | $3 $2 s$5 | $(( $(date +%s) - t0 )) s" >> logs/cn_coupling_run.progress
  exit 0
fi
(( $# >= 2 )) || { echo "usage: codes/run/cn_coupling.sh <carbon|global|all> <single_task|concerted_matched|concerted_shuffled> ..."; exit 1 }
targets=$1; shift
for model in $@; do
  [[ $model == (single_task|concerted_matched|concerted_shuffled) && $targets == (carbon|global|all) ]] || { echo "unknown: $targets $model"; exit 1 }
done
"$PY" -c 'import sys, torch, transformers, numpy, pandas, rdkit
v = (sys.version.split()[0], torch.__version__, transformers.__version__, numpy.__version__, pandas.__version__, rdkit.__version__)
assert v == ("3.13.11", "2.11.0", "5.6.2", "2.4.2", "3.0.2", "2026.09.1"), f"not the paper environment: {v}"
assert torch.backends.mps.is_available(), "Apple MPS is unavailable"' || exit 1
mkdir -p logs
# One short run first, so that the MoLFormer embeddings are written once before the parallel runs read them.
[[ -e data/encoder_cache/molformer_cn_coupling.pt ]] || "$PY" codes/train_cn_coupling.py --model single_task --split ArylHalide_CF3_Cl --qm-targets $targets \
    --seeds 40 --epochs 1 --save 0 --device mps > /dev/null || exit 1
for model in $@; do
  mkdir -p logs/$model/cn_coupling
  for block in 40-44 45-49; do for ring in CF3 OMe Et 2Py 3Py; do for x in Cl Br I; do echo one $targets $model ArylHalide_${ring}_$x $block; done; done; done
done | xargs -P 8 -n 5 zsh codes/run/cn_coupling.sh
echo "$(date +%H:%M:%S) | ALL DONE | $targets $*" >> logs/cn_coupling_run.progress
