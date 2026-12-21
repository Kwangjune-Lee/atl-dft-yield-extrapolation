#!/bin/zsh
# Mono-LOLO (SM_MonoLOLO_<8 monophosphines>) on MPS, seeds 40-49: one process per fold and block of five seeds (40-44, 45-49),
# 8 folds concurrently, configurations sequential. Configurations (<model>_<descriptor set>; the concerted models get
# lambda_qm* of their fold from the start-point rule, run by the training program before training):
#   single_task (lambda_qm 0)
#   concerted_matched_<set>, concerted_shuffled_<set> with every Kraken set (codes/train_mono_lolo.py):
#     delta, min, max, vburminconf (28 descriptors each), boltz (78), all (190)
#   and with the tmQMg-L sets (codes/train_mono_lolo_tmqmg.py): tmqmg_steric (9), tmqmg_electronic (23), tmqmg_all (32)
# --save 2: checkpoints/<model>/, predictions/<model>/mono_lolo/[<descriptor set>/][lam<l>/], run log and summary csv.
# stdout -> logs/<model>/mono_lolo/<configuration>_<fold>_s<40-44|45-49>.stdout
# A run writes <stdout>.part, which becomes <stdout> when the run has finished; a run whose stdout exists is skipped.
# Usage: codes/run/mono_lolo.sh [configuration ...]   (default: every configuration above)
set -u
cd "$(dirname "$0")/../.."   # repository root
# Reference environment (codes/README.md); set QM_PYTHON to override the interpreter path.
PY=${QM_PYTHON:-$(command -v python3 || command -v python)}
"$PY" -c 'import sys, torch, transformers, numpy, pandas, rdkit
v = (sys.version.split()[0], torch.__version__, transformers.__version__, numpy.__version__, pandas.__version__, rdkit.__version__)
assert v == ("3.13.11", "2.11.0", "5.6.2", "2.4.2", "3.0.2", "2026.09.1"), f"not the paper environment: {v}"
assert torch.backends.mps.is_available(), "Apple MPS is unavailable"' || exit 1
SETS=(delta min max vburminconf boltz all tmqmg_steric tmqmg_electronic tmqmg_all)
configs=("$@"); (( $#configs )) || { configs=(single_task); for set in $SETS; do configs+=(concerted_matched_$set concerted_shuffled_$set); done }
for cfg in $configs; do
  case $cfg in
    single_task)          model=single_task;        set=delta ;;
    concerted_matched_*)  model=concerted_matched;  set=${cfg#concerted_matched_} ;;
    concerted_shuffled_*) model=concerted_shuffled; set=${cfg#concerted_shuffled_} ;;
    *)                    set="" ;;
  esac
  (( ${SETS[(Ie)$set]} )) || { echo "unknown configuration $cfg"; exit 1 }
  [[ $set == tmqmg_* ]] && program=codes/train_mono_lolo_tmqmg.py || program=codes/train_mono_lolo.py
  D=logs/$model/mono_lolo; mkdir -p $D
  t0=$(date +%s)
  for block in 40-44 45-49; do
    [[ $block == 40-44 ]] && seeds=40,41,42,43,44 || seeds=45,46,47,48,49
    for slug in PtBu3 PPh3 AmPhos PCy3 PoTol3 CataCXiumA SPhos XPhos; do
      out=$D/${cfg}_${slug}_s${block}.stdout
      [[ -e $out ]] && continue
      { "$PY" $program --model $model --split SM_MonoLOLO_$slug --qm-targets $set --seeds $seeds --epochs 100 --save 2 --device mps > $out.part 2>&1 && mv $out.part $out || echo "FAILED: $out.part" } &
      sleep 2
    done
    wait
  done
  echo "[$cfg] all folds finished in $(( ($(date +%s) - t0) / 60 )) min"
  "$PY" codes/aggregate/mono_lolo_runs.py $cfg
done
echo "MONO-LOLO ALL DONE"
