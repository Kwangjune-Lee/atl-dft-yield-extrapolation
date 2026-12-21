"""Start-point lambda rule on Mono-LOLO, same rule as start_point_rule_public.py:
lambda* = largest power of ten with lambda * L_qm(epoch 1) <= L_yield(epoch 1), from a 1-epoch concerted_matched pilot at
lambda 1e-6, seed 40, applied per split (each split is trained at its own lambda_split; codes/start_point_rule.py).
  Mono-LOLO (SM_MonoLOLO_*, monophosphine corpus only): the pilot printed by codes/train_mono_lolo.py (run without --lambda-qm),
      logs/start_point_rule/mono_lolo/concerted_matched_SM_MonoLOLO_All.stdout ('SM_..._<fold>: L_yield .. | L_QM .. | bound ..').
Writes analysis/start_point_rule_lolo.csv (family, split, L_yield_epoch1, L_qm_epoch1, bound, lambda_split)."""
import re
import sys
from pathlib import Path
import pandas as pd
V6 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(V6 / "codes"))
from start_point_rule import lambda_star   # noqa: E402  (the rule the training wrappers apply)
rows = []
RENAMED = lambda split: split.replace("SM_LOLO_", "SM_MonoLOLO_")   # normalize split prefix
mono = (V6 / "logs/start_point_rule/mono_lolo/concerted_matched_SM_MonoLOLO_All.stdout").read_text(errors="ignore")
for fold, ly, lq, b in re.findall(r"(SM_(?:Mono)?LOLO_\w+): L_yield (\S+) \| L_QM (\S+) \| bound (\S+)", mono):
    rows.append(("Mono-LOLO", RENAMED(fold), float(ly), float(lq), float(b)))
df = pd.DataFrame(rows, columns=["family", "split", "L_yield_epoch1", "L_qm_epoch1", "bound"])
df["lambda_split"] = [lambda_star(b, 1.0) for b in df.bound]
df.to_csv(V6 / "analysis/start_point_rule_lolo.csv", index=False)
print(df.to_string(index=False))
