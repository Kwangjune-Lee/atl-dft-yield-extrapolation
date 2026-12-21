"""Start-point lambda rule (public splits): lambda* = largest power of ten with lambda * L_qm(epoch 1) <= L_yield(epoch 1),
read from the 1-epoch concerted_matched pilot (pilot lambda 1e-6 so the descriptor term does not move the yield loss) on every split,
seed 40; the rule is applied per split, and each split is trained at its own lambda* (lambda_split; codes/start_point_rule.py,
which the training wrappers run before every concerted run without --lambda-qm).
L_yield = train MSE / 100^2 (the loss uses yield/100); L_qm = the SUM over sources of the per-source standardized
descriptor MSEs, i.e. the quantity the training objective multiplies by lambda. New logs print it as 'qm_sum'; older logs
print 'qm' = the MEAN over sources, which is converted here (x number of active sources).
Reads logs/start_point_rule/public/concerted_matched_<split>.stdout; writes analysis/start_point_rule_public.csv."""
import re
import sys
from pathlib import Path
import pandas as pd
V6 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(V6 / "codes"))
from start_point_rule import lambda_star   # noqa: E402  (the rule the training wrappers apply)
pat = re.compile(r"joint epoch \[1\] \| train MSE (\S+) MAE \S+ qm(_sum)? (\S+) \|")
# L_qm here is the SUM over sources, the quantity the training objective multiplies by lambda. Older logs
# print 'qm' = MEAN over sources, so that value is multiplied by the number of active sources ('| qm: a + b' header).
rows = []
for split in ("SM_Test1", "SM_Test2", "SM_Test3", "SM_Test4"):
    text = (V6 / "logs/start_point_rule/public" / f"concerted_matched_{split}.stdout").read_text(errors="ignore")
    m = pat.search(text)
    if not m:
        raise SystemExit(f"no epoch-1 line for {split}")
    l_yield = float(m.group(1)) / 100.0 ** 2
    hdr = re.search(r"\| qm: ([^|\n]+)", text)
    n_src = len(hdr.group(1).split("+")) if hdr else 1
    l_qm = float(m.group(3)) * (1 if m.group(2) else n_src)   # SUM over sources
    bound = l_yield / l_qm
    chosen = lambda_star(l_yield, l_qm)
    rows.append((split, l_yield, l_qm, bound, chosen))
df = pd.DataFrame(rows, columns=["split", "L_yield_epoch1", "L_qm_epoch1", "bound", "lambda_split"])
df.to_csv(V6 / "analysis/start_point_rule_public.csv", index=False)
print(df.to_string(index=False))
