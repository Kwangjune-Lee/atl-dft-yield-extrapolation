"""Training descriptor loss of the descriptor head against ITS OWN targets (matched or shuffled), per epoch, parsed from the
public-split run logs logs/concerted_matched/public/concerted_matched_s<seed>.stdout (matched targets) and
logs/concerted_shuffled/public/concerted_shuffled_s<seed>.stdout (shuffled targets): the 'qm <value>' field of each
'joint epoch [k]' line, converted to L_qm = the SUM over sources of each source's standardized descriptor MSE (the quantity
the objective multiplies by lambda_qm; older logs print the mean over sources), i.e. the
head's fit to the targets it is trained on. Writes analysis/aux_head_training_loss.csv (model, split, seed, epoch, qm). Run from the repository root."""
import re
from pathlib import Path
import pandas as pd
V6 = Path(__file__).resolve().parents[2]
rows = []
for model in ("concerted_matched", "concerted_shuffled"):
    for seed in range(40, 50):
        p = V6/"logs"/model/"public"/f"{model}_s{seed}.stdout"
        if not p.exists(): continue
        split = None
        text = p.read_text()
        hdr = re.search(r"\| qm: ([^|\n]+)", text)                      # e.g. 'qm: monophosphine + bisphosphine'
        n_src = len(hdr.group(1).split("+")) if hdr else 1
        for ln in text.splitlines():
            m = re.search(r"(SM_Test\d)", ln) if ln.startswith("=") or "split" in ln.lower() else None
            if m: split = m.group(1)
            m2 = re.search(r"joint epoch \[(\d+)\].*?\bqm(_sum)? ([0-9.]+)", ln)
            # L_qm = SUM over sources (the training objective). Older logs print 'qm' = MEAN over sources,
            # so it is multiplied by the number of active sources; new logs print 'qm_sum' and are used as is.
            if m2 and split:
                v = float(m2.group(3)) * (1 if m2.group(2) else n_src)
                rows.append(dict(model=model, split=split, seed=seed, epoch=int(m2.group(1)), qm=v))
df = pd.DataFrame(rows); df.to_csv(V6/"analysis/aux_head_training_loss.csv", index=False)
print(df.groupby("model").size().to_dict(), "| epoch-100 mean qm:", df[df.epoch==100].groupby("model").qm.mean().round(3).to_dict())
