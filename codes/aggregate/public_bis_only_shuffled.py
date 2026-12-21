"""concerted_bis_only_shuffled (bisphosphine descriptor task only, targets shuffled) against single_task,
concerted_bis_only, concerted_shuffled and concerted_matched: split table and paired contrasts by (split, seed), plus Test3
per-ligand R2. Reads analysis/public_<model>_runs.csv and logs/<model>/public/<model>_s<seed>.stdout.
Writes analysis/public_bis_only_shuffled_contrasts.csv."""
import re
from pathlib import Path
import numpy as np, pandas as pd
V6 = Path(__file__).resolve().parents[2]; A = V6 / "analysis"
PUB = lambda model: V6 / "logs" / model / "public"
SPL = ["SM_Test1", "SM_Test2", "SM_Test3", "SM_Test4"]
BIS, BIS_S = "concerted_bis_only", "concerted_bis_only_shuffled"
df = pd.concat([pd.read_csv(A / f"public_{a}_runs.csv") for a in ("single_task", "concerted_matched", "concerted_shuffled", BIS,
                                                                  "concerted_mono_only", BIS_S)], ignore_index=True)
g = df.groupby(["model", "split"]).r2.agg(["mean", "std"])
SHOW = ("single_task", BIS_S, BIS, "concerted_shuffled", "concerted_matched")
print("| model | Test1 | Test2 | Test3 | Test4 | macro |\n|---|---|---|---|---|---|")
for a in SHOW:
    print(f"| {a} | " + " | ".join(f"{g.loc[(a, s), 'mean']:.3f} ± {g.loc[(a, s), 'std']:.3f}" for s in SPL) + f" | {np.mean([g.loc[(a, s), 'mean'] for s in SPL]):.3f} |")
piv = df.pivot_table(index=["split", "seed"], columns="model", values="r2")
con = []
print("\n| contrast | Test1 | Test2 | Test3 | Test4 | macro Δ | pairs > 0 |\n|---|---|---|---|---|---|---|")
for a, b, name in [(BIS_S, "single_task", f"{BIS_S}−single_task bisphosphine descriptor-task component"),
                   (BIS, BIS_S, f"{BIS}−{BIS_S} bisphosphine matched-descriptor component"),
                   (BIS, "single_task", f"{BIS}−single_task (total)"),
                   ("concerted_shuffled", BIS_S, f"concerted_shuffled−{BIS_S} adding the shuffled monophosphine task"),
                   ("concerted_matched", BIS, f"concerted_matched−{BIS} adding the matched monophosphine task")]:
    d = (piv[a] - piv[b]).dropna(); per = d.groupby(level="split").mean()
    row = (name, *[f"{per[s]:+.3f}" for s in SPL], f"{d.mean():+.3f}", f"{int((d > 0).sum())}/{len(d)}"); con.append(row)
    print("| " + " | ".join(row) + " |")
pd.DataFrame(con, columns=["contrast", *SPL, "macro", "pairs>0"]).to_csv(A / "public_bis_only_shuffled_contrasts.csv", index=False)
# Test3 per ligand
HEAD = re.compile(r"^===== split (\S+) \| lambda_qm (\S+) \| seed (\d+) =====$")
LIG = re.compile(r"^\s+(.+?)\s+n=\s*(\d+)\s+R2 (\S+) \| RMSE (\S+) \| MAE (\S+)$")
rows = []
for model in SHOW:
    for p in sorted(PUB(model).glob(f"{model}_s[0-9]*.stdout")):
        split = None; inb = False
        for line in p.read_text(errors="ignore").splitlines():
            h = HEAD.match(line)
            if h: split = h.group(1); inb = False; continue
            if line.startswith("test by ligand:"): inb = True; continue
            if inb:
                m = LIG.match(line)
                if m and split == "SM_Test3": rows.append((model, m.group(1).strip(), float(m.group(3)))); continue
                inb = False
l = pd.DataFrame(rows, columns=["model", "ligand", "r2"]).groupby(["ligand", "model"]).r2.agg(["mean", "std"])
print("\n| Test3 ligand | " + " | ".join(SHOW) + " |\n|---|---|---|---|---|---|")
for lig in ("P(tBu)3", "dppf", "dtbpf"):
    print(f"| {lig} | " + " | ".join(f"{l.loc[(lig, a), 'mean']:.3f} ± {l.loc[(lig, a), 'std']:.3f}" for a in SHOW) + " |")
