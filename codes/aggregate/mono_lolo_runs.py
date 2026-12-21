"""Per-fold mean ± std over seeds 40-49 of the test R2 of a Mono-LOLO run tag, plus the 8-fold mean.
The tag is the stdout name without the fold and the seed block: <model>_<descriptor set> for the concerted
models, single_task for single_task (logs/<model>/mono_lolo/<tag>_<fold>_s<40-44|45-49>.stdout).
Usage: python codes/aggregate/mono_lolo_runs.py <tag>"""
import re, sys
from pathlib import Path
import numpy as np
V6 = Path(__file__).resolve().parents[2]
tag = sys.argv[1]
FOLDS = ("PtBu3", "PPh3", "AmPhos", "PCy3", "PoTol3", "CataCXiumA", "SPhos", "XPhos")
SEED_BLOCKS = ("40-44", "45-49")
pat = re.compile(r"^\s+test yield  R2 (\S+) \| RMSE (\S+)")
rows = {}
for slug in FOLDS:
    hits = [p for b in SEED_BLOCKS for p in V6.glob(f"logs/*/mono_lolo/{tag}_{slug}_s{b}.stdout")]
    vals = [(float(m.group(1)), float(m.group(2))) for p in hits for line in p.read_text(errors="ignore").splitlines() if (m := pat.match(line))]
    if len(vals) == 5 * len(SEED_BLOCKS):
        rows[slug] = (*np.mean(vals, axis=0), *np.std(vals, axis=0, ddof=1))
print(f"== {tag}: Mono-LOLO test R2 (mean ± std over {5 * len(SEED_BLOCKS)} seeds)")
for slug in FOLDS:
    r = rows.get(slug)
    print(f"{slug:12s} " + (f"R2 {r[0]:.4f} ± {r[2]:.4f} | RMSE {r[1]:.2f} ± {r[3]:.2f}" if r else "(not finished)"))
if len(rows) == len(FOLDS):
    print(f"8-fold mean R2 {np.mean([r[0] for r in rows.values()]):.4f} | RMSE {np.mean([r[1] for r in rows.values()]):.2f}")
