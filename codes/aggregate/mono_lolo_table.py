"""Per-fold / per-seed Mono-LOLO test R2 of single_task and of the concerted models with matched and with shuffled targets for
every descriptor set: the six Kraken sets and the three tmQMg-L sets (codes/train_mono_lolo_tmqmg.py).
Reads logs/<model>/mono_lolo/<config>_<fold>_s<40-44|45-49>.stdout; writes analysis/mono_lolo_per_seed.csv (every configuration),
analysis/mono_lolo_descriptor_sets.csv (fold means) and analysis/mono_lolo_contrasts.csv (the descriptor-specific effect
matched - shuffled of every set, and the differences to single_task and between sets)."""
import re, csv
from pathlib import Path
import numpy as np
V6 = Path(__file__).resolve().parents[2]; D = V6 / "analysis"
FOLDS = ("PtBu3", "PPh3", "AmPhos", "PCy3", "PoTol3", "CataCXiumA", "SPhos", "XPhos")
SEEDS = tuple(range(40, 50)); SEED_BLOCKS = ("40-44", "45-49")
KRAKEN_SETS = ("all", "boltz", "delta", "vburminconf", "min", "max")
TMQMG_SETS = ("tmqmg_electronic", "tmqmg_all", "tmqmg_steric")
MATCHED, SHUFFLED = "concerted_matched_", "concerted_shuffled_"
CFGS = (*(MATCHED + s for s in KRAKEN_SETS), *(SHUFFLED + s for s in KRAKEN_SETS), "single_task",
        *(t + s for s in TMQMG_SETS for t in (SHUFFLED, MATCHED)))
MODEL = lambda cfg: "single_task" if cfg == "single_task" else "_".join(cfg.split("_")[:2])
seed_pat = re.compile(r"^\s+test yield  R2 (\S+) \| RMSE")
R = {}  # (cfg, fold) -> test R2 of every seed, in the order of SEEDS
for c in CFGS:
    for f in FOLDS:
        vals = [float(m.group(1)) for b in SEED_BLOCKS
                for line in (V6 / "logs" / MODEL(c) / "mono_lolo" / f"{c}_{f}_s{b}.stdout").read_text(errors="ignore").splitlines()
                if (m := seed_pat.match(line))]
        assert len(vals) == len(SEEDS), (c, f, len(vals))
        R[(c, f)] = vals
with open(D / "mono_lolo_per_seed.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["config", "fold", *[f"seed{s}" for s in SEEDS]])
    for c in CFGS:
        for f in FOLDS: w.writerow([c, f, *[f"{v:.4f}" for v in R[(c, f)]]])
with open(D / "mono_lolo_descriptor_sets.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["fold", *CFGS])
    for f in FOLDS: w.writerow([f, *[f"{np.mean(R[(c, f)]):.4f}" for c in CFGS]])
    w.writerow(["mean", *[f"{np.mean([np.mean(R[(c, f)]) for f in FOLDS]):.4f}" for c in CFGS]])
mean8 = lambda c: np.mean([R[(c, f)] for f in FOLDS], axis=0)   # 8-fold mean of every seed
pm = lambda v, sign="": f"{np.mean(v):{sign}.3f} ± {np.std(v, ddof=1):.3f}"
print("| descriptor set | matched | shuffled | matched − shuffled | seeds > 0 |\n|---|---|---|---|---|")
for s in (*KRAKEN_SETS, *TMQMG_SETS):
    d = mean8(MATCHED + s) - mean8(SHUFFLED + s)
    print(f"| {s} | {pm(mean8(MATCHED + s))} | {pm(mean8(SHUFFLED + s))} | {pm(d, '+')} | {int((d > 0).sum())}/{len(SEEDS)} |")
print(f"| (single_task) | {pm(mean8('single_task'))} | | | |\n")
print("| contrast | mean Δ | std over seeds | folds > 0 | seeds > 0 |\n|---|---|---|---|---|")
rows = []
ALL = (*KRAKEN_SETS, *TMQMG_SETS)
for a, b in [*((MATCHED + s, SHUFFLED + s) for s in ALL), *((MATCHED + s, "single_task") for s in ALL), *((SHUFFLED + s, "single_task") for s in ALL),
             *((MATCHED + "delta", MATCHED + s) for s in KRAKEN_SETS if s != "delta")]:
    fa = np.array([np.mean(R[(a, f)]) for f in FOLDS]); fb = np.array([np.mean(R[(b, f)]) for f in FOLDS]); d = mean8(a) - mean8(b)
    rows.append([f"{a} − {b}", f"{np.mean(fa - fb):+.3f}", f"{np.std(d, ddof=1):.3f}", f"{int((fa > fb).sum())}/{len(FOLDS)}", f"{int((d > 0).sum())}/{len(SEEDS)}"])
    print("| " + " | ".join(rows[-1]) + " |")
with open(D / "mono_lolo_contrasts.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["contrast", "mean_delta", "std_seeds", "folds_gt0", "seeds_gt0"]); w.writerows(rows)
