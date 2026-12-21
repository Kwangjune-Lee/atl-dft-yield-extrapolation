"""Per-ligand test R2 (mean ± std over seeds) from the 'test by ligand:' blocks of logs/<model>/public/<model>_s<seed>.stdout.
Writes analysis/public_by_ligand_runs.csv (long) and analysis/public_by_ligand.csv (model x ligand); prints a markdown table.
Usage: python codes/aggregate/public_by_ligand.py [model ...] [--out-dir DIR]"""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
V6 = Path(__file__).resolve().parents[2]
HEAD = re.compile(r"^===== split (\S+) \| lambda_qm (\S+) \| seed (\d+) =====$")
LIG = re.compile(r"^\s+(.+?)\s+n=\s*(\d+)\s+R2 (\S+) \| RMSE (\S+) \| MAE (\S+)$")


def by_ligand_runs(models):
    """One row per (model, split, seed, ligand) from the stdout of each model's public-split runs."""
    rows = []
    for model in models:
        for p in sorted((V6 / "logs" / model / "public").glob(f"{model}_s[0-9]*.stdout")):
            split = seed = None; inblock = False
            for line in p.read_text(errors="ignore").splitlines():
                h = HEAD.match(line)          # "===== split X | lambda_qm L | seed S =====" opens the split; its ligand block follows
                if h: split, seed = h.group(1), int(h.group(3)); inblock = False; continue
                if line.startswith("test by ligand:"): inblock = True; continue
                if inblock:
                    m = LIG.match(line)
                    if m and split: rows.append((model, split, seed, m.group(1).strip(), int(m.group(2)), float(m.group(3)), float(m.group(4)))); continue
                    inblock = False
    return pd.DataFrame(rows, columns=["model", "split", "seed", "ligand", "n", "r2", "rmse"])


def out_dir(argv):
    """--out-dir DIR (default analysis/); returns (directory, remaining arguments)."""
    if "--out-dir" in argv:
        i = argv.index("--out-dir"); return Path(argv[i + 1]), argv[:i] + argv[i + 2:]
    return V6 / "analysis", argv


if __name__ == "__main__":
    OUT, args = out_dir(sys.argv[1:])
    MODELS = args or ["single_task", "concerted_matched", "concerted_shuffled", "input_feature", "concerted_bis_only",
                      "concerted_mono_only"]
    df = by_ligand_runs(MODELS)
    df.to_csv(OUT / "public_by_ligand_runs.csv", index=False)
    order = (df.drop_duplicates(["split", "ligand"]).sort_values(["split", "ligand"])[["split", "ligand"]].values.tolist())
    g = df.groupby(["model", "split", "ligand"]).r2.agg(["mean", "std", "count"])
    wide = pd.DataFrame({f"{s}:{l}": {a: f"{g.loc[(a, s, l), 'mean']:.3f} ± {g.loc[(a, s, l), 'std']:.3f}" for a in MODELS if (a, s, l) in g.index}
                         for s, l in order}).T
    wide.to_csv(OUT / "public_by_ligand.csv")
    print("| split | ligand | " + " | ".join(MODELS) + " |"); print("|---|---|" + "---|" * len(MODELS))
    for s, l in order:
        print(f"| {s.replace('SM_', '')} | {l} | " + " | ".join(f"{g.loc[(a, s, l), 'mean']:.3f} ± {g.loc[(a, s, l), 'std']:.3f}" if (a, s, l) in g.index else "" for a in MODELS) + " |")
