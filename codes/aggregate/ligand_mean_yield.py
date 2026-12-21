"""Measured mean yield of each ligand option over its 480 reactions in the yield data (Fig. 2, Fig. S7).
Reads data/perera_SM/suzuki_perera_original.xlsx (ligand short-hand names; reactions without ligand = 'None').
Writes analysis/ligand_mean_yield.csv (ligand, mean, std, count; yield in %, std with ddof = 1).
Usage: python codes/aggregate/ligand_mean_yield.py [--out-dir DIR]"""
import sys
from pathlib import Path
import pandas as pd
V6 = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[sys.argv.index("--out-dir") + 1]) if "--out-dir" in sys.argv else V6 / "analysis"

df = pd.read_excel(V6 / "data/perera_SM/suzuki_perera_original.xlsx")
df["ligand"] = df.Ligand_Short_Hand.fillna("None").str.strip()          # 'P(Ph)3 ' carries a trailing space in the source
out = df.groupby("ligand").Product_Yield_PCT_Area_UV.agg(["mean", "std", "count"]).reset_index()
assert len(out) == 12 and (out["count"] == 480).all(), out
out.to_csv(OUT / "ligand_mean_yield.csv", index=False)
print(out.to_string(index=False))
