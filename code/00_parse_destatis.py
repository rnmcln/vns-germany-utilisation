"""Destatis hospital diagnosis statistics (GENESIS-Online table 23131-0001) -> long format.

Input : data/raw/destatis/genesis_23131-0001_extract.csv (rows G40, F31, F32, F33; years 2016-2025)
Output: data/raw/destatis/destatis_hospital_diagnoses.csv (year, code, cases)
"""
from pathlib import Path
import pandas as pd

D = Path(__file__).resolve().parents[1] / "data" / "raw" / "destatis"
w = pd.read_csv(D / "genesis_23131-0001_extract.csv", comment="#")
long = w.drop(columns="label").melt(id_vars="code", var_name="year", value_name="cases")
long["year"] = long["year"].astype(int)
long = long[long.year >= 2019].sort_values(["code", "year"])
long.to_csv(D / "destatis_hospital_diagnoses.csv", index=False)
print(long.pivot(index="year", columns="code", values="cases"))
