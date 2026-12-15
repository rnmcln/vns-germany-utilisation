"""Build analysis-ready annual tables from the extracted InEK DatenBrowser aggregates,
Destatis hospital diagnosis statistics and Eurostat population counts.

Inputs  : data/raw/inek/inek_drg_<year>.json, data/raw/inek/inek_psy_<year>.json (optional),
          data/raw/destatis/destatis_hospital_diagnoses.csv, data/raw/eurostat/eurostat_demo_pjan_DE.json
Outputs : data/derived/*.csv
"""
from pathlib import Path
import json, re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, DER = ROOT / "data" / "raw", ROOT / "data" / "derived"
DER.mkdir(parents=True, exist_ok=True)

AGE_BANDS = ["<28d", "28d-<1y", "1-2", "3-5", "6-9", "10-15", "16-17", "18-29", "30-39", "40-49",
             "50-54", "55-59", "60-64", "65-74", "75-79", "80+"]
# order of the compact 'info' vector written by the extraction driver
# Counts of 1-4 episodes are suppressed by the DatenBrowser. They are set to SUPPRESSED_FILL in the
# primary analysis and to 1 and 4 in bounding analyses (columns <query>_lo / <query>_hi).
SUPPRESSED_FILL = 2

INFO_COLS = ["male_pct", "los_mean", "los_sd", "under30_pct"] + [f"age_{b}" for b in AGE_BANDS] + \
            ["age_sum"] + [f"pccl_{k}" for k in range(7)]


def load_inek(kind="drg"):
    out = {}
    for f in sorted((RAW / "inek").glob(f"inek_{kind}_20*.json")):
        year = int(re.search(r"(\d{4})", f.name).group(1))
        out[year] = json.loads(f.read_text(encoding="utf-8"))
    # queries re-run in a second extraction session (incomplete code selection or missing result in the
    # first session, or added later) replace or extend the first-session records
    add = RAW / "inek" / f"inek_{kind}_rerun.json"
    if add.exists():
        for y, recs in json.loads(add.read_text(encoding="utf-8")).items():
            out.setdefault(int(y), {}).update(recs)
    return out


def n_of(d, q):
    """Return (count, flag) for a query: flag 'ok', 'suppressed' (1-4 episodes) or 'missing'."""
    v = d.get(q)
    if v is None:
        return np.nan, "missing"
    if v.get("s"):
        return np.nan, "suppressed"
    return float(v["n"]), "ok"


def reg_count(d, q, reg, code):
    rows = (((d.get(q) or {}).get("regs") or {}).get(reg) or {}).get("rows") or []
    for r in rows:
        if r[0] == code:
            return float(r[-2] if reg != "Hauptdiagnosen" else r[2])
    return np.nan


def build():
    drg = load_inek("drg")
    rows, flags, info_rows = [], [], []
    for y, d in drg.items():
        r = {"year": y}
        for q in ["c8_all", "c8_pG40", "c8_pDep", "c8_pBip", "c8_pSev", "c8_sG40", "c8_sDepBip",
                  "c8_pDepBip_sG40", "c8_pG40_sDepBip", "c8_pG40_sG40", "c8_pDepBip_sDepBip",
                  "d8_all", "84_all", "a2_all", "92_all", "any_vns", "d8_pG40", "d8_pDepBip",
                  "den_G40", "den_Dep", "den_Bip", "den_Sev"]:
            n, fl = n_of(d, q)
            r[q] = n
            flags.append({"year": y, "query": q, "flag": fl})
        # co-coding of the electrode code with the system code (Prozeduren register of 5-059.84)
        r["84_with_c8"] = reg_count(d, "84_all", "Prozeduren", "5-059.c8")
        r["c8_with_84"] = reg_count(d, "c8_all", "Prozeduren", "5-059.84")
        # principal diagnosis T85.1 (mechanical complication of neurostimulator) among c8 episodes
        r["c8_pT85.1_register"] = reg_count(d, "c8_all", "Hauptdiagnosen", "T85.1")
        r["catalogue_has_c8"] = any("(5-059.c8)" in c for c in d.get("catalogue", []))
        rows.append(r)
        for q in ["c8_all", "c8_pG40", "c8_pDep", "c8_pBip", "c8_sG40", "c8_sDepBip", "d8_all",
                  "any_vns", "den_G40", "den_Dep", "den_Bip"]:
            v = d.get(q)
            if v and v.get("info") and v.get("n"):
                info_rows.append({"year": y, "query": q, "n": v["n"], **dict(zip(INFO_COLS, v["info"]))})
    a = pd.DataFrame(rows).sort_values("year").reset_index(drop=True)
    fl = pd.DataFrame(flags)
    for q in fl["query"].unique():
        sup = fl[(fl["query"] == q) & (fl["flag"] == "suppressed")]["year"].tolist()
        m = a["year"].isin(sup)
        a[q + "_suppressed"] = m
        a[q + "_lo"] = a[q].where(~m, 1.0)
        a[q + "_hi"] = a[q].where(~m, 4.0)
        a[q] = a[q].where(~m, float(SUPPRESSED_FILL))
    a["c8_dep"] = a["c8_pDep"] + a["c8_pBip"]                       # unipolar + bipolar depressive episode
    a["c8_dep_lo"] = a["c8_pDep"] + a["c8_pBip_lo"]
    a["c8_dep_hi"] = a["c8_pDep"] + a["c8_pBip_hi"]
    a["c8_other"] = a["c8_all"] - a["c8_pG40"] - a["c8_dep"]          # remaining principal diagnoses
    a["84_without_c8"] = a["84_all"] - a["84_with_c8"]
    a["den_DepBip_drg"] = a["den_Dep"] + a["den_Bip"]
    a.to_csv(DER / "inek_drg_annual.csv", index=False)
    pd.DataFrame(flags).to_csv(DER / "inek_query_flags.csv", index=False)
    pd.DataFrame(info_rows).to_csv(DER / "inek_info_distributions.csv", index=False)

    # register listings of principal diagnoses for system implantation/replacement episodes
    regrows = []
    for y, d in drg.items():
        for q in ["c8_all", "d8_all", "84_all", "a2_all", "92_all"]:
            for reg in ["Hauptdiagnosen"]:
                for r in (((d.get(q) or {}).get("regs") or {}).get(reg) or {}).get("rows", []):
                    regrows.append({"year": y, "query": q, "code": r[0], "label": r[1], "episodes": r[2]})
        for r in (((d.get("c8_all") or {}).get("regs") or {}).get("Krankenhaus") or {}).get("rows", []):
            regrows.append({"year": y, "query": "c8_all", "code": "hospital:" + r[0] + "|" + r[1],
                            "label": "", "episodes": r[2]})
    pd.DataFrame(regrows).to_csv(DER / "inek_registers.csv", index=False)

    # psychiatric (PSY/PEPP) sector denominators, if extracted
    psy = load_inek("psy")
    prow = []
    for y, d in psy.items():
        prow.append({"year": y, **{q: n_of(d, q)[0] for q in ["den_G40", "den_Dep", "den_Bip", "den_Sev"]}})
    if prow:
        pd.DataFrame(prow).sort_values("year").to_csv(DER / "inek_psy_denominators.csv", index=False)

    # Destatis hospital diagnosis statistics (all hospitals, both payment sectors)
    ds = pd.read_csv(RAW / "destatis" / "destatis_hospital_diagnoses.csv")
    ds.pivot_table(index="year", columns="code", values="cases", aggfunc="sum").reset_index() \
      .to_csv(DER / "destatis_denominators.csv", index=False)

    # population on 1 January (Eurostat demo_pjan)
    e = json.loads((RAW / "eurostat" / "eurostat_demo_pjan_DE.json").read_text())
    idx = e["dimension"]["time"]["category"]["index"]
    pop = pd.DataFrame({"year": [int(k) for k in idx], "population_jan1": [e["value"][str(v)] for v in idx.values()]})
    pop.to_csv(DER / "population.csv", index=False)
    print(a[["year", "c8_all", "c8_pG40", "c8_dep", "c8_other", "d8_all", "any_vns"]].to_string(index=False))


if __name__ == "__main__":
    build()
