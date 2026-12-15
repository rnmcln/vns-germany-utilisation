"""Consistency checks on the extracted aggregates and agreement with the independent duplicate
extraction of the 2019-2022 data (principal-diagnosis listings and totals). Writes results/checks.csv."""
from pathlib import Path
import json, re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "inek"
out = []
RERUN = json.loads((RAW / "inek_drg_repeated_queries.json").read_text(encoding="utf-8")) if (RAW / "inek_drg_repeated_queries.json").exists() else {}


def chk(name, year, ok, detail=""):
    out.append({"check": name, "year": year, "pass": bool(ok), "detail": detail})


for f in sorted(RAW.glob("inek_drg_20*.json")):
    y = int(re.search(r"(\d{4})", f.name).group(1))
    d = json.loads(f.read_text(encoding="utf-8"))
    for q, rec in RERUN.get(str(y), {}).items():
        first = d.get(q)
        chk(f"repeated query supersedes failed first execution ({q})", y, True,
            f"first execution: {None if first is None else first.get('n')} with "
            f"{0 if first is None else sum(len(v) for v in first['sel'].values())} codes; repeated: {rec['n']}")
        d[q] = rec
    n = lambda q: (d.get(q) or {}).get("n")
    ref = {"G40": set(d["den_G40"]["sel"]["pdx"]), "DEP": set(d["den_Dep"]["sel"]["pdx"]), "BIP": set(d["den_Bip"]["sel"]["pdx"])}
    # 1 every code selection complete and free of foreign codes
    for q, v in d.items():
        if q == "catalogue" or not v:
            continue
        for fld, codes in v["sel"].items():
            if fld == "proc":
                continue
            cs = set(codes)
            for key, pref in (("G40", ("G40",)), ("DEP", ("F32", "F33")), ("BIP", ("F31",))):
                part = {c for c in cs if c.startswith(pref)}
                if part and q not in ("c8_pSev", "den_Sev"):
                    chk(f"selection complete {q}.{fld}.{key}", y, part == ref[key], f"{len(part)}/{len(ref[key])}")
        if v.get("info") and v["info"][20] is not None:
            chk(f"age distribution sums to 100 ({q})", y, abs(v["info"][20] - 100) <= 0.1, str(v["info"][20]))
    # 2 arithmetic
    c8, epi, dep, bip = n("c8_all"), n("c8_pG40"), n("c8_pDep"), n("c8_pBip") or 0
    chk("indication parts do not exceed total", y, epi + dep + bip <= c8, f"{epi}+{dep}+{bip}<={c8}")
    chk("severe codes within unipolar", y, n("c8_pSev") <= dep)
    chk("any-VNS episodes <= sum of code counts", y, n("any_vns") <= sum(n(q) or 0 for q in ("c8_all", "d8_all", "84_all", "a2_all", "92_all")))
    chk("any-VNS episodes >= largest code count", y, n("any_vns") >= max(n("c8_all"), n("d8_all")))
    chk("pdx G40 & sdx G40 within sdx G40", y, (n("c8_pG40_sG40") or 0) <= n("c8_sG40"))
    chk("generator replacements by indication within total", y, n("d8_pG40") + n("d8_pDepBip") <= n("d8_all"))
    reg = {r[0]: float(r[2]) for r in d["c8_all"]["regs"]["Hauptdiagnosen"]["rows"]}
    listed_g40 = sum(v for k, v in reg.items() if k.startswith("G40"))
    chk("rubric query >= listed subcodes (G40)", y, epi >= listed_g40, f"{epi}>={listed_g40}")
    chk("register total equals query total (c8 principal diagnoses)", y, abs(sum(reg.values()) - c8) < 1e-9,
        f"{sum(reg.values())} vs {c8}")

# 3 agreement with the independent duplicate extraction (2019-2022)
E = pd.read_csv(ROOT / "data" / "validation" / "duplicate_extraction_2019_2022.csv")
qmap = {"5-059.c8": "c8_all", "5-059.d8": "d8_all", "5-059.84": "84_all", "5-059.a2": "a2_all"}
for _, r in E.iterrows():
    d = json.loads((RAW / f"inek_drg_{int(r['year'])}.json").read_text(encoding="utf-8"))
    v = d[qmap[r["procedure"]]]
    if r["item"] == "total":
        new = float(v["n"])
    else:
        rows = [x for x in v["regs"]["Hauptdiagnosen"]["rows"] if x[0] == r["item"] or (r["item"] == "Rest" and x[0] == "---")]
        new = float(rows[0][2]) if rows else None
    chk(f"duplicate extraction {r['procedure']} {r['item']}", int(r["year"]), new == float(r["episodes"]), f"{r['episodes']} vs {new}")

C = pd.DataFrame(out)
(ROOT / "results").mkdir(exist_ok=True)
C.to_csv(ROOT / "results" / "checks.csv", index=False)
print(f"{len(C)} checks, {int(C['pass'].sum())} passed")
print(C[~C["pass"]].to_string(index=False))
