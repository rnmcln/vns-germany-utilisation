"""Descriptive and model-based analyses of VNS procedure episodes in Germany, 2019-2025.

All quantities quoted in the manuscript are written to results/numbers.json.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning
warnings.filterwarnings("ignore", category=PerfectSeparationWarning)  # saturated interaction model (zero residual df)
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DER, RES = ROOT / "data" / "derived", ROOT / "results"
TAB = RES / "tables"
TAB.mkdir(parents=True, exist_ok=True)
SEED = 20251215
rng = np.random.default_rng(SEED)

A = pd.read_csv(DER / "inek_drg_annual.csv").set_index("year")
DS = pd.read_csv(DER / "destatis_denominators.csv").set_index("year")
POP = pd.read_csv(DER / "population.csv").set_index("year")["population_jan1"]
PSY = pd.read_csv(DER / "inek_psy_denominators.csv").set_index("year") if (DER / "inek_psy_denominators.csv").exists() else None
YEARS = list(A.index)
NUM = {}


def exact_poisson_ci(k, alpha=0.05):
    lo = 0.0 if k == 0 else stats.chi2.ppf(alpha / 2, 2 * k) / 2
    hi = stats.chi2.ppf(1 - alpha / 2, 2 * k + 2) / 2
    return lo, hi


def rate_ci(k, d, per=1e5):
    lo, hi = exact_poisson_ci(k)
    return k / d * per, lo / d * per, hi / d * per


def rr_exact(k1, d1, k2, d2, alpha=0.05):
    """Rate ratio (1 vs 2) with exact conditional (Clopper-Pearson) interval."""
    n = k1 + k2
    plo = stats.beta.ppf(alpha / 2, k1, n - k1 + 1) if k1 > 0 else 0.0
    phi = stats.beta.ppf(1 - alpha / 2, k1 + 1, n - k1) if k1 < n else 1.0
    f = d2 / d1
    return (k1 / d1) / (k2 / d2), plo / (1 - plo) * f, phi / (1 - phi) * f


def poisson_trend(y, years, offset=None):
    """Log-linear trend; quasi-Poisson scale (Pearson chi2/df, floored at 1). Returns APC and 95% CI."""
    x = np.asarray(years, float) - np.mean(years)
    X = sm.add_constant(x)
    m = sm.GLM(np.asarray(y, float), X, family=sm.families.Poisson(),
               offset=None if offset is None else np.log(offset)).fit(scale="X2")
    b = m.params[1]
    se = m.bse[1] / np.sqrt(m.scale) * np.sqrt(max(m.scale, 1.0))   # scale floored at 1 (no underdispersion credit)
    tcrit = stats.t.ppf(0.975, m.df_resid)       # t reference for the estimated scale
    return {"apc": 100 * (np.exp(b) - 1), "lo": 100 * (np.exp(b - tcrit * se) - 1),
            "hi": 100 * (np.exp(b + tcrit * se) - 1), "dispersion": float(m.scale),
            "p": float(2 * stats.t.sf(abs(b / se), m.df_resid)), "df": int(m.df_resid)}


def save(df, name):
    df.to_csv(TAB / name, index=True)


# ---------------------------------------------------------------- 1. episode counts
cnt = pd.DataFrame({
    "system_c8": A["c8_all"], "epilepsy_G40": A["c8_pG40"], "unipolar_F32F33": A["c8_pDep"],
    "bipolar_F31_3to5": A["c8_pBip"], "depression_total": A["c8_dep"], "other": A["c8_other"],
    "generator_d8": A["d8_all"], "electrode_84": A["84_all"], "electrode_84_with_c8": A["84_with_c8"],
    "electrode_84_without_c8": A["84_without_c8"], "electrode_removal_a2": A["a2_all"],
    "electrode_revision_92": A["92_all"], "any_vns_episode": A["any_vns"]})
cnt["depression_share_pct"] = 100 * cnt["depression_total"] / cnt["system_c8"]
cnt["epilepsy_share_pct"] = 100 * cnt["epilepsy_G40"] / cnt["system_c8"]
cnt["other_share_pct"] = 100 * cnt["other"] / cnt["system_c8"]
save(cnt, "table1_episode_counts.csv")
tot = cnt.sum()
NUM["period"] = [int(min(YEARS)), int(max(YEARS))]
NUM["totals"] = {k: float(tot[k]) for k in ["system_c8", "epilepsy_G40", "depression_total", "unipolar_F32F33",
                                             "bipolar_F31_3to5", "other", "generator_d8", "electrode_84",
                                             "electrode_84_with_c8", "electrode_removal_a2",
                                             "electrode_revision_92", "any_vns_episode"]}
NUM["totals"]["depression_share_pct"] = 100 * tot["depression_total"] / tot["system_c8"]
NUM["totals"]["epilepsy_share_pct"] = 100 * tot["epilepsy_G40"] / tot["system_c8"]
NUM["totals"]["other_share_pct"] = 100 * tot["other"] / tot["system_c8"]
NUM["totals"]["c8_with_84_pct"] = 100 * A["c8_with_84"].sum() / A["c8_all"].sum()
NUM["annual"] = cnt.round(2).reset_index().to_dict(orient="records")

# ---------------------------------------------------------------- 2. trends in counts
tr = {}
for col in ["system_c8", "epilepsy_G40", "depression_total", "other", "generator_d8", "any_vns_episode"]:
    tr[col] = poisson_trend(cnt[col], YEARS)
    tr[col + "_excl_2020_2021"] = poisson_trend(cnt.loc[[y for y in YEARS if y not in (2020, 2021)], col],
                                                [y for y in YEARS if y not in (2020, 2021)])
# depression share: binomial logit with quasi-binomial scale
x = np.asarray(YEARS, float) - np.mean(YEARS)
mb = sm.GLM(np.column_stack([cnt["depression_total"], cnt["system_c8"] - cnt["depression_total"]]),
            sm.add_constant(x), family=sm.families.Binomial()).fit(scale="X2")
tcrit = stats.t.ppf(0.975, mb.df_resid)
seb = mb.bse[1] / np.sqrt(mb.scale) * np.sqrt(max(mb.scale, 1.0))
tr["depression_share_logit"] = {"or_per_year": float(np.exp(mb.params[1])),
                                "lo": float(np.exp(mb.params[1] - tcrit * seb)),
                                "hi": float(np.exp(mb.params[1] + tcrit * seb)),
                                "dispersion": float(mb.scale)}
NUM["trends"] = tr
pd.DataFrame(tr).T.to_csv(TAB / "table_trends.csv")

# ---------------------------------------------------------------- 3. utilisation relative to hospitalisations
# Primary: system implantation episodes with a G40 principal diagnosis per 100,000 full inpatient episodes with a
# G40 principal diagnosis, and with an F32/F33 principal diagnosis per 100,000 full inpatient episodes with an
# F32/F33 principal diagnosis (Destatis hospital diagnosis statistics, all hospitals). Numerator and denominator
# use the same code set; bipolar depressive episodes are added in a sensitivity analysis.
ry = [y for y in YEARS if y in DS.index]
DEN_E = DS.loc[ry, "G40"].astype(float)
DEN_D = (DS.loc[ry, "F32"] + DS.loc[ry, "F33"]).astype(float)
rates = []
for y in ry:
    ke, de = A.loc[y, "c8_pG40"], DEN_E[y]
    kd, dd = A.loc[y, "c8_pDep"], DEN_D[y]
    re_, rel, reh = rate_ci(ke, de)
    rd, rdl, rdh = rate_ci(kd, dd)
    rr, rrl, rrh = rr_exact(ke, de, kd, dd)
    rates.append({"year": y, "epi_k": ke, "epi_den": de, "epi_rate": re_, "epi_lo": rel, "epi_hi": reh,
                  "dep_k": kd, "dep_den": dd, "dep_rate": rd, "dep_lo": rdl, "dep_hi": rdh,
                  "rate_ratio": rr, "rr_lo": rrl, "rr_hi": rrh})
R = pd.DataFrame(rates).set_index("year")
save(R, "table2_rates.csv")


def pooled_rr(ke, de, kd, dd, yrs):
    """Quasi-Poisson model: count ~ indication + year (categorical) + offset(log denominator)."""
    ke, de, kd, dd = (np.asarray(v, float) for v in (ke, de, kd, dd))
    yrs = list(yrs)
    df = pd.DataFrame({"k": np.r_[ke, kd], "d": np.r_[de, dd], "epi": np.r_[np.ones(len(yrs)), np.zeros(len(yrs))],
                       "year": np.r_[yrs, yrs]})
    X = pd.get_dummies(df["year"].astype(str), drop_first=True, dtype=float)
    X.insert(0, "epi", df["epi"]); X = sm.add_constant(X)
    m = sm.GLM(df["k"], X, family=sm.families.Poisson(), offset=np.log(df["d"])).fit(scale="X2")
    b = m.params["epi"]
    se = m.bse["epi"] / np.sqrt(m.scale) * np.sqrt(max(float(m.scale), 1.0))
    tcrit = stats.t.ppf(0.975, max(m.df_resid, 1))
    Xi = X.copy()
    for c in [c for c in X.columns if c not in ("const", "epi")]:
        Xi[c + ":epi"] = X[c] * X["epi"]
    mi = sm.GLM(df["k"], Xi, family=sm.families.Poisson(), offset=np.log(df["d"])).fit()
    m0 = sm.GLM(df["k"], X, family=sm.families.Poisson(), offset=np.log(df["d"])).fit()
    lr = m0.deviance - mi.deviance; ddf = m0.df_resid - mi.df_resid
    return {"rr": float(np.exp(b)), "lo": float(np.exp(b - tcrit * se)), "hi": float(np.exp(b + tcrit * se)),
            "dispersion": float(m.scale), "heterogeneity_lr": float(lr), "heterogeneity_df": int(ddf),
            "heterogeneity_p": float(stats.chi2.sf(lr, ddf)) if ddf > 0 else None}


NUM["rates"] = {
    "years": ry, "denominator_source": "Destatis hospital diagnosis statistics, GENESIS 23131-0001",
    "epi_rate_pooled": float(R.epi_k.sum() / R.epi_den.sum() * 1e5),
    "dep_rate_pooled": float(R.dep_k.sum() / R.dep_den.sum() * 1e5),
    "pooled_rr": pooled_rr(R.epi_k, R.epi_den, R.dep_k, R.dep_den, ry),
    "epi_rate_trend": poisson_trend(R.epi_k, ry, R.epi_den),
    "dep_rate_trend": poisson_trend(R.dep_k, ry, R.dep_den),
    "denominator_trend_epi": poisson_trend(R.epi_den, ry), "denominator_trend_dep": poisson_trend(R.dep_den, ry),
    "denominators": {int(y): {"G40": float(DEN_E[y]), "F32F33": float(DEN_D[y])} for y in ry},
    "annual": R.round(3).reset_index().to_dict(orient="records")}
# change 2019 -> last year in rate terms
NUM["rates"]["dep_rate_first_last"] = [float(R.dep_rate.iloc[0]), float(R.dep_rate.iloc[-1])]
NUM["rates"]["epi_rate_first_last"] = [float(R.epi_rate.iloc[0]), float(R.epi_rate.iloc[-1])]

# ---------------------------------------------------------------- 4. sensitivity analyses
sens = []
def add_sens(label, ke, de, kd, dd, yrs, note):
    p = pooled_rr(ke, de, kd, dd, yrs)
    yl = sorted(int(v) for v in yrs)
    span = f"{yl[0]}-{yl[-1]}" if yl == list(range(yl[0], yl[-1] + 1)) else ", ".join(map(str, yl))
    sens.append({"analysis": label, "years": span, "epi_k": float(np.sum(ke)),
                 "dep_k": float(np.sum(kd)), "epi_rate": float(np.sum(ke) / np.sum(de) * 1e5),
                 "dep_rate": float(np.sum(kd) / np.sum(dd) * 1e5), **p, "note": note})

add_sens("Primary definition", R.epi_k, R.epi_den, R.dep_k, R.dep_den, ry,
         "G40 vs F32/F33; Destatis denominators")
add_sens("Bipolar depressive episodes added", R.epi_k, R.epi_den, A.loc[ry, "c8_dep"],
         R.dep_den + DS.loc[ry, "F31"], ry,
         "numerator adds F31.3-F31.5; denominator adds all F31 episodes (4-digit counts not published)")
oth_sdep = (A["c8_sDepBip"] - A["c8_pDepBip_sDepBip"] - A["c8_pG40_sDepBip"]).clip(lower=0)
oth_sepi = (A["c8_sG40"] - A["c8_pG40_sG40"] - A["c8_pDepBip_sG40"]).clip(lower=0)
NUM["other_reclassification"] = {"other_with_secondary_depression": float(oth_sdep.sum()),
                                 "other_with_secondary_epilepsy": float(oth_sepi.sum()),
                                 "other_total": float(A["c8_other"].sum()),
                                 "annual": pd.DataFrame({"other": A["c8_other"], "sec_dep": oth_sdep, "sec_epi": oth_sepi}).reset_index().to_dict(orient="records")}
add_sens("Secondary-diagnosis reassignment", A.loc[ry, "c8_pG40"] + oth_sepi.loc[ry], R.epi_den,
         A.loc[ry, "c8_pDep"] + oth_sdep.loc[ry], R.dep_den, ry,
         "episodes with another principal diagnosis assigned to the indication coded as secondary diagnosis")
if PSY is not None:
    py = [y for y in YEARS if y in PSY.index]
    de_i = A.loc[py, "den_G40"] + PSY.loc[py, "den_G40"]
    dd_i = A.loc[py, "den_Dep"] + PSY.loc[py, "den_Dep"]
    ds_i = A.loc[py, "den_Sev"] + PSY.loc[py, "den_Sev"]
    add_sens("InEK DRG + PSY denominators", A.loc[py, "c8_pG40"], de_i, A.loc[py, "c8_pDep"], dd_i, py,
             "same billing data as the numerators; includes partial inpatient (day-clinic) episodes")
    add_sens("Severe-episode codes only", A.loc[py, "c8_pG40"], de_i, A.loc[py, "c8_pSev"], ds_i, py,
             "F32.2/F32.3/F33.2/F33.3 in numerator and denominator (InEK DRG + PSY)")
    NUM["denominator_agreement"] = [
        {"year": int(y), "G40_inek": float(de_i[y]), "G40_destatis": float(DS.loc[y, "G40"]),
         "F32F33_inek": float(dd_i[y]), "F32F33_inek_drg_only": float(A.loc[y, "den_Dep"]),
         "F32F33_destatis": float(DS.loc[y, "F32"] + DS.loc[y, "F33"])} for y in py]
ny = [y for y in ry if y not in (2020, 2021)]
add_sens("Excluding 2020-2021", R.loc[ny, "epi_k"], R.loc[ny, "epi_den"], R.loc[ny, "dep_k"], R.loc[ny, "dep_den"], ny,
         "pandemic years removed")

# bounding: suppressed cells (1-4 episodes) set to their lower and upper bounds instead of 2
bounds = {}
for side in ("lo", "hi"):
    dep_b = A.loc[ry, f"c8_dep_{side}"]
    p_bip = pooled_rr(R.epi_k, R.epi_den, dep_b, R.dep_den + DS.loc[ry, "F31"], ry)
    inv = "hi" if side == "lo" else "lo"      # larger overlap terms leave fewer 'other' episodes to reassign
    sdep = (A["c8_sDepBip"] - A[f"c8_pDepBip_sDepBip_{inv}"] - A[f"c8_pG40_sDepBip_{inv}"]).clip(lower=0)
    sepi = (A["c8_sG40"] - A[f"c8_pG40_sG40_{inv}"] - A[f"c8_pDepBip_sG40_{inv}"]).clip(lower=0)
    p_re = pooled_rr(A.loc[ry, "c8_pG40"] + sepi.loc[ry], R.epi_den, A.loc[ry, "c8_pDep"] + sdep.loc[ry], R.dep_den, ry)
    t_dep = poisson_trend(dep_b, ry)
    bounds[side] = {"bipolar_added_rr": p_bip["rr"], "reassignment_rr": p_re["rr"],
                    "depression_total_apc": t_dep["apc"], "depression_share_2023_pct": float(100 * dep_b[2023] / A.loc[2023, "c8_all"])}
NUM["suppression_bounds"] = bounds
S = pd.DataFrame(sens)
S.to_csv(TAB / "table3_sensitivity.csv", index=False)
NUM["sensitivity"] = S.round(4).to_dict(orient="records")

# ---------------------------------------------------------------- 4b. January-May comparison (preliminary deliveries)
jm = json.loads((ROOT / "data" / "raw" / "inek" / "inek_drg_jan_may.json").read_text(encoding="utf-8"))
NUM["jan_may"] = {y: {q: (None if v["s"] else v["n"]) for q, v in d.items() if q != "catalogue"} for y, d in jm.items()}

# ---------------------------------------------------------------- 5. population-based rates
pr = []
for y in YEARS:
    if y in POP.index:
        pr.append({"year": y, "system_per_million": A.loc[y, "c8_all"] / POP[y] * 1e6,
                   "epi_per_million": A.loc[y, "c8_pG40"] / POP[y] * 1e6,
                   "dep_per_million": A.loc[y, "c8_dep"] / POP[y] * 1e6})
P = pd.DataFrame(pr).set_index("year"); save(P, "table_population_rates.csv")
NUM["per_million"] = {"mean_system": float(P.system_per_million.mean()), "mean_epi": float(P.epi_per_million.mean()),
                      "mean_dep": float(P.dep_per_million.mean()), "annual": P.round(3).reset_index().to_dict(orient="records")}

# ---------------------------------------------------------------- 6. last observed year against the preceding trend
last = max(YEARS); prev = [y for y in YEARS if y < last]
post = {}
for col in ["system_c8", "epilepsy_G40", "depression_total"]:
    yv = cnt.loc[prev, col].values; xv = np.asarray(prev, float) - np.mean(prev)
    m = sm.GLM(yv, sm.add_constant(xv), family=sm.families.Poisson()).fit(scale="X2")
    xl = last - np.mean(prev)
    draws = rng.multivariate_normal(m.params, m.cov_params(), size=20000)
    mu = np.exp(draws[:, 0] + draws[:, 1] * xl)
    phi = max(m.scale, 1.0)
    # quasi-Poisson predictive draws via negative binomial with matching variance (phi*mu)
    if phi > 1.0001:
        r_ = mu / (phi - 1); pred = rng.negative_binomial(r_, r_ / (r_ + mu))
    else:
        pred = rng.poisson(mu)
    post[col] = {"observed": float(cnt.loc[last, col]), "predicted": float(np.exp(m.params[0] + m.params[1] * xl)),
                 "pi_lo": float(np.percentile(pred, 2.5)), "pi_hi": float(np.percentile(pred, 97.5)),
                 "dispersion": float(m.scale)}
NUM["last_year_vs_trend"] = {"year": int(last), "trend_years": [int(min(prev)), int(max(prev))], **post}

# ---------------------------------------------------------------- 7. age and sex by indication (pooled over years)
I = pd.read_csv(DER / "inek_info_distributions.csv")
bands = [c for c in I.columns if c.startswith("age_") and c != "age_sum"]
demo = {}
for q, lab in [("c8_pG40", "epilepsy"), ("c8_pDep", "unipolar"), ("c8_pBip", "bipolar"), ("c8_all", "all_c8")]:
    s = I[I["query"] == q]
    w = s["n"]
    age = (s[bands].mul(w, axis=0).sum() / w.sum())
    demo[lab] = {"n": float(w.sum()),
                 "male_pct": float((s["male_pct"] * w).sum() / w.sum()),
                 "under18_pct": float(age[bands[:7]].sum()),
                 "age18_49_pct": float(age[["age_18-29", "age_30-39", "age_40-49"]].sum()),
                 "age50_64_pct": float(age[["age_50-54", "age_55-59", "age_60-64"]].sum()),
                 "age65plus_pct": float(age[["age_65-74", "age_75-79", "age_80+"]].sum()),
                 "los_mean": float((s["los_mean"] * w).sum() / w.sum())}
NUM["demographics"] = demo
pd.DataFrame(demo).T.to_csv(TAB / "table_demographics.csv")

# ---------------------------------------------------------------- 8. hospital size (register; lower bound)
G = pd.read_csv(DER / "inek_registers.csv")
h = G[G["code"].str.startswith("hospital:")].copy()
h["big"] = h["code"].str.contains("1000 Betten")
hb = h.groupby("year").apply(lambda d: d.loc[d.big, "episodes"].sum(), include_groups=False)
NUM["hospital_1000plus_beds_pct_lower_bound"] = float(100 * hb.sum() / A.loc[hb.index, "c8_all"].sum())

(RES / "numbers.json").write_text(json.dumps(NUM, indent=1, default=float))
print(json.dumps({k: NUM[k] for k in ["totals", "rates", "last_year_vs_trend", "demographics"]}, indent=1, default=float)[:6000])
