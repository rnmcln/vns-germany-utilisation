# Vagus nerve stimulation for depression and epilepsy in Germany, 2019–2025

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25217303.svg)](https://doi.org/10.5281/zenodo.25217303)

Extraction definitions, aggregate counts and analysis code for a nationwide study of inpatient vagus nerve stimulation (VNS) procedures in Germany by coded indication.

## Study summary

- **Design:** repeated cross-sectional analysis of aggregate hospital billing data transmitted under § 21 KHEntgG, queried in the InEK DatenBrowser (data years 2019 to 2025; preliminary January–May deliveries 2024 to 2026).
- **Outcome:** inpatient episodes with OPS 5-059.c8 (implantation or replacement of a VNS system with electrode), classified by principal diagnosis: epilepsy (G40), unipolar depression (F32, F33), bipolar depressive episode (F31.3–F31.5) or other. Generator replacement (5-059.d8) and electrode codes (5-059.84, 5-059.92, 5-059.a2) are reported descriptively.
- **Rates:** implantation episodes per 100,000 inpatient episodes with the same principal diagnosis, using the Destatis hospital diagnosis statistics (GENESIS table 23131-0001) as denominators; population from Eurostat (demo_pjan).
- **Models:** exact Poisson and conditional intervals; quasi-Poisson log-linear trends and pooled rate ratio; trend-based prediction for 2025 by simulation (seed 20251215); five alternative case definitions and denominators.

## Main results

| | 2019–2025 |
|---|---|
| System implantation episodes (5-059.c8) | 1,286 |
| Epilepsy principal diagnosis | 829 (64.5%) |
| Depression principal diagnosis (unipolar and bipolar) | 391 (30.4%) |
| Other principal diagnosis | 66 (5.1%) |
| Implantations per 100,000 epilepsy hospitalisations | 95.0 |
| Implantations per 100,000 unipolar depression hospitalisations | 19.4 |
| Pooled rate ratio, epilepsy vs unipolar depression (95% CI) | 4.88 (4.07–5.85) |
| Range of rate ratios across alternative analyses | 4.71–7.12 |
| Depression-coded implantations, 2025 observed vs predicted from 2019–2024 trend | 64 vs 38 (95% PI 20–63) |

## Repository layout

```
code/
  00_parse_destatis.py     Destatis GENESIS extract -> tidy diagnosis counts
  01_build_dataset.py      InEK query results -> annual analysis dataset (suppression flags and bounds)
  02_analysis.py           counts, trends, rates, rate ratios, sensitivity analyses -> results/
  03_figures.py            Figures 1-4 (vector PDF)
  04_validate.py           495 consistency checks -> results/checks.csv
data/
  raw/inek/                query results per data year (counts, Info-register distributions, listed registers)
  raw/destatis/            extract of GENESIS table 23131-0001 (principal diagnoses G40, F31, F32, F33)
  raw/eurostat/            population on 1 January, Germany
  derived/                 analysis-ready tables written by 01_build_dataset.py
  validation/              counts from the independent duplicate extraction (2019-2022)
metadata/
  query_manifest.csv       definition of every DatenBrowser query
results/
  numbers.json             every quantity reported in the text
  tables/                  CSV tables
  figures/                 Figure1.pdf to Figure4.pdf
  checks.csv               outcome of each consistency check
```

## Reproducing the analysis

```bash
pip install -r requirements.txt
python code/00_parse_destatis.py
python code/01_build_dataset.py
python code/02_analysis.py
python code/03_figures.py
python code/04_validate.py
```

The scripts run in a few seconds and need no network access.

## Data handling

- The DatenBrowser suppresses results based on fewer than five episodes. Suppressed cells are stored as missing with a flag, set to 2 in the analysis and bounded by 1 and 4 (`*_suppressed`, `*_lo`, `*_hi` columns).
- Suppressed cells are also set to 1 and 4 in bounding analyses (`suppression_bounds` in `results/numbers.json`).
- Every query was run against an assertion on the complete filter state; rubric selections were checked against the full catalogue list of the data year (`results/checks.csv`).
- The unit is the discharge episode. Episodes cannot be linked to patients.

## Data sources and licences

- InEK DatenBrowser, Institut für das Entgeltsystem im Krankenhaus (https://datenbrowser.inek.org). Only aggregate counts at or above the publication threshold are included. Registration is required to rerun the queries.
- Statistisches Bundesamt (Destatis), GENESIS-Online table 23131-0001, Datenlizenz Deutschland – Namensnennung – Version 2.0.
- Eurostat, demo_pjan, CC BY 4.0.

Code is released under the MIT licence.

## Citation

Please cite the archived release (see `CITATION.cff`):

Lawson McLean A, Fink L, Kubon S, Schwarz F, Senft C, Kamp MA (2026). Vagus nerve stimulation in Germany 2019–2025: extraction and analysis code. Zenodo. https://doi.org/10.5281/zenodo.25217303
