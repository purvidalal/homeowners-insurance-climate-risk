# Term paper: Does homeowners insurance pricing reflect climate risk?
**Columbia DSI, Data Science Applications in Banking & Insurance (Fall 2026). Purvi Dalal (pd2849). Due Dec 23, 12 pm, Canvas.**

## Folder layout
```
term_paper/
  data_raw/      original downloads, never edited
  data_clean/    outputs of notebook 01 (what all analysis notebooks read)
  notebooks/     01_build_dataset   02_descriptives_maps   03_regressions   04_gbm_shap   05_gwr   06_extensions
                 (.ipynb = executed notebook to submit; .py = same code, convert with src/py2nb.py)
  figures/       exported charts and maps for the paper
  src/py2nb.py   converts '# %%' scripts to notebooks
  requirements.txt
```
To rebuild: `pip install -r requirements.txt`, then run notebooks 01 → 06 in order. 06 (FIO reconciliation, border pairs, loss-shock event study, robustness) needs `geopandas` and takes ~2 minutes. 01 takes ~30 s; 02–05 take 2–8 minutes each (the state bootstraps and LISA permutations are the slow parts).

## Raw data (data_raw/)
| File | Source | Notes |
|---|---|---|
| `Supporting_Underlying_Metrics_...2018-2022-2.xlsx` | FIO / NAIC PCMI data call, Jan 2025; re-hosted by Consumer Federation of America after Treasury removed it | ZIP × year, 25,593 ZIPs, 2018–2022. HO-3/HO-5 owner-occupied. No policy counts released (decile only). ZIPs with <10 insurers or <50 policies suppressed. |
| `Analyses_of_US_Homeowners_Insurance_Markets_...pdf` | FIO report, Jan 2025 | Appendix A.4 (p. 48): state rate-filing regimes, sourced from the NAIC |
| `NRI_Table_CensusTracts_v1_20.csv` | FEMA National Risk Index v1.20 (Dec 2025), official `FEMA_NationalRiskIndex` ArcGIS layer "National Risk Index Census Tracts" | 85,154 tracts; building value + expected annual building loss (`*_EALB`) for 17 hazards. NRI now lives in FEMA's RAPT; hazards.fema.gov redirects there. v1.20 renames riverine flooding RFLD → IFLD (inland flooding). |
| `tab20_zcta520_tract20_natl.txt` | Census 2020 ZCTA–tract relationship file | land-area overlaps used as weights |
| `acs5_2022_zcta.csv` | ACS 2018–2022 5-year table-based Summary File, filtered to ZCTAs | B19013 income, B25077 home value, B25003 tenure, B01003 population, B25035 year built |
| `cb_2020_us_zcta520_500k.zip`, `cb_2020_us_state_20m.zip` | Census cartographic boundaries 2020 | maps, spatial weights, GWR coordinates |
| `hmda_2022_tract.csv` | CFPB HMDA Data Browser API, 2022 | tract sums for home-purchase, first-lien, owner-occupied, site-built 1–4 unit applications that reached a decision |

## Main analysis file: `data_clean/zip_analysis.parquet` (one row per ZIP)
| Column | Meaning |
|---|---|
| `premium_pp`, `loss_pp` | avg written premium / paid loss per policy, 2018–22 ($/yr) |
| `lr_pooled` | Σ losses / Σ premium over 5 years |
| `lr_state` | housing-unit-weighted pooled loss ratio of the ZIP's state |
| `rel_lr` | lr_pooled / lr_state (>1 = ZIP's claims are high relative to its premium → subsidized) |
| `transfer_pp` | premium − loss / lr_state: $ per policy per year paid **above (+)** or **below (−)** own losses at the state's average markup. Sums to 0 within state. |
| `transfer_pp_cred` | same, with Bühlmann-credibility-weighted losses (less noise) |
| `elr_covered_per1000` | NRI expected annual building loss from **homeowners-covered perils** (hurricane wind, tornado, strong wind, hail, wildfire, winter weather, ice storm, lightning) per $1,000 building value |
| `elr_excluded_per1000` | same for perils outside a standard policy (flood, earthquake, landslide, tsunami, volcano, heat/cold) |
| `elr_<peril>_per1000` | peril-level covered rates (for SHAP) |
| `el_cat_pp` | expected covered-peril cat loss for a median-value home ($/yr) |
| `cat_load_share` | el_cat_pp / premium_pp |
| `nonrenewal_rate`, `cancel_*_rate` | availability measures |
| `premium_growth_18_22` | 2022 premium / 2018 premium − 1 |
| `regime`, `prior_approval` | FIO/NAIC state rate-filing regime |
| `median_income`, `median_home_value`, `owner_share`, `median_year_built` | ACS 2018–22 |
| `denial_rate`, `denial_dti_rate`, `denial_collateral_rate`, `dti43_share`, `fha_share_orig` | HMDA 2022 |
| `ins_dti_points` | premium as % of a new borrower's gross income = insurance's contribution to DTI |
| `w` | weight = ACS owner-occupied units (FIO does not release policy counts) |
| `x_albers`, `y_albers`, `lat`, `lon` | ZCTA interior point (EPSG:5070 meters / WGS84) |
| `analysis_sample` | has FIO + NRI + ACS + regime |
| `clean_sample` | analysis_sample minus negative pooled loss ratios and the 0.1% premium tails per state (headline sample) |
| `cat_zip` | pooled loss ratio > 5 (catastrophe-hit ZIP; kept) |

Other outputs: `zip_year_panel.parquet` (ZIP × year, for dynamic tests), `zcta_geometry.parquet` (GeoParquet polygons), `state_rate_regime.csv`.

## Known limitations to state in the paper
* **Texas nonrenewals are missing.** Texas insurers did not report them, and the public file shows exactly 0 for every TX ZIP. They are set to missing in Notebook 01, so all nonrenewal analysis excludes TX.
* **Catastrophe ZIPs are kept on purpose.** 87 ZIPs have 5-year pooled loss ratios above 5 (Camp Fire/Paradise, CZU, Woolsey/Malibu, Oregon 2020 fires, Hurricanes Laura/Ida). They are real climate losses (~30% of CA, OR and LA losses), flagged `cat_zip` but not dropped. Raw losses are the primary loss measure; Bühlmann credibility-weighted losses (which shrink these ZIPs) are a robustness check.
* A 5-year window is short for catastrophe risk: realized losses understate expected cat losses in ZIPs that happened not to burn or flood in 2018–22, so realized-loss transfer measures partly capture the catastrophe *load* in premiums, not only cross-subsidy.
* FIO excludes residual-market (Citizens/FAIR) and surplus-lines policies, which are concentrated in the riskiest areas, so high-risk ZIPs are under-represented. FL coverage is below 50% of premium.
* FIO reports that its ZIP-level data were not validated individually and contain anomalies; results are reported on pooled/aggregated groups.
* No policy counts, so ACS owner-occupied units serve as the weight.
* NRI v1.20 is a forward-looking (2025) risk estimate compared with 2018–22 prices; risk drift over that window is small relative to cross-sectional differences.
* `el_cat_pp` uses home value (includes land) as the exposure, overstating dwelling value most in high-land-value areas (e.g. coastal CA).
* The regime is a legal classification; actual regulatory stringency varies within categories (Oh, Sen & Tenekedjieva 2022 measure it from filings).

## Files not in this repo (download into data_raw/ before running notebook 01)
* ZCTA boundaries: https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_zcta520_500k.zip
* ZCTA–tract relationship file: https://www2.census.gov/geo/docs/maps-data/data/rel2020/zcta520/tab20_zcta520_tract20_natl.txt

Run notebooks 01 → 05 in order; 01 rebuilds `data_clean/`.
