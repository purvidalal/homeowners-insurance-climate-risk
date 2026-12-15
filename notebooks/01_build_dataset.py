# %% [markdown]
# # Notebook 01: Build the ZIP-level analysis dataset
#
# **Term paper:** *Does homeowners insurance pricing reflect climate risk? ZIP-level cross-subsidies and state rate regulation*
#
# This notebook builds one row per ZIP code (ZCTA) by combining:
#
# | Source | What it gives us | Native geography |
# |---|---|---|
# | FIO / NAIC homeowners data, 2018–2022 (preserved by Consumer Federation of America) | premiums, paid losses, policies, claims, nonrenewals | ZIP (ZCTA) |
# | FEMA National Risk Index (NRI) | expected annual building loss by hazard, building value | Census tract |
# | Census 2020 ZCTA ↔ tract relationship file | overlap areas used to move tract data onto ZIPs | tract × ZCTA |
# | ACS 5-year 2018–2022 | income, home value, owner-occupancy, housing age | ZCTA |
# | FIO report, Appendix | each state's rate-filing regime (prior approval / file-and-use / use-and-file) | state |
# | Census cartographic boundaries | ZCTA polygons for maps and spatial models | ZCTA |
#
# **Key design choice: covered perils only.** A standard homeowners policy (HO-3) excludes flood, which is covered by the NFIP, and earthquake. It also excludes landslide, and drought and heat do not damage buildings in an insurable way. So the "expected climate loss" a homeowners premium *should* reflect uses only the NRI hazards a homeowners policy covers: hurricane wind, tornado, strong wind, hail, wildfire, winter weather, ice storm and lightning. If all-hazard NRI loss were used, coastal and riverine ZIPs would look heavily underpriced simply because their flood risk is priced by a different program.

# %%
import json, re, zipfile, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)   # pandas groupby.apply deprecation notices
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 160)

ROOT  = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
RAW   = ROOT / "data_raw"
CLEAN = ROOT / "data_clean"
CLEAN.mkdir(exist_ok=True)

def find_one(*patterns):
    """Return the first raw file matching any glob pattern (case-insensitive)."""
    files = [p for p in RAW.rglob("*") if p.is_file()]
    for pat in patterns:
        rx = re.compile(pat, re.I)
        hits = sorted(f for f in files if rx.search(f.name))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"No file in {RAW} matches {patterns}")

print("Raw files:")
for f in sorted(RAW.rglob("*")):
    if f.is_file():
        print(f"  {f.relative_to(RAW)}  ({f.stat().st_size/1e6:,.1f} MB)")

# %% [markdown]
# ## 1. FEMA National Risk Index: expected annual building loss by tract
#
# NRI column `<HAZ>_EALB` is the expected annual loss to **buildings** in dollars for hazard `<HAZ>`. `BUILDVALUE` is the total building exposure value in the tract.

# %%
COVERED = {   # perils normally covered by a standard homeowners (HO-3) policy
    "HRCN": "Hurricane (wind)", "TRND": "Tornado", "SWND": "Strong wind", "HAIL": "Hail",
    "WFIR": "Wildfire", "WNTW": "Winter weather", "ISTM": "Ice storm", "LTNG": "Lightning",
}
EXCLUDED = {  # excluded from standard policies or not a building-damage peril
    "CFLD": "Coastal flooding", "IFLD": "Inland flooding", "RFLD": "Riverine flooding (pre-v1.20 name)", "ERQK": "Earthquake",
    "LNDS": "Landslide", "TSUN": "Tsunami", "VLCN": "Volcanic activity",
    "AVLN": "Avalanche", "DRGT": "Drought", "HWAV": "Heat wave", "CWAV": "Cold wave",
}

nri_zip = find_one(r"NRI.*Census.?Tract.*\.zip$", r"NRI_Table_CensusTracts.*\.csv$")
if nri_zip.suffix == ".zip":
    zf = zipfile.ZipFile(nri_zip)
    csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv") and "tract" in n.lower()][0]
    opener = lambda: zf.open(csv_name)
else:
    opener = lambda: open(nri_zip, "rb")

header = pd.read_csv(opener(), nrows=0).columns
haz_cols = [f"{h}_EALB" for h in {**COVERED, **EXCLUDED} if f"{h}_EALB" in header]
nri = pd.read_csv(opener(), usecols=["TRACTFIPS", "STATEABBRV", "BUILDVALUE", *haz_cols],
                  dtype={"TRACTFIPS": str})
nri["TRACTFIPS"] = nri["TRACTFIPS"].str.zfill(11)
nri[haz_cols] = nri[haz_cols].fillna(0.0)
print(f"NRI tracts: {len(nri):,}   hazard columns found: {len(haz_cols)}")
missing = [h for h in COVERED if f"{h}_EALB" not in header]
print("Covered perils missing from file:", missing or "none")

# National split of expected building loss: covered vs. excluded perils
tot = nri[haz_cols].sum()
split = pd.DataFrame({
    "peril": [c[:4] for c in tot.index],
    "name": [{**COVERED, **EXCLUDED}[c[:4]] for c in tot.index],
    "covered_by_HO_policy": [c[:4] in COVERED for c in tot.index],
    "EAL_buildings_$bn": tot.values / 1e9,
}).sort_values("EAL_buildings_$bn", ascending=False)
split["share_%"] = 100 * split["EAL_buildings_$bn"] / split["EAL_buildings_$bn"].sum()
split.round(2)

# %% [markdown]
# ## 2. Move tract-level NRI onto ZIP codes (ZCTAs)
#
# A tract can straddle several ZIPs. We assume building value is spread evenly over a tract's land area, so a tract contributes to a ZIP in proportion to the share of its land inside that ZIP:
#
# $$w_{t,z} = \frac{\text{land area}(t \cap z)}{\text{land area}(t)}, \qquad \text{EAL}_z = \sum_t w_{t,z}\,\text{EAL}_t, \qquad \text{BV}_z = \sum_t w_{t,z}\,\text{BV}_t$$
#
# The ZIP's **expected loss rate** is then $\text{EAL}_z / \text{BV}_z$: dollars of expected annual damage per dollar of building value. It is a value-weighted average, so a large tract with few buildings doesn't dominate.

# %%
rel_path = find_one(r"tab20_zcta520_tract20.*\.txt$")
rel = pd.read_csv(rel_path, sep="|", dtype=str,
                  usecols=["GEOID_ZCTA5_20", "GEOID_TRACT_20", "AREALAND_TRACT_20", "AREALAND_PART"])
rel = rel.dropna(subset=["GEOID_ZCTA5_20", "GEOID_TRACT_20"])
rel[["AREALAND_TRACT_20", "AREALAND_PART"]] = rel[["AREALAND_TRACT_20", "AREALAND_PART"]].astype(float)
n_parts = rel.groupby("GEOID_TRACT_20")["GEOID_ZCTA5_20"].transform("size")
rel["w"] = np.where(rel["AREALAND_TRACT_20"] > 0,
                    rel["AREALAND_PART"] / rel["AREALAND_TRACT_20"], 1.0 / n_parts)
rel = rel.rename(columns={"GEOID_ZCTA5_20": "zcta", "GEOID_TRACT_20": "tract"})

# Match NRI tracts to 2020 tracts. Connecticut moved to "planning region" county codes in 2022,
# so newer NRI vintages carry CT tracts under new county FIPS; match those on state + 6-digit tract code.
m = rel.merge(nri, left_on="tract", right_on="TRACTFIPS", how="left")
unmatched_rel = m["TRACTFIPS"].isna()
if unmatched_rel.any():
    nri_ct = nri[nri["TRACTFIPS"].str[:2] == "09"].assign(key=lambda d: "09" + d["TRACTFIPS"].str[-6:])
    nri_ct = nri_ct[~nri_ct["key"].duplicated(keep=False)]
    fix = rel.loc[unmatched_rel.values].assign(key=lambda d: d["tract"].str[:2] + d["tract"].str[-6:])
    fix = fix.merge(nri_ct.drop(columns="TRACTFIPS"), on="key", how="inner").drop(columns="key")
    m = pd.concat([m[~unmatched_rel], fix], ignore_index=True)
print(f"Tract-ZCTA pieces with NRI data: {m['BUILDVALUE'].notna().mean():.1%}")

m = m.dropna(subset=["BUILDVALUE"])
wcols = haz_cols + ["BUILDVALUE"]
m[wcols] = m[wcols].mul(m["w"], axis=0)
nri_z = m.groupby("zcta")[wcols].sum()

cov_cols = [c for c in haz_cols if c[:4] in COVERED]
exc_cols = [c for c in haz_cols if c[:4] in EXCLUDED]
nri_z["eal_covered"]  = nri_z[cov_cols].sum(axis=1)
nri_z["eal_excluded"] = nri_z[exc_cols].sum(axis=1)
nri_z["eal_all"]      = nri_z["eal_covered"] + nri_z["eal_excluded"]
bv = nri_z["BUILDVALUE"].where(nri_z["BUILDVALUE"] > 0)
for c in ["eal_covered", "eal_excluded", "eal_all"]:
    nri_z[c.replace("eal_", "elr_") + "_per1000"] = 1000 * nri_z[c] / bv   # expected loss per $1,000 of building value
for c in cov_cols:                                                        # peril-level rates (used by SHAP later)
    nri_z[f"elr_{c[:4].lower()}_per1000"] = 1000 * nri_z[c] / bv
nri_z = nri_z.rename(columns={"BUILDVALUE": "nri_building_value"})
keep = ["nri_building_value", "eal_covered", "eal_excluded",
        "elr_covered_per1000", "elr_excluded_per1000", "elr_all_per1000"] + \
       [f"elr_{c[:4].lower()}_per1000" for c in cov_cols]
nri_z = nri_z[keep].reset_index()
print(f"ZCTAs with NRI risk: {len(nri_z):,}")
nri_z.describe().T.round(3)

# %% [markdown]
# ## 3. ACS 2018–2022 five-year estimates by ZCTA
#
# | Variable | ACS table |
# |---|---|
# | Median household income | B19013_001 |
# | Median home value (owner-occupied) | B25077_001 |
# | Owner-occupied share | B25003_002 / B25003_001 |
# | Population | B01003_001 |
# | Median year structure built | B25035_001 |
#
# Source file: the ACS 2022 5-year *table-based Summary File* (www2.census.gov), filtered to ZCTA rows. Suppressed cells are blank, and the Census sentinel codes (large negatives such as −666,666,666) are set to missing.

# %%
acs_path = find_one(r"acs5_2022_zcta.*\.csv$")
# Built from the Census Bureau's ACS 2022 5-year table-based Summary File (the Census API now needs a key).
# GEO_ID "860Z200US02139" -> ZCTA "02139"; column B19013_E001 = estimate 001 of table B19013.
acs = pd.read_csv(acs_path, dtype={"GEO_ID": str})
acs["zcta"] = acs["GEO_ID"].str[-5:]
acs = acs.rename(columns=lambda c: c.replace("_E", "_0").replace("_0001", "_001E").replace("_0002", "_002E") if c.startswith("B") else c)
acs = acs.rename(columns={
    "B19013_001E": "median_income", "B25077_001E": "median_home_value",
    "B25003_001E": "occ_units", "B25003_002E": "owner_units", "B01003_001E": "population",
    "B25035_001E": "median_year_built"})
num = ["median_income", "median_home_value", "occ_units", "owner_units", "population", "median_year_built"]
acs[num] = acs[num].apply(pd.to_numeric, errors="coerce")
acs[num] = acs[num].mask(acs[num] < 0)
acs["owner_share"] = acs["owner_units"] / acs["occ_units"].where(acs["occ_units"] > 0)
acs["median_year_built"] = acs["median_year_built"].mask(acs["median_year_built"] < 1900)
acs = acs[["zcta"] + num + ["owner_share"]]
print(f"ACS ZCTAs: {len(acs):,}")
acs.describe().T.round(2)

# %% [markdown]
# ## 4. ZCTA boundaries and coordinates
#
# Coordinates are projected to **USA Contiguous Albers Equal Area (EPSG:5070)**, so distances are in meters. GWR and spatial-autocorrelation tests in later notebooks use these coordinates.

# %%
shp = find_one(r"cb_2020_us_zcta520.*\.zip$")
zgeo = gpd.read_file(f"zip://{shp}")[["ZCTA5CE20", "ALAND20", "geometry"]].rename(
    columns={"ZCTA5CE20": "zcta", "ALAND20": "land_area_m2"})
zgeo = zgeo.to_crs(5070)
cent = zgeo.geometry.representative_point()
zgeo["x_albers"], zgeo["y_albers"] = cent.x, cent.y
ll = cent.to_crs(4326)
zgeo["lon"], zgeo["lat"] = ll.x, ll.y
zgeo.to_parquet(CLEAN / "zcta_geometry.parquet")   # GeoParquet: fast, and reload with gpd.read_parquet
print(f"ZCTA polygons: {len(zgeo):,}  -> data_clean/zcta_geometry.parquet")

# %% [markdown]
# ## 5. FIO / NAIC homeowners data (PCMI data call), 2018–2022
#
# The FIO *Supporting Underlying Metrics* workbook is a ZIP × year panel (25,593 ZIPs × 5 years) covering HO-3/HO-5 owner-occupied policies. Important properties, from the workbook's own disclaimer:
#
# * Only ZIPs with ≥10 reporting insurers and ≥50 policies are published (this drops 22% of ZIPs).
# * **Policy counts are not released**, only a policy-count decile (1–10). Section 8 therefore uses ACS owner-occupied housing units as weights.
# * Metrics are ratios: premium per policy, paid loss ratio (paid losses ÷ written premium), claim frequency and severity, nonrenewal and cancellation rates.
# * Paid losses can be **negative** in a year (salvage or subrogation recoveries exceed payments). These are kept, because pooling five years of losses nets them out.
# * Excluded from the data: residual-market (FAIR / Citizens) and surplus-lines policies, flood, and reinsurance.
#
# The ZIP field is numeric, so leading zeros were lost (e.g. `1001`); it is re-padded to five digits. FIO notes that its "ZIP Codes" are ZCTAs, so the field joins directly to Census geography.

# %%
fio_path = find_one(r"Supporting_Underlying_Metrics.*\.xlsx$")
fio = pd.read_excel(fio_path, sheet_name="Supporting Underlying Metrics", dtype={"ZIP Code": str})
fio = fio.rename(columns={
    "ZIP Code": "zcta", "Year": "year", "Policy Decile Grouping": "policy_decile",
    "Claim Frequency": "claim_freq", "Claim Severity": "claim_sev", "Loss Ratio": "loss_ratio",
    "Premiums Per Policy": "premium_pp", "Nonrenewal Rate": "nonrenewal_rate",
    "Nonpayment Cancellation Rate": "cancel_nonpay_rate",
    "Other than Nonpayment Cancellation Rate": "cancel_other_rate"})
fio["zcta"] = fio["zcta"].str.strip().str.split(".").str[0].str.zfill(5)
fio["loss_pp"] = fio["loss_ratio"] * fio["premium_pp"]          # paid losses per policy ($)
print(fio.shape, "| ZIPs:", fio["zcta"].nunique(), "| years:", sorted(fio["year"].unique()))
print(f"ZIP-years with negative paid losses: {(fio['loss_pp'] < 0).mean():.2%}")
fio.describe().T.round(3)

# %% [markdown]
# ### 5a. Collapse the panel to one row per ZIP (2018–2022 pooled)
#
# A single year's loss ratio in a small ZIP is dominated by luck: one hailstorm or one fire. Pooling five years is the standard actuarial remedy:
#
# $$\text{LR}^{pooled}_z = \frac{\sum_t \text{loss}_{zt}}{\sum_t \text{premium}_{zt}}$$
#
# Per-policy dollars are averaged across years. This treats the policy count as roughly stable within a ZIP over five years; FIO does not release counts, so we cannot do better.

# %%
g = fio.groupby("zcta")
zip5 = pd.DataFrame({
    "premium_pp":        g["premium_pp"].mean(),
    "loss_pp":           g["loss_pp"].mean(),
    "lr_pooled":         g["loss_pp"].sum() / g["premium_pp"].sum(),
    "claim_freq":        g["claim_freq"].mean(),
    "claim_sev_pooled":  g["loss_pp"].sum() / g["claim_freq"].sum().where(g["claim_freq"].sum() > 0),
    "nonrenewal_rate":   g["nonrenewal_rate"].mean(),
    "cancel_nonpay_rate": g["cancel_nonpay_rate"].mean(),
    "cancel_other_rate": g["cancel_other_rate"].mean(),
    "policy_decile":     g["policy_decile"].median().round().astype(int),
    "loss_pp_sd":        g["loss_pp"].std(),
    "n_neg_loss_years":  g["loss_pp"].apply(lambda s: (s < 0).sum()),
})
wide = fio.pivot(index="zcta", columns="year", values="premium_pp")
zip5["premium_2018"], zip5["premium_2022"] = wide[2018], wide[2022]
zip5["premium_growth_18_22"] = wide[2022] / wide[2018] - 1
lrw = fio.pivot(index="zcta", columns="year", values="loss_ratio")
zip5["lr_2018_20"] = (fio[fio.year <= 2020].groupby("zcta")["loss_pp"].sum()
                      / fio[fio.year <= 2020].groupby("zcta")["premium_pp"].sum())
zip5 = zip5.reset_index()
zip5.describe().T.round(3)

# %% [markdown]
# ## 6. Assign each ZIP to a state
#
# The FIO file has no state field. A ZCTA's state is taken from the 2020 relationship file: the state holding the largest share of the ZCTA's land area. About 1% of ZCTAs cross a state line.

# %%
FIPS = {"01":"AL","02":"AK","04":"AZ","05":"AR","06":"CA","08":"CO","09":"CT","10":"DE","11":"DC","12":"FL",
        "13":"GA","15":"HI","16":"ID","17":"IL","18":"IN","19":"IA","20":"KS","21":"KY","22":"LA","23":"ME",
        "24":"MD","25":"MA","26":"MI","27":"MN","28":"MS","29":"MO","30":"MT","31":"NE","32":"NV","33":"NH",
        "34":"NJ","35":"NM","36":"NY","37":"NC","38":"ND","39":"OH","40":"OK","41":"OR","42":"PA","44":"RI",
        "45":"SC","46":"SD","47":"TN","48":"TX","49":"UT","50":"VT","51":"VA","53":"WA","54":"WV","55":"WI",
        "56":"WY","72":"PR"}
st = (rel.assign(state_fips=rel["tract"].str[:2])
         .groupby(["zcta", "state_fips"])["AREALAND_PART"].sum().reset_index()
         .sort_values("AREALAND_PART", ascending=False).drop_duplicates("zcta"))
st["state"] = st["state_fips"].map(FIPS)
zip_state = st[["zcta", "state"]]
zip5 = zip5.merge(zip_state, on="zcta", how="left")
print("ZIPs without a state:", zip5["state"].isna().sum())

# DATA FIX: Texas insurers did not report nonrenewals in the PCMI data call (the FIO report excludes Texas from its
# nonrenewal figures for this reason). In the public file every Texas ZIP shows exactly 0, so those zeros are missing data.
tx_zero_share = (zip5.loc[zip5.state == "TX", "nonrenewal_rate"] == 0).mean()
print(f"Texas ZIPs with nonrenewal rate exactly 0: {tx_zero_share:.1%} -> set to missing")
zip5.loc[zip5.state == "TX", "nonrenewal_rate"] = np.nan

cov = zip5.groupby("state").size().reindex(sorted(set(FIPS.values()) - {"PR"}), fill_value=0)
print("\nStates with NO ZIPs in the FIO public file (did not participate, or all ZIPs suppressed):")
print(sorted(cov[cov == 0].index.tolist()))
cov.sort_values().head(12)

# %% [markdown]
# ## 7. State rate-filing regime (FIO report, Appendix A.4, sourced from the NAIC)
#
# Transcribed from the table "State Insurance Rate Regulatory Regimes by Region" (report p. 48), which classifies each state's homeowners rate-filing law over the 2018–2022 data period:
#
# * **Prior approval:** the insurer may not use a new rate until the regulator approves it.
# * **File-and-use:** the rate takes effect after a review window unless the regulator objects.
# * **Use-and-file:** the insurer uses the rate immediately and files afterwards.
# * **Flex band** (AK) and **open rating** (WY).
#
# The main comparison is **prior approval vs. competitive regimes** (file-and-use + use-and-file + open + flex), the split the FIO report itself draws: "States that use open rating, use-and-file, and file-and-use regulation predominately rely upon market competition."

# %%
REGIME = {
  "prior_approval": ["AL","LA","MS","NC","SC","TN","MD","NJ","NY","PA","WV","ND","CA","HI","WA"],
  "file_and_use":   ["AR","FL","GA","VA","CT","DE","DC","ME","MA","NH","RI","IN","MI","MN","OH",
                     "MT","NE","SD","KS","TX","CO","NV","NM","OR"],
  "use_and_file":   ["KY","VT","IL","IA","MO","WI","OK","AZ","UT","ID"],
  "flex_band":      ["AK"],
  "open_rating":    ["WY"],
}
regime = pd.DataFrame([(s, r) for r, ss in REGIME.items() for s in ss], columns=["state", "regime"])
assert regime["state"].is_unique and len(regime) == 51
regime["prior_approval"] = (regime["regime"] == "prior_approval").astype(int)
print(regime["regime"].value_counts())
regime.to_csv(CLEAN / "state_rate_regime.csv", index=False)

# %% [markdown]
# ## 8. Merge everything and build the cross-subsidy measures
#
# ### Measure 1: realized cross-subsidy (what actually happened, 2018–2022)
#
# Within a state, suppose every ZIP were priced to the **same** loss ratio: the state's overall pooled ratio $\text{LR}_s$. A ZIP's risk-consistent premium would then be $\text{loss}_z / \text{LR}_s$. The gap
#
# $$T_z = \text{premium}_z - \frac{\text{loss}_z}{\text{LR}_s}$$
#
# is the dollar amount per policy per year the ZIP pays **above (+) or below (−)** what its own claims justify at the state's average markup. By construction the $T_z$ sum to zero within each state (weighted by housing units), so it is a pure **transfer** between ZIPs and not a statement about insurer profit. The relative loss ratio $\text{LR}_z / \text{LR}_s$ is the same idea as a ratio: above 1 means subsidized.
#
# ### Measure 2: expected climate loss (forward-looking, NRI)
#
# $$\text{EL}^{cat}_z = \frac{\text{EAL}^{covered}_z}{\text{BV}_z} \times \text{median home value}_z$$
#
# This approximates the expected annual covered-peril catastrophe loss for a typical home. It overstates the dwelling value slightly because home value includes land; this is discussed as a limitation. Later notebooks test whether premiums rise one-for-one with $\text{EL}^{cat}$ (elasticity = 1) or less than one-for-one (compression), and whether compression is stronger under prior approval.

# %%
df = (zip5.merge(nri_z, on="zcta", how="left")
          .merge(acs, on="zcta", how="left")
          .merge(regime, on="state", how="left")
          .merge(zgeo.drop(columns="geometry"), on="zcta", how="left"))

# weights: owner-occupied units (FIO policy counts are not public); fall back to the state median
df["w"] = df["owner_units"]
df["w"] = df["w"].where(df["w"] > 0).fillna(df.groupby("state")["w"].transform("median"))

def wsum(x, w): return (x * w).sum()
stg = df.groupby("state")
state_lr = (stg.apply(lambda d: wsum(d["loss_pp"], d["w"]) / wsum(d["premium_pp"], d["w"]))
               .rename("lr_state"))
df = df.merge(state_lr, on="state", how="left")

df["rel_lr"]          = df["lr_pooled"] / df["lr_state"]
df["transfer_pp"]     = df["premium_pp"] - df["loss_pp"] / df["lr_state"]     # + = pays more than own losses justify
df["transfer_share"]  = df["transfer_pp"] / df["premium_pp"]
df["el_cat_pp"]       = df["elr_covered_per1000"] / 1000 * df["median_home_value"]
df["cat_load_share"]  = df["el_cat_pp"] / df["premium_pp"]                    # share of premium needed for expected cat loss
df["premium_to_value_per1000"] = 1000 * df["premium_pp"] / df["median_home_value"]
df["subsidizer"]      = (df["transfer_pp"] > 0).astype(int)

# national & within-state risk deciles (covered-peril expected loss rate)
df["risk_decile_nat"] = pd.qcut(df["elr_covered_per1000"], 10, labels=False, duplicates="drop") + 1
df["risk_decile_state"] = df.groupby("state")["elr_covered_per1000"].transform(
    lambda s: pd.qcut(s.rank(method="first"), 10, labels=False) + 1 if s.notna().sum() >= 10 else np.nan)
df["income_quintile_state"] = df.groupby("state")["median_income"].transform(
    lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1 if s.notna().sum() >= 5 else np.nan)

# sanity: transfers net to ~0 within each state
chk = df.groupby("state").apply(lambda d: wsum(d["transfer_pp"], d["w"]) / d["w"].sum())
print("Max |weighted mean transfer| across states: $", round(chk.abs().max(), 6))

# %% [markdown]
# ### 8a. Bühlmann credibility: how much of a ZIP's 5-year loss experience is signal?
#
# Actuaries handle noisy small-area experience with **Bühlmann credibility**. Within each state:
#
# * EPV = expected process variance, the average year-to-year variance of a ZIP's loss per policy (noise)
# * VHM = variance of hypothetical means, the spread of true ZIP means across the state (signal) ≈ Var(ZIP 5-yr means) − EPV/5
# * $k = \text{EPV}/\text{VHM}$, and the credibility weight on a ZIP's own 5-year mean is $Z = 5/(5+k)$
#
# A credibility-weighted loss blends the ZIP's experience with the state mean: $\hat{\text{loss}}_z = Z\,\overline{\text{loss}}_z + (1-Z)\,\mu_s$. Notebook 03 replaces the state-mean complement with a risk-model prediction. The resulting transfer measure is far less noisy for small, cat-hit ZIPs.

# %%
panel = fio.merge(zip_state, on="zcta", how="left")
panel.loc[panel.state == "TX", "nonrenewal_rate"] = np.nan   # see Section 6: Texas nonrenewals not reported
def buhlmann(d):
    m = d.groupby("zcta")["loss_pp"].agg(["mean", "var", "size"])
    m = m[m["size"] == 5]
    epv = m["var"].mean()
    vhm = max(m["mean"].var() - epv / 5, 1e-9)
    k = epv / vhm
    return pd.Series({"EPV": epv, "VHM": vhm, "k": k, "Z": 5 / (5 + k), "mu": m["mean"].mean()})
cred = panel.groupby("state").apply(buhlmann)
display(cred.sort_values("Z").round(3))

df = df.merge(cred[["Z", "mu"]].rename(columns={"Z": "cred_Z", "mu": "cred_mu"}),
              left_on="state", right_index=True, how="left")
df["loss_pp_cred"] = df["cred_Z"] * df["loss_pp"] + (1 - df["cred_Z"]) * df["cred_mu"]
state_lr_c = df.groupby("state").apply(lambda d: wsum(d["loss_pp_cred"], d["w"]) / wsum(d["premium_pp"], d["w"]))
df["lr_state_cred"] = df["state"].map(state_lr_c)
df["transfer_pp_cred"] = df["premium_pp"] - df["loss_pp_cred"] / df["lr_state_cred"]

# %% [markdown]
# ## 8b. HMDA mortgage applications, 2022 (CFPB / FFIEC)
#
# **Why HMDA belongs in an insurance paper:** lenders require hazard insurance on every mortgaged home, and the premium is part of the monthly payment (PITI: principal, interest, taxes, **insurance**) that enters the debt-to-income (DTI) ratio. Higher premiums therefore mechanically push borrowers toward DTI limits. Mispriced insurance can also distort collateral risk that lenders, and ultimately the GSEs, bear.
#
# **Construction.** The CFPB Data Browser API was streamed state by state for 2022 home-purchase applications that reached a decision (originated, approved-not-accepted, denied), keeping first-lien, owner-occupied, site-built single-family loans. Business, reverse and open-end loans were excluded. Each application was aggregated to its census tract in the browser, so only tract-level sums are stored: `hmda_2022_tract.csv`.
#
# Tract counts move onto ZIPs with the same land-share weights as NRI. DTI is reported in bands below 36% and above 49%, which are mapped to band midpoints. Denial reason codes: 1 = debt-to-income, 3 = credit history, 4 = collateral, 5 = insufficient cash.

# %%
hm_path = find_one(r"hmda_2022_tract.*\.csv$")
hm = pd.read_csv(hm_path, dtype={"tract": str})
hm["tract"] = hm["tract"].str.zfill(11)
cnt = [c for c in hm.columns if c != "tract"]
print(f"HMDA tracts: {len(hm):,} | applications: {hm['apps'].sum():,.0f} | originations: {hm['orig'].sum():,.0f}")

mh = rel[["zcta", "tract", "w"]].merge(hm, on="tract", how="inner")
mh[cnt] = mh[cnt].mul(mh["w"], axis=0)
hz = mh.groupby("zcta")[cnt].sum()
out = pd.DataFrame(index=hz.index)
out["hmda_apps"]            = hz["apps"]
out["hmda_orig"]            = hz["orig"]
out["denial_rate"]          = hz["den"] / hz["apps"]
out["denial_dti_rate"]      = hz["den_dti"] / hz["apps"]      # share of applications denied (at least partly) for DTI
out["denial_collateral_rate"] = hz["den_coll"] / hz["apps"]
out["denial_cash_rate"]     = hz["den_cash"] / hz["apps"]
out["dti43_share"]          = hz["dti43"] / hz["dtin_app"]     # applications with DTI >= 43%
out["dti_mean_orig"]        = hz["dti_s"] / hz["dti_n"]
out["ltv_mean_orig"]        = hz["ltv_s"] / hz["ltv_n"]
out["rate_mean_orig"]       = hz["rate_s"] / hz["rate_n"]
out["fha_share_orig"]       = hz["fha"] / hz["orig"]
out["loan_amt_mean_orig"]   = hz["amt_s"] / hz["orig"]
out["borrower_income_mean"] = 1000 * hz["inc_s"] / hz["inc_n"]  # HMDA income is reported in $000s
out["hmda_reliable"]        = (hz["apps"] >= 20).astype(int)
out = out.replace([np.inf, -np.inf], np.nan).reset_index()

df = df.merge(out, on="zcta", how="left")
# Insurance's share of a typical new borrower's DTI: annual premium / annual gross income, in DTI percentage points
df["ins_dti_points"]  = 100 * df["premium_pp"] / df["borrower_income_mean"]
df["premium_burden"]  = df["premium_pp"] / df["median_income"]          # premium as share of median household income
print(f"ZIPs with reliable HMDA (≥20 applications): {df['hmda_reliable'].eq(1).mean():.1%}")
df[["denial_rate", "denial_dti_rate", "denial_collateral_rate", "dti43_share", "fha_share_orig",
    "ins_dti_points", "premium_burden"]].describe().T.round(4)

# %% [markdown]
# ## 9. Coverage diagnostics and save
#
# Rows are kept even when a source is missing; each analysis notebook filters to the sample it needs and reports its N. The flags below record why a row might be dropped.

# %%
df["has_nri"] = df["elr_covered_per1000"].notna()
df["has_acs"] = df["median_income"].notna() & df["median_home_value"].notna()
df["analysis_sample"] = df["has_nri"] & df["has_acs"] & df["regime"].notna() & df["state"].notna()
# Data-anomaly flags (FIO warns individual ZIPs contain anomalies). Flagged rows stay in the file;
# analysis notebooks use `clean_sample` for headline results and the full sample as a robustness check.
# NOTE: very HIGH pooled loss ratios are NOT anomalies. They are the 2018-22 catastrophes (e.g. 95969 Paradise CA,
# Camp Fire, LR ~100; 95017 CZU Fire; 90265 Malibu, Woolsey Fire; 97488 Oregon 2020 Labor Day fires; Louisiana
# Hurricanes Laura/Ida). They carry ~30% of losses in CA, OR and LA and are exactly the climate signal under study,
# so they stay in. Only a NEGATIVE pooled loss ratio (recoveries exceeding payments over 5 years) is flagged.
df["cat_zip"] = df["lr_pooled"] > 5                      # catastrophe-hit ZIP (kept; used for descriptives/robustness)
df["flag_lr_extreme"]  = df["lr_pooled"] < 0
df["flag_prem_extreme"] = df.groupby("state")["premium_pp"].transform(lambda s: (s > s.quantile(0.999)) | (s < s.quantile(0.001)))
df["flag_freq_extreme"] = df["claim_freq"] > 1.5            # more than 1.5 paid claims per policy per year: implausible even in a catastrophe
df["clean_sample"] = df["analysis_sample"] & ~(df["flag_lr_extreme"] | df["flag_prem_extreme"] | df["flag_freq_extreme"])
print(df[["flag_lr_extreme", "flag_prem_extreme", "flag_freq_extreme", "cat_zip"]].sum())
print("Catastrophe ZIPs by state:", df.loc[df.cat_zip & df.analysis_sample, "state"].value_counts().head(6).to_dict())
print(f"Clean sample: {df['clean_sample'].sum():,} ZIPs")
print(f"ZIPs in FIO: {len(df):,}")
print(df[["has_nri", "has_acs", "analysis_sample"]].mean().round(4))
print(f"Analysis sample: {df['analysis_sample'].sum():,} ZIPs in {df.loc[df.analysis_sample,'state'].nunique()} jurisdictions (50 states + DC)")

df.to_parquet(CLEAN / "zip_analysis.parquet", index=False)
df.to_csv(CLEAN / "zip_analysis.csv", index=False)
panel.merge(df[["zcta", "regime", "prior_approval", "elr_covered_per1000", "median_income", "w"]],
            on="zcta", how="left").to_parquet(CLEAN / "zip_year_panel.parquet", index=False)
print("Saved: data_clean/zip_analysis.parquet (+csv), zip_year_panel.parquet, zcta_geometry.parquet, state_rate_regime.csv")

# %% [markdown]
# ## 10. First look: does the FIO headline replicate, and does it differ by regime?
#
# FIO's headline result: the riskiest ZIPs pay ~82% more premium yet still run ~18% higher loss ratios. Below, ZIPs are grouped into national deciles of covered-peril expected loss, and premium and pooled loss ratio are compared across deciles, separately for prior-approval and competitive-regime states.

# %%
s = df[df.analysis_sample].copy()
s["regime2"] = np.where(s["prior_approval"] == 1, "Prior approval", "Competitive")
tab = (s.groupby(["regime2", "risk_decile_nat"])
         .apply(lambda d: pd.Series({
             "ZIPs": len(d),
             "premium_pp": np.average(d["premium_pp"], weights=d["w"]),
             "pooled_LR": wsum(d["loss_pp"], d["w"]) / wsum(d["premium_pp"], d["w"]),
             "nonrenewal_%": 100 * np.average(d["nonrenewal_rate"], weights=d["w"]),
             "elr_per1000": np.average(d["elr_covered_per1000"], weights=d["w"]),
         })).round(3))
tab
