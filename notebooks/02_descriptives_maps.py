# %% [markdown]
# # Notebook 02: Descriptive evidence, maps and spatial clusters
#
# **Question for this notebook:** before any regression, what do the raw patterns say about whether homeowners premiums track climate risk, and whether the answer differs between **prior-approval** states (regulator must approve rate changes) and **competitive** states (file-and-use, use-and-file, open rating, flex band)?
#
# Contents:
# 1. Sample and summary statistics by regime (Table 1)
# 2. Replicating the FIO headline, and why the choice of risk measure matters
# 3. National risk-decile gradients by regime (Figure 1)
# 4. **Within-state** risk-decile gradients, which remove differences between states (Figure 2)
# 5. Map of the realized cross-subsidy (Figures 3–4)
# 6. Spatial autocorrelation: global Moran's I and LISA clusters of over- and under-paying ZIPs (Figure 5)
# 7. Who pays? Cross-subsidy by within-state income quintile (Figure 6)
#
# All averages are weighted by owner-occupied housing units (FIO does not publish policy counts). The sample is `clean_sample` from Notebook 01: ZIPs with FIO, NRI, ACS and regime data, after dropping 200 ZIPs flagged as anomalous.

# %%
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import style; style.apply()
from style import C_COMP, C_PA, REGIME_COLORS, REGIME_MARKERS, DIVERGING, save, source
CLEAN, FIG = ROOT / "data_clean", ROOT / "figures"
FIG.mkdir(exist_ok=True)
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 40)

df = pd.read_parquet(CLEAN / "zip_analysis.parquet")
s = df[df["clean_sample"]].copy()
s["regime2"] = np.where(s["prior_approval"] == 1, "Prior approval", "Competitive")
SRC = "Sources: FIO/NAIC PCMI data 2018–22 (via CFA); FEMA National Risk Index v1.20; ACS 2018–22; FIO/NAIC rate-regime classification."

def wmean(x, w):
    x, w = np.asarray(x, float), np.asarray(w, float)
    m = np.isfinite(x) & np.isfinite(w)
    return np.average(x[m], weights=w[m]) if m.any() and w[m].sum() > 0 else np.nan   # NaN for groups with no data (e.g. TX nonrenewals)
def wstats(d, col):
    x, w = d[col].to_numpy(float), d["w"].to_numpy(float)
    m = np.isfinite(x) & np.isfinite(w); x, w = x[m], w[m]
    mu = np.average(x, weights=w); se = np.sqrt(np.sum(w**2 * (x - mu)**2)) / w.sum()
    return pd.Series({"mean": mu, "lo": mu - 1.96 * se, "hi": mu + 1.96 * se, "n": len(x)})
def pooled_lr(d): return (d["loss_pp"] * d["w"]).sum() / (d["premium_pp"] * d["w"]).sum()
print(f"Clean sample: {len(s):,} ZIPs | {s['state'].nunique()} jurisdictions")
print(s["regime2"].value_counts())

# %% [markdown]
# ## 1. Table 1: summary statistics by regime

# %%
rows = {
    "ZIP codes": lambda d: len(d),
    "States (incl. DC)": lambda d: d["state"].nunique(),
    "Premium per policy, $": lambda d: wmean(d.premium_pp, d.w),
    "Paid loss per policy, $": lambda d: wmean(d.loss_pp, d.w),
    "Pooled loss ratio": pooled_lr,
    "Covered-peril expected loss, $ per $1,000": lambda d: wmean(d.elr_covered_per1000, d.w),
    "Excluded-peril expected loss, $ per $1,000": lambda d: wmean(d.elr_excluded_per1000, d.w),
    "Nonrenewal rate, %": lambda d: 100 * wmean(d.nonrenewal_rate, d.w),
    "Premium growth 2018–22, %": lambda d: 100 * wmean(d.premium_growth_18_22, d.w),
    "Median household income, $": lambda d: wmean(d.median_income, d.w),
    "Median home value, $": lambda d: wmean(d.median_home_value, d.w),
    "Premium as % of new borrower income (DTI pts)": lambda d: wmean(d.ins_dti_points, d.w),
    "Mortgage denial rate (HMDA 2022), %": lambda d: 100 * wmean(d.denial_rate, d.w),
}
t1 = pd.DataFrame({g: {k: f(d) for k, f in rows.items()} for g, d in
                   [("All", s), ("Competitive", s[s.regime2 == "Competitive"]), ("Prior approval", s[s.regime2 == "Prior approval"])]})
t1.round(2).to_csv(FIG / "table1_summary_by_regime.csv")
t1.round(2)

# %% [markdown]
# ## 2. Replicating the FIO headline, and why the risk measure matters
#
# FIO's January 2025 report found that the highest-risk ZIPs paid about 82% more in premiums than the lowest-risk ones, yet still had loss ratios about 18% higher. Below, the same comparison (top vs. bottom quintile of expected loss) is run twice: once with FEMA's **all-hazard** expected loss, and once with only the **perils a homeowners policy covers**.

# %%
def headline(col):
    q = pd.qcut(s[col], 5, labels=False)
    out = s.groupby(q).apply(lambda d: pd.Series({"premium": wmean(d.premium_pp, d.w), "lr": pooled_lr(d)}))
    return pd.Series({"premium gap top vs bottom quintile, %": 100 * (out.premium.iloc[-1] / out.premium.iloc[0] - 1),
                      "loss-ratio gap top vs bottom quintile, %": 100 * (out.lr.iloc[-1] / out.lr.iloc[0] - 1)})
hl = pd.DataFrame({"All-hazard NRI loss": headline("elr_all_per1000"),
                   "Covered-peril NRI loss": headline("elr_covered_per1000")}).round(1)
hl.to_csv(FIG / "table2_fio_headline_replication.csv")
hl

# %% [markdown]
# ## 3. Figure 1: premiums and loss ratios across national risk deciles
#
# ZIPs are ranked nationally by covered-peril expected loss (decile 1 = lowest risk). If premiums fully reflected risk, the pooled loss ratio would be **flat** across deciles: higher expected losses would be matched by proportionally higher premiums.

# %%
s["risk_dec"] = pd.qcut(s["elr_covered_per1000"], 10, labels=False) + 1
g1 = s.groupby(["regime2", "risk_dec"]).apply(lambda d: pd.Series({
    "premium": wmean(d.premium_pp, d.w), "lr": pooled_lr(d),
    "nonrenew": 100 * wmean(d.nonrenewal_rate, d.w), "n": len(d)})).reset_index()

fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
for ax, col, title, fmt in zip(axes, ["premium", "lr", "nonrenew"],
        ["Premium per policy ($/yr)", "Pooled paid loss ratio, 2018–22", "Nonrenewal rate (%)"],
        ["${:,.0f}", "{:.2f}", "{:.1f}%"]):
    for r, d in g1.groupby("regime2"):
        ax.plot(d.risk_dec, d[col], color=REGIME_COLORS[r], marker=REGIME_MARKERS[r], label=r)
        ax.annotate(fmt.format(d[col].iloc[-1]), (10, d[col].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=style.TEXT)
    ax.set_title(title); ax.set_xticks(range(1, 11)); ax.set_xlim(0.5, 11.6)
axes[0].legend(loc="upper left")
fig.supxlabel("National decile of covered-peril expected loss (1 = lowest risk, 10 = highest)", fontsize=10, color=style.TEXT2, y=-0.02)
fig.suptitle("Figure 1. In the riskiest ZIPs, prior-approval states charge less, lose more, and drop more policies",
             x=0, ha="left", fontsize=12.5, fontweight="bold", y=1.04)
fig.text(0, -0.09, SRC, fontsize=7.5, color=style.TEXT2); save(fig, "fig1_national_risk_deciles", FIG); plt.show()
g1.round(3)

# %% [markdown]
# ## 4. Figure 2: within-state risk gradients (the cleaner comparison)
#
# Figure 1 mixes states: the prior-approval top decile is largely California and Gulf-coast ZIPs, the competitive one largely Florida and Texas. To compare like with like, each ZIP is ranked **within its own state** and its premium, loss ratio and nonrenewal rate are expressed **relative to its state's average** (state = 1.00). This is the descriptive counterpart of the state-fixed-effects regressions in Notebook 03.
#
# Reading the middle panel: it is actual losses divided by the losses the group would have had at its state's average loss ratio. A line that rises with risk would mean high-risk ZIPs are **under-priced relative to the state's low-risk ZIPs**; a falling or flat line means they are not.

# %%
def state_rel(col_num, col_den=None):
    if col_den is None:
        st = s.groupby("state").apply(lambda d: wmean(d[col_num], d.w))
        return s[col_num] / s["state"].map(st)
s["prem_rel"] = state_rel("premium_pp")
s["nonrenew_rel"] = state_rel("nonrenewal_rate")
s["rdec_state"] = s["risk_decile_state"]
g2 = s.dropna(subset=["rdec_state"]).groupby(["regime2", "rdec_state"]).apply(lambda d: pd.Series({
    "prem_rel": wmean(d.prem_rel, d.w),
    # actual losses / losses the group would have had at its states' average loss ratio (= 1.00 if priced like the state)
    "rel_lr": (d.loss_pp * d.w).sum() / (d.premium_pp * d.lr_state * d.w).sum(),
    "nonrenew_rel": wmean(d.nonrenew_rel, d.w), "n": len(d)})).reset_index()

fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
for ax, col, title in zip(axes, ["prem_rel", "rel_lr", "nonrenew_rel"],
        ["Premium relative to state average", "Loss ratio relative to state average", "Nonrenewal rate relative to state average"]):
    ax.axhline(1, color="#9c9c9c", lw=1, ls="--")
    for r, d in g2.groupby("regime2"):
        ax.plot(d.rdec_state, d[col], color=REGIME_COLORS[r], marker=REGIME_MARKERS[r], label=r)
        ax.annotate(f"{d[col].iloc[-1]:.2f}", (10, d[col].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5)
    ax.set_title(title); ax.set_xticks(range(1, 11)); ax.set_xlim(0.5, 11.6)
axes[0].legend(loc="upper left")
fig.supxlabel("Within-state decile of covered-peril expected loss (1 = lowest risk in the state, 10 = highest)", fontsize=10, color=style.TEXT2, y=-0.02)
fig.suptitle("Figure 2. Within states, premiums rise with risk under both regimes; nonrenewals rise only under prior approval",
             x=0, ha="left", fontsize=12.5, fontweight="bold", y=1.04)
fig.text(0, -0.09, SRC + " Each ZIP is compared with its own state's housing-unit-weighted average.", fontsize=7.5, color=style.TEXT2)
save(fig, "fig2_within_state_gradients", FIG); plt.show()
g2.round(3)

# %% [markdown]
# ## 5. Figures 3–4: where are the cross-subsidies?
#
# The mapped variable is `transfer_share_cred`: the credibility-weighted transfer as a **share of the ZIP's premium**.
#
# * **Blue** ZIPs pay more than their own (credibility-weighted) losses justify at their state's average loss ratio. These are the **subsidizers**.
# * **Red** ZIPs pay less: they are **subsidized**.
#
# Colors are capped at ±40% so a few extreme ZIPs do not wash out the scale. ZIPs without published FIO data are left white.

# %%
geo = gpd.read_parquet(CLEAN / "zcta_geometry.parquet")[["zcta", "geometry"]]
s["transfer_share_cred"] = s["transfer_pp_cred"] / s["premium_pp"]
gs = geo.merge(s[["zcta", "state", "transfer_share_cred", "transfer_pp_cred", "regime2"]], on="zcta", how="inner")
gs["geometry"] = gs.geometry.simplify(400)
states = gpd.read_file(f"zip://{ROOT/'data_raw'/'cb_2020_us_state_20m.zip'}").to_crs(5070)
conus_st = states[~states.STUSPS.isin(["AK", "HI", "PR"])]
conus = gs[~gs.state.isin(["AK", "HI"])]
norm = style.TwoSlopeNorm(vmin=-0.4, vcenter=0, vmax=0.4)

fig, ax = plt.subplots(figsize=(13, 8))
conus_st.plot(ax=ax, color="white", edgecolor="none")
conus.plot(ax=ax, column="transfer_share_cred", cmap=DIVERGING, norm=norm, linewidth=0)
pa_states = conus_st[conus_st.STUSPS.isin(s.loc[s.regime2 == "Prior approval", "state"].unique())]
conus_st.boundary.plot(ax=ax, color="#7a7a7a", linewidth=0.4)
pa_states.boundary.plot(ax=ax, color=C_PA, linewidth=1.6)
ax.set_axis_off()
sm = plt.cm.ScalarMappable(cmap=DIVERGING, norm=norm)
cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.035, pad=0.01, shrink=0.45)
cb.set_ticks([-0.4, -0.2, 0, 0.2, 0.4]); cb.set_ticklabels(["−40%\nsubsidized", "−20%", "0", "+20%", "+40%\nsubsidizer"])
cb.set_label("Premium paid above (+) / below (−) own credibility-weighted losses, % of premium")
ax.legend(handles=[Line2D([0], [0], color=C_PA, lw=2, label="Prior-approval state")], loc="lower left")
ax.set_title("Figure 3. Who pays for whom: realized within-state cross-subsidies, 2018–22", fontsize=13)
source(fig, SRC + " White = ZIP not published by FIO. Alaska and Hawaii omitted from the map, included in all analysis.")
save(fig, "fig3_map_transfer_conus", FIG); plt.show()

# %%
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
for ax, st in zip(axes.ravel(), ["FL", "CA", "TX", "LA"]):
    states[states.STUSPS == st].plot(ax=ax, color="white", edgecolor="#7a7a7a", linewidth=0.6)
    gs[gs.state == st].plot(ax=ax, column="transfer_share_cred", cmap=DIVERGING, norm=norm, linewidth=0)
    reg = s.loc[s.state == st, "regime2"].iloc[0]
    sub = s[s.state == st]
    ax.set_title(f"{st} · {reg}  (subsidized ZIPs: {(sub.transfer_pp_cred < 0).mean():.0%})", color=REGIME_COLORS[reg])
    ax.set_axis_off()
fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.03, pad=0.02, shrink=0.5,
             label="Premium paid above (+) / below (−) own losses, % of premium")
fig.suptitle("Figure 4. Cross-subsidies inside the four largest catastrophe states", x=0.1, ha="left", fontsize=13, fontweight="bold")
source(fig, SRC); save(fig, "fig4_map_transfer_states", FIG); plt.show()

# %% [markdown]
# ## 6. Figure 5: spatial clustering of cross-subsidies (Moran's I and LISA)
#
# If over- and under-payment were random noise, a ZIP's transfer would be unrelated to its neighbours'. **Global Moran's I** tests that: with $W$ a row-standardized k-nearest-neighbour weight matrix (k = 8, distances in Albers meters),
#
# $$I = \frac{n}{\sum_{ij} w_{ij}} \cdot \frac{\sum_{ij} w_{ij}(x_i-\bar x)(x_j-\bar x)}{\sum_i (x_i-\bar x)^2},$$
#
# and significance comes from 999 random permutations. **Local Moran's I (LISA)** then classifies each ZIP:
#
# * **High-High:** a subsidizer surrounded by subsidizers
# * **Low-Low:** a subsidized ZIP surrounded by subsidized ZIPs, i.e. a regional pocket of under-pricing
# * the two spatial-outlier types (High-Low, Low-High)
#
# ZIPs are labelled only if significant at p < 0.05.

# %%
from libpysal.weights import KNN
from esda.moran import Moran, Moran_Local
sp = s.dropna(subset=["x_albers", "y_albers", "transfer_share_cred"]).reset_index(drop=True)
xv = sp["transfer_share_cred"].clip(sp["transfer_share_cred"].quantile(0.01), sp["transfer_share_cred"].quantile(0.99)).to_numpy()
W = KNN.from_array(sp[["x_albers", "y_albers"]].to_numpy(), k=8); W.transform = "r"
mi = Moran(xv, W, permutations=999)
print(f"Global Moran's I = {mi.I:.3f}  (E[I] = {mi.EI:.4f}, z = {mi.z_sim:.1f}, permutation p = {mi.p_sim:.3f})")
lisa = Moran_Local(xv, W, permutations=499, seed=42)
lab = {1: "High-High (subsidizer cluster)", 2: "Low-High", 3: "Low-Low (subsidized cluster)", 4: "High-Low"}
sp["lisa"] = np.where(lisa.p_sim < 0.05, pd.Series(lisa.q).map(lab), "Not significant")
mi_by = {}
for r, d in sp.groupby("regime2"):
    Wr = KNN.from_array(d[["x_albers", "y_albers"]].to_numpy(), k=8); Wr.transform = "r"
    xr = d["transfer_share_cred"].clip(sp["transfer_share_cred"].quantile(0.01), sp["transfer_share_cred"].quantile(0.99)).to_numpy()
    mi_by[r] = Moran(xr, Wr, permutations=999).I
print("Moran's I by regime:", {k: round(v, 3) for k, v in mi_by.items()})

lisa_tab = (sp.groupby("lisa").apply(lambda d: pd.Series({
    "ZIPs": len(d), "share_PA": (d.regime2 == "Prior approval").mean(),
    "covered_elr_per1000": wmean(d.elr_covered_per1000, d.w), "median_income": wmean(d.median_income, d.w),
    "premium_pp": wmean(d.premium_pp, d.w), "pooled_lr": pooled_lr(d),
    "nonrenewal_%": 100 * wmean(d.nonrenewal_rate, d.w)})).round(3))
lisa_tab.to_csv(FIG / "table3_lisa_clusters.csv")
lisa_tab

# %%
LISA_COLORS = {"High-High (subsidizer cluster)": "#1757ac", "Low-Low (subsidized cluster)": "#b3261e",
               "Low-High": "#f4a3a3", "High-Low": "#9dc8f7", "Not significant": "#eeeeee"}
gl = geo.merge(sp[["zcta", "lisa", "state"]], on="zcta")
gl = gl[~gl.state.isin(["AK", "HI"])]; gl["geometry"] = gl.geometry.simplify(400)
fig, ax = plt.subplots(figsize=(13, 8))
conus_st.plot(ax=ax, color="white", edgecolor="none")
for k, c in LISA_COLORS.items():
    sub = gl[gl.lisa == k]
    if len(sub): sub.plot(ax=ax, color=c, linewidth=0)
conus_st.boundary.plot(ax=ax, color="#7a7a7a", linewidth=0.4); pa_states.boundary.plot(ax=ax, color=C_PA, linewidth=1.6)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=f"{k} ({(sp.lisa == k).sum():,})") for k, c in LISA_COLORS.items()]
          + [Line2D([0], [0], color=C_PA, lw=2, label="Prior-approval state")], loc="lower left", fontsize=8.5)
ax.set_axis_off()
ax.set_title(f"Figure 5. Cross-subsidies cluster geographically (Moran's I = {mi.I:.2f}, p < 0.001): LISA clusters, p < 0.05", fontsize=13)
source(fig, SRC + " k = 8 nearest-neighbour weights; 499 permutations for local tests.")
save(fig, "fig5_lisa_clusters", FIG); plt.show()

# %% [markdown]
# ## 7. Figure 6: who pays? Cross-subsidy by within-state income quintile
#
# Within each state, ZIPs are split into income quintiles. The bars show the average transfer as a share of premium, with 95% confidence intervals. Positive values mean that income group pays more than its own losses justify.

# %%
g6 = (s.dropna(subset=["income_quintile_state"]).groupby(["regime2", "income_quintile_state"])
        .apply(lambda d: wstats(d.assign(x=d.transfer_share_cred.clip(-1, 1)), "x")).reset_index())
g6b = (s.dropna(subset=["income_quintile_state"]).groupby(["regime2", "income_quintile_state"])
        .apply(lambda d: wstats(d, "elr_covered_per1000")).reset_index())
fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
wd = 0.38
for i, (r, d) in enumerate(g6.groupby("regime2")):
    x = d.income_quintile_state + (i - 0.5) * wd
    axes[0].bar(x, 100 * d["mean"], width=wd - 0.04, color=REGIME_COLORS[r], label=r)
    axes[0].errorbar(x, 100 * d["mean"], yerr=[100 * (d["mean"] - d.lo), 100 * (d.hi - d["mean"])], fmt="none", ecolor="#444", lw=1, capsize=2)
for i, (r, d) in enumerate(g6b.groupby("regime2")):
    x = d.income_quintile_state + (i - 0.5) * wd
    axes[1].bar(x, d["mean"], width=wd - 0.04, color=REGIME_COLORS[r], label=r)
    axes[1].errorbar(x, d["mean"], yerr=[d["mean"] - d.lo, d.hi - d["mean"]], fmt="none", ecolor="#444", lw=1, capsize=2)
axes[0].axhline(0, color="#7a7a7a", lw=1)
axes[0].set_title("Transfer, % of premium (+ = pays more than own losses)"); axes[0].set_ylabel("%")
axes[1].set_title("Covered-peril expected loss (\\$ per \\$1,000 building value)")
for ax in axes: ax.set_xticks(range(1, 6)); ax.set_xticklabels(["Q1\nlowest", "Q2", "Q3", "Q4", "Q5\nhighest"])
fig.supxlabel("Within-state income quintile of ZIP", fontsize=10, color=style.TEXT2, y=-0.04)
axes[0].legend(loc="best")
fig.suptitle("Figure 6. Who pays: transfers and climate risk by neighbourhood income", x=0, ha="left", fontsize=12.5, fontweight="bold", y=1.04)
fig.text(0, -0.12, SRC + " Bars: housing-unit-weighted means; whiskers: 95% CI.", fontsize=7.5, color=style.TEXT2)
save(fig, "fig6_income_incidence", FIG); plt.show()
pd.concat({"transfer_share": g6.set_index(["regime2", "income_quintile_state"])["mean"],
           "covered_elr": g6b.set_index(["regime2", "income_quintile_state"])["mean"]}, axis=1).round(4)

# %% [markdown]
# ## 8. Save ZIP-level LISA labels for later notebooks

# %%
sp[["zcta", "lisa"]].to_parquet(CLEAN / "lisa_labels.parquet", index=False)
print("saved data_clean/lisa_labels.parquet")
