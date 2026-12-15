# %% [markdown]
# # Notebook 05: Geographically weighted regression: where does price track risk?
#
# Notebook 03 estimated **one** price–risk elasticity per regime. But insurers' pricing may track risk well in some regions and poorly in others. **Geographically weighted regression (GWR)** relaxes the assumption of one global slope: it fits a separate weighted regression around every ZIP, giving nearby ZIPs more weight,
#
# $$\ln P_i = \beta_0(u_i,v_i) + \beta_1(u_i,v_i)\,\ln \text{EL}_i + \sum_k \beta_k(u_i,v_i)\,x_{ik} + \varepsilon_i,$$
#
# where $(u_i, v_i)$ are the ZIP's coordinates. The weights follow an **adaptive bi-square kernel**: each local regression uses the nearest *b* ZIPs, with weights falling smoothly to zero at the *b*-th neighbour. The bandwidth *b* is chosen by minimizing AICc (golden-section search), which trades fit against effective model complexity.
#
# The local coefficient $\beta_1(u_i,v_i)$ is a **local price–risk elasticity**, mapped across the country.
#
# **Design**
# * Two GWRs, one with log premium and one with log average paid losses (2018–22) as the outcome, so local *pricing* can be compared with local *loss* gradients.
# * All variables standardized (z-scores), as is standard in GWR, so bandwidth search behaves and local coefficients are comparable.
# * GWR cost grows with n², so we use a **state-stratified random sample of 6,000 contiguous-US ZIPs**, about 25% of each state, fixed seed. Robustness to a second draw is checked at the end.
# * Implementation: `mgwr` (Oshan, Li, Kang, Wolf & Fotheringham 2019).
#
# **Important caveat:** GWR's kernel ignores state borders, but regulation changes discretely *at* the border. GWR therefore shows the *geography* of pass-through. The regime comparison is descriptive and complements, not replaces, the fixed-effects tests in Notebook 03.

# %%
import sys, warnings, time
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mgwr.gwr import GWR
from mgwr.sel_bw import Sel_BW
import statsmodels.api as sm
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import style; style.apply()
from style import C_COMP, C_PA, REGIME_COLORS, save, source
CLEAN, FIG = ROOT / "data_clean", ROOT / "figures"
SRC = "Sources: FIO/NAIC PCMI 2018–22; FEMA NRI v1.20; ACS 2018–22; FIO/NAIC rate regimes."

df = pd.read_parquet(CLEAN / "zip_analysis.parquet")
s = df[df["clean_sample"] & ~df["state"].isin(["AK", "HI"])].copy()
s["regime2"] = np.where(s["prior_approval"] == 1, "Prior approval", "Competitive")
s["ln_prem"] = np.log(s["premium_pp"]); s["ln_loss"] = np.log(s["loss_pp"].clip(lower=1))
s["ln_elr"] = np.log(s["elr_covered_per1000"]); s["ln_hv"] = np.log(s["median_home_value"])
s["ln_inc"] = np.log(s["median_income"]); s["age"] = 2022 - s["median_year_built"]
s["ln_elr_exc"] = np.log(s["elr_excluded_per1000"])
VARS = ["ln_elr", "ln_hv", "ln_inc", "age", "ln_elr_exc"]
s = s.dropna(subset=VARS + ["ln_prem", "ln_loss", "x_albers", "y_albers"])

def draw(seed, frac=0.25, cap=6000):
    smp = s.groupby("state").sample(frac=frac, random_state=seed)
    return smp.sample(n=min(cap, len(smp)), random_state=seed).reset_index(drop=True)
g = draw(42)
print(f"GWR sample: {len(g):,} ZIPs from {g.state.nunique()} states; prior approval share {(g.regime2 == 'Prior approval').mean():.1%}")
coords = list(zip(g.x_albers / 1000, g.y_albers / 1000))   # km
def zs(a): return (a - a.mean()) / a.std()
Xz = zs(g[VARS]).to_numpy()

# %% [markdown]
# ## 1. Global OLS benchmark vs. GWR (premium model)

# %%
res = {}
for ycol in ["ln_prem", "ln_loss"]:
    yz = zs(g[ycol]).to_numpy().reshape(-1, 1)
    ols = sm.OLS(yz, sm.add_constant(Xz)).fit()
    t0 = time.time()
    bw = Sel_BW(coords, yz, Xz, kernel="bisquare", fixed=False).search(criterion="AICc")
    gw = GWR(coords, yz, Xz, bw=bw, kernel="bisquare", fixed=False).fit()
    res[ycol] = {"ols": ols, "gwr": gw, "bw": bw}
    print(f"{ycol}: bandwidth = {bw:.0f} nearest ZIPs | OLS AICc-equivalent R² = {ols.rsquared:.3f} | GWR R² = {gw.R2:.3f}, "
          f"AICc = {gw.aicc:.0f} vs OLS AIC = {ols.aic:.0f} | {time.time() - t0:.0f}s")
summ = pd.DataFrame({y: {"bandwidth (nearest ZIPs)": r["bw"], "OLS R²": r["ols"].rsquared, "GWR R²": r["gwr"].R2,
                         "OLS AIC": r["ols"].aic, "GWR AICc": r["gwr"].aicc,
                         "global elasticity (std.)": r["ols"].params[1],
                         "local elasticity: 10th pct": np.percentile(r["gwr"].params[:, 1], 10),
                         "local elasticity: median": np.median(r["gwr"].params[:, 1]),
                         "local elasticity: 90th pct": np.percentile(r["gwr"].params[:, 1], 90),
                         "share of ZIPs with significant local slope": (np.abs(r["gwr"].filter_tvals()[:, 1]) > 0).mean()}
                     for y, r in res.items()})
summ.round(3).to_csv(FIG / "table19_gwr_summary.csv"); summ.round(3)

# %% [markdown]
# Significance uses `filter_tvals()`, which applies the da Silva–Fotheringham correction for multiple testing across local regressions.
#
# ## 2. Local elasticities by regime

# %%
g["b_prem"] = res["ln_prem"]["gwr"].params[:, 1]
g["b_loss"] = res["ln_loss"]["gwr"].params[:, 1]
g["sig_prem"] = res["ln_prem"]["gwr"].filter_tvals()[:, 1] != 0
g["gap"] = g["b_prem"] - g["b_loss"]          # >0: price rises faster with risk than losses locally; <0: under-priced locally
by = g.groupby("regime2").apply(lambda d: pd.Series({
    "ZIPs": len(d), "median local premium elasticity": d.b_prem.median(), "median local loss elasticity": d.b_loss.median(),
    "median gap (premium − loss)": d.gap.median(), "share gap < 0": (d.gap < 0).mean(),
    "share sig. premium slope": d.sig_prem.mean()}))
from scipy.stats import mannwhitneyu
for c in ["b_prem", "gap"]:
    u = mannwhitneyu(g.loc[g.regime2 == "Prior approval", c], g.loc[g.regime2 == "Competitive", c])
    print(f"Mann–Whitney test, {c}: PA vs competitive p = {u.pvalue:.2e}")
by.round(3).to_csv(FIG / "table20_gwr_by_regime.csv"); by.round(3)

# %% [markdown]
# ## 3. Figure 13: maps of local price–risk elasticity and local under-pricing

# %%
states = gpd.read_file(f"zip://{ROOT/'data_raw'/'cb_2020_us_state_20m.zip'}").to_crs(5070)
conus = states[~states.STUSPS.isin(["AK", "HI", "PR"])]
pa = conus[conus.STUSPS.isin(df.loc[df.prior_approval == 1, "state"].unique())]
fig, axes = plt.subplots(1, 2, figsize=(16, 5.6))
for ax, col, cmap, ttl, vlim in [
        (axes[0], "b_prem", style.DIVERGING, "A. Local premium elasticity to covered-peril risk (standardized;\ncapped at ±0.8 for display)", 0.8),
        (axes[1], "gap", style.DIVERGING, "B. Local premium slope minus local loss slope\n(red = premiums rise less than losses = under-priced)", 0.6)]:
    conus.plot(ax=ax, color="#f7f7f7", edgecolor="#bdbdbd", linewidth=0.4)
    kw = dict(cmap=cmap, s=5, linewidth=0)
    if vlim: kw["norm"] = style.TwoSlopeNorm(vmin=-vlim, vcenter=0, vmax=vlim)
    sc = ax.scatter(g.x_albers, g.y_albers, c=g[col].clip(-vlim, vlim) if vlim else g[col], **kw)
    pa.boundary.plot(ax=ax, color=C_PA, linewidth=1.4)
    fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.04, pad=0.01, shrink=0.6)
    ax.set_title(ttl, fontsize=11); ax.set_axis_off()
axes[0].legend(handles=[Line2D([0], [0], color=C_PA, lw=2, label="Prior-approval state")], loc="lower left")
fig.suptitle(f"Figure 13. Geographically weighted regression: where premiums track climate risk (bandwidth = {res['ln_prem']['bw']:.0f} nearest ZIPs)",
             x=0.05, ha="left", fontsize=12.5, fontweight="bold")
source(fig, SRC + f" GWR, adaptive bi-square kernel, AICc bandwidth; {len(g):,} sampled ZIPs; controls: home value, income, housing age, excluded-peril risk.")
save(fig, "fig13_gwr_maps", FIG); plt.show()

# %%
fig, ax = plt.subplots(figsize=(8, 3.6))
for i, (r, d) in enumerate(g.groupby("regime2")):
    for j, (col, lab) in enumerate([("b_prem", "premium"), ("b_loss", "losses")]):
        pos = j * 3 + i
        bp = ax.boxplot(d[col], positions=[pos], widths=0.75, patch_artist=True, showfliers=False, vert=False)
        for p_ in bp["boxes"]: p_.set_facecolor(REGIME_COLORS[r]); p_.set_alpha(0.85 if lab == "premium" else 0.4)
        for m_ in bp["medians"]: m_.set_color("#191919")
ax.set_yticks([0, 1, 3, 4]); ax.set_yticklabels(["Premium · Competitive", "Premium · Prior approval", "Losses · Competitive", "Losses · Prior approval"])
ax.axvline(0, color="#9c9c9c", lw=1); ax.set_xlabel("Local elasticity w.r.t. covered-peril expected loss (standardized)")
ax.set_title("Figure 14. Distribution of local GWR elasticities by regime")
fig.text(0, -0.1, SRC + " Boxes: interquartile range; whiskers: 1.5 × IQR.", fontsize=7.5, color=style.TEXT2)
save(fig, "fig14_gwr_boxplots", FIG); plt.show()

# %% [markdown]
# ## 4. Robustness: a second random draw
#
# The bandwidth and the regime medians are re-estimated on an independent 6,000-ZIP sample (seed 7).

# %%
g2 = draw(7); c2 = list(zip(g2.x_albers / 1000, g2.y_albers / 1000)); X2 = zs(g2[VARS]).to_numpy()
y2 = zs(g2["ln_prem"]).to_numpy().reshape(-1, 1)
bw2 = Sel_BW(c2, y2, X2, kernel="bisquare", fixed=False).search(criterion="AICc")
r2 = GWR(c2, y2, X2, bw=bw2, kernel="bisquare", fixed=False).fit()
g2["b_prem"] = r2.params[:, 1]
rob = pd.DataFrame({"seed 42": g.groupby("regime2").b_prem.median(), "seed 7": g2.groupby("regime2").b_prem.median()})
rob.loc["bandwidth"] = [res["ln_prem"]["bw"], bw2]
rob.round(3).to_csv(FIG / "table21_gwr_robustness.csv"); rob.round(3)

# %%
g[["zcta", "state", "regime2", "b_prem", "b_loss", "gap", "sig_prem"]].to_parquet(CLEAN / "gwr_local_coefs.parquet", index=False)
print("saved data_clean/gwr_local_coefs.parquet")
