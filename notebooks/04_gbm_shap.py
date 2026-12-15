# %% [markdown]
# # Notebook 04: What drives premiums vs. what drives losses? Gradient boosting + SHAP
#
# Regressions impose a functional form (log-linear, one slope per regime). Here a flexible machine-learning model learns the relationships from the data, and **SHAP** (SHapley Additive exPlanations) decomposes every prediction into additive contributions from each feature.
#
# **Design: two parallel models with identical features**
# * **Premium model:** predicts log premium per policy. This captures *what insurers charge for*.
# * **Loss model:** predicts log average paid loss per policy, 2018–22. This captures *what actually generated claims*, including the catastrophe ZIPs.
#
# If prices reflected risk, the climate features would explain premiums in proportion to how they explain losses. Comparing the two SHAP decompositions, separately for prior-approval and competitive states, gives an **ML-based pass-through measure** that does not assume log-linearity. It is a model-agnostic check on Notebook 03's H1.
#
# **Method notes**
# * LightGBM gradient-boosted trees, weighted by housing units. LightGBM handles missing values natively (e.g. the ~3% of ZIPs without a median year built).
# * **Spatial cross-validation:** folds are whole *states* (GroupKFold). Random K-fold would leak information between neighbouring ZIPs and overstate accuracy. Hyperparameters are fixed and conservative, not tuned on the test folds.
# * SHAP values come from `shap.TreeExplainer`, the exact algorithm for tree ensembles. For a ZIP, the prediction = average prediction + Σ feature SHAP values, all in log points.

# %%
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb, shap
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import style; style.apply()
from style import C_COMP, C_PA, REGIME_COLORS, REGIME_MARKERS, save, source
CLEAN, FIG = ROOT / "data_clean", ROOT / "figures"
SRC = "Sources: FIO/NAIC PCMI 2018–22; FEMA NRI v1.20; ACS 2018–22; FIO/NAIC rate regimes."

df = pd.read_parquet(CLEAN / "zip_analysis.parquet")
s = df[df["clean_sample"]].copy().reset_index(drop=True)
s["regime2"] = np.where(s["prior_approval"] == 1, "Prior approval", "Competitive")
s["ln_prem"] = np.log(s["premium_pp"]); s["ln_loss"] = np.log(s["loss_pp"].clip(lower=1))   # raw 2018-22 average paid loss (keeps catastrophe ZIPs)
s["pop_density"] = (s["population"] + 1) / (s["land_area_m2"] / 1e6 + 0.01)

FEATURES = {
    "elr_hrcn_per1000": ("Hurricane wind risk", "Climate risk (covered)"),
    "elr_wfir_per1000": ("Wildfire risk", "Climate risk (covered)"),
    "elr_trnd_per1000": ("Tornado risk", "Climate risk (covered)"),
    "elr_hail_per1000": ("Hail risk", "Climate risk (covered)"),
    "elr_swnd_per1000": ("Strong-wind risk", "Climate risk (covered)"),
    "elr_wntw_per1000": ("Winter-weather risk", "Climate risk (covered)"),
    "elr_istm_per1000": ("Ice-storm risk", "Climate risk (covered)"),
    "elr_ltng_per1000": ("Lightning risk", "Climate risk (covered)"),
    "elr_excluded_per1000": ("Flood/quake risk (excluded)", "Excluded-peril risk"),
    "median_home_value": ("Median home value", "Property & community"),
    "median_income": ("Median income", "Property & community"),
    "median_year_built": ("Median year built", "Property & community"),
    "owner_share": ("Owner-occupied share", "Property & community"),
    "pop_density": ("Population density", "Property & community"),
    "lat": ("Latitude", "Location"), "lon": ("Longitude", "Location"),
    "prior_approval": ("Prior-approval state", "Regulation"),
}
X = s[list(FEATURES)].astype(float)
names = [FEATURES[c][0] for c in X.columns]
groups_of = {FEATURES[c][0]: FEATURES[c][1] for c in X.columns}
PARAMS = dict(n_estimators=900, learning_rate=0.03, num_leaves=48, min_child_samples=40, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, random_state=0)
print(f"{len(s):,} ZIPs, {X.shape[1]} features")

# %% [markdown]
# ## 1. Spatial (leave-states-out) cross-validation

# %%
gkf = GroupKFold(n_splits=5)
cv = {}
for target in ["ln_prem", "ln_loss"]:
    y = s[target].to_numpy(); oof = np.zeros(len(s))
    for tr, te in gkf.split(X, y, groups=s["state"]):
        m = lgb.LGBMRegressor(**PARAMS).fit(X.iloc[tr], y[tr], sample_weight=s["w"].iloc[tr])
        oof[te] = m.predict(X.iloc[te])
    cv[target] = oof
import statsmodels.api as sm
rows = {}
for target in ["ln_prem", "ln_loss"]:
    Xl = sm.add_constant(np.log(X.drop(columns=["prior_approval", "lat", "lon", "median_year_built"]).clip(lower=1e-4))
                         .assign(year_built=X.median_year_built, pa=s.prior_approval, lat=s.lat, lon=s.lon))
    ok = Xl.notna().all(1)
    rows[target] = {"GBM out-of-state R² (spatial CV)": r2_score(s[target], cv[target], sample_weight=s["w"]),
                    "Linear (log) in-sample R², for reference": sm.WLS(s.loc[ok, target], Xl[ok], weights=s.loc[ok, "w"]).fit().rsquared}
cvt = pd.DataFrame(rows); cvt.round(3).to_csv(FIG / "table15_gbm_cv.csv"); cvt.round(3)

# %% [markdown]
# ## 2. Fit on all ZIPs and compute exact TreeSHAP values

# %%
models, SH = {}, {}
for target in ["ln_prem", "ln_loss"]:
    models[target] = lgb.LGBMRegressor(**PARAMS).fit(X, s[target], sample_weight=s["w"])
    ex = shap.TreeExplainer(models[target])
    SH[target] = pd.DataFrame(ex.shap_values(X), columns=names)
    chk = np.abs(SH[target].sum(1) + ex.expected_value - models[target].predict(X)).max()
    print(f"{target}: SHAP additivity check, max |error| = {chk:.2e}")

# %% [markdown]
# ## 3. Figure 10: SHAP summary for the premium model
#
# Each dot is a ZIP. Horizontal position = how much that feature moved the ZIP's predicted log premium; colour = the feature's value (red high, blue low).

# %%
shap.summary_plot(SH["ln_prem"].to_numpy(), X.rename(columns=dict(zip(X.columns, names))), show=False, max_display=14, plot_size=(9, 6))
fig = plt.gcf(); fig.axes[0].set_title("Figure 10. What drives homeowners premiums (SHAP, premium model)", loc="left", fontsize=12, fontweight="bold")
fig.axes[0].set_xlabel("SHAP value: effect on log premium (≈ % change / 100)")
source(fig, SRC + " LightGBM; exact TreeSHAP for all ZIPs.")
save(fig, "fig10_shap_summary_premium", FIG); plt.show()

# %% [markdown]
# ## 4. Importance by feature group: premiums vs. losses, by regime
#
# Mean |SHAP| summed over each feature group, computed separately for ZIPs in competitive and prior-approval states. The **climate-risk share** is the climate group's mean |SHAP| divided by the total over all groups.

# %%
rows = []
for target, lab in [("ln_prem", "Premium"), ("ln_loss", "Losses")]:
    A = SH[target].abs(); A.columns = [groups_of[c] for c in A.columns]
    A = A.T.groupby(level=0).sum().T
    for r in ["Competitive", "Prior approval"]:
        msk = (s.regime2 == r).to_numpy()
        m = A[msk].mean(); rows.append({"model": lab, "regime": r, **m.to_dict(), "climate_share": m["Climate risk (covered)"] / m.sum()})
imp = pd.DataFrame(rows)
imp.round(4).to_csv(FIG / "table16_shap_group_importance.csv"); imp.round(4)

# %% [markdown]
# ## 5. SHAP pass-through: climate-driven premium vs. climate-driven losses
#
# For each ZIP, the climate SHAP total, $\phi^{clim}_z = \sum_{k \in \text{covered perils}} \phi_{z,k}$, is the part of its prediction attributable to covered climate risk, in log points.
#
# * In the **loss** model, $\phi^{clim,L}_z$ says how much higher (log) claims are because of the ZIP's climate exposure.
# * In the **premium** model, $\phi^{clim,P}_z$ says how much higher (log) premiums are for the same reason.
#
# Regressing $\phi^{clim,P}$ on $\phi^{clim,L}$, separately by regime, gives a model-agnostic **pass-through slope**. The confidence intervals come from a state-cluster bootstrap.

# %%
clim = [FEATURES[c][0] for c in FEATURES if FEATURES[c][1] == "Climate risk (covered)"]
s["phiP"] = SH["ln_prem"][clim].sum(1).to_numpy(); s["phiL"] = SH["ln_loss"][clim].sum(1).to_numpy()
def wslope(d):
    w = d.w.to_numpy(); x = d.phiL.to_numpy(); y = d.phiP.to_numpy()
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    return np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2)
rng = np.random.default_rng(3); res = []
for r, d in s.groupby("regime2"):
    sts = d.state.unique(); by = {x: d[d.state == x] for x in sts}; bs = []
    for _ in range(500):
        pick = rng.choice(sts, len(sts)); bs.append(wslope(pd.concat([by[x] for x in pick])))
    res.append({"regime": r, "slope": wslope(d), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5), "ZIPs": len(d)})
pt = pd.DataFrame(res); pt.round(3).to_csv(FIG / "table17_shap_passthrough.csv"); pt.round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axes[0]
for r, d in s.groupby("regime2"):
    d = d.assign(b=pd.qcut(d.phiL, 20, labels=False, duplicates="drop"))
    b = d.groupby("b").apply(lambda g: pd.Series({"x": np.average(g.phiL, weights=g.w), "y": np.average(g.phiP, weights=g.w)}))
    ax.scatter(b.x, b.y, color=REGIME_COLORS[r], marker=REGIME_MARKERS[r], s=30, label=r, zorder=3)
    sl_ = pt.set_index("regime").loc[r, "slope"]
    xx = np.linspace(b.x.min(), b.x.max(), 20); ax.plot(xx, b.y.mean() + sl_ * (xx - b.x.mean()), color=REGIME_COLORS[r], lw=1.5)
    ax.annotate(f"slope {sl_:.2f}", (xx[-1], b.y.mean() + sl_ * (xx[-1] - b.x.mean())), xytext=(5, 0), textcoords="offset points", fontsize=8.5, va="center")
ax.axhline(0, color="#bdbdbd", lw=0.8); ax.axvline(0, color="#bdbdbd", lw=0.8)
ax.set_xlabel("Climate contribution to log losses (SHAP, loss model)"); ax.set_ylabel("Climate contribution to log premium\n(SHAP, premium model)")
ax.set_title("A. How much of climate-driven loss shows up in price"); ax.legend(loc="upper left")
ax = axes[1]
for i, row in pt.iterrows():
    ax.errorbar(row.slope, i, xerr=[[row.slope - row.lo], [row.hi - row.slope]], fmt=REGIME_MARKERS[row.regime], color=REGIME_COLORS[row.regime], ms=9, capsize=4, lw=2)
    ax.annotate(f"{row.slope:.2f} [{row.lo:.2f}, {row.hi:.2f}]", (row.slope, i), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9)
ax.set_yticks([0, 1]); ax.set_yticklabels(pt.regime); ax.set_ylim(-0.6, 1.6); ax.set_xlabel("SHAP pass-through slope (95% state-bootstrap CI)")
ax.set_title("B. Pass-through by regime")
fig.suptitle("Figure 11. Machine-learning check: how much climate-driven loss is priced, by regime",
             x=0, ha="left", fontsize=12.5, fontweight="bold", y=1.03)
source(fig, SRC + " 20 equal-count bins per regime; LightGBM + TreeSHAP.")
save(fig, "fig11_shap_passthrough", FIG); plt.show()

# %% [markdown]
# ## 6. Figure 12: SHAP dependence for the two largest catastrophe perils
#
# How does predicted premium (and loss) respond as hurricane-wind and wildfire risk rise? Points are binned by risk level, separately by regime. A flatter **premium** curve than **loss** curve means that peril's risk is not fully priced.

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, (feat, lab) in zip(axes, [("elr_hrcn_per1000", "Hurricane wind risk"), ("elr_wfir_per1000", "Wildfire risk")]):
    for r, d in s.assign(sp=SH["ln_prem"][lab].to_numpy(), sl=SH["ln_loss"][lab].to_numpy()).groupby("regime2"):
        d = d[d[feat] > 0.001]
        d = d.assign(b=pd.qcut(np.log(d[feat]), 12, labels=False, duplicates="drop"))
        b = d.groupby("b").apply(lambda g: pd.Series({"x": np.average(g[feat], weights=g.w), "p": np.average(g.sp, weights=g.w), "l": np.average(g.sl, weights=g.w)}))
        ax.plot(b.x, b.p, color=REGIME_COLORS[r], marker=REGIME_MARKERS[r], label=f"{r}: premium")
        ax.plot(b.x, b.l, color=REGIME_COLORS[r], ls=":", lw=1.8, label=f"{r}: losses")
    ax.set_xscale("log"); ax.set_xlabel(f"{lab}: expected loss per $1,000 of building value (log scale)")
    ax.set_ylabel("SHAP contribution (log points)"); ax.set_title(lab)
axes[0].legend(fontsize=8.5, loc="upper left")
fig.suptitle("Figure 12. How premiums and losses respond to hurricane and wildfire risk", x=0, ha="left", fontsize=12.5, fontweight="bold", y=1.03)
source(fig, SRC + " Solid = premium model, dotted = loss model; bins are equal-count within regime, ZIPs with non-trivial exposure.")
save(fig, "fig12_shap_dependence_hurricane_wildfire", FIG); plt.show()

# %% [markdown]
# ## 7. ML risk-based benchmark premium and an alternative subsidy measure
#
# A third use of the loss model: its **out-of-state** prediction of losses (from Section 1, so no ZIP's own claims enter its own prediction) is a forward-looking, risk-based expected loss. Converting it to a premium at the state's average loss ratio gives an "actuarially consistent" benchmark price. The gap between actual and benchmark premium is a second, **model-based cross-subsidy measure** that is not driven by any single ZIP's lucky or unlucky years. Its agreement with the realized measure is reported.

# %%
s["loss_hat"] = np.exp(cv["ln_loss"])
lr_state_hat = s.groupby("state").apply(lambda d: (d.loss_hat * d.w).sum() / (d.premium_pp * d.w).sum())
s["bench_prem"] = s["loss_hat"] / s["state"].map(lr_state_hat)
s["transfer_ml_share"] = (s["premium_pp"] - s["bench_prem"]) / s["premium_pp"]
s["transfer_cred_share"] = s["transfer_pp_cred"] / s["premium_pp"]
print(f"Spearman correlation, ML vs credibility transfer: {s[['transfer_ml_share', 'transfer_cred_share']].corr('spearman').iloc[0, 1]:.3f}")
s["rdec"] = s["risk_decile_state"]
tm = s.dropna(subset=["rdec"]).groupby(["regime2", "rdec"]).apply(lambda d: np.average(d.transfer_ml_share.clip(-1, 1), weights=d.w)).unstack(0)
tm.round(3).to_csv(FIG / "table18_ml_transfer_by_risk_decile.csv"); display(tm.round(3))
s[["zcta", "transfer_ml_share", "bench_prem", "phiP", "phiL"]].to_parquet(CLEAN / "ml_outputs.parquet", index=False)
