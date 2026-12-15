# %% [markdown]
# # Notebook 03: Within-state regressions
#
# Figure 2 suggested that, **within the same state**, premiums rise less steeply with climate risk under prior-approval regulation. This notebook tests that formally and follows its consequences.
#
# | # | Question | Outcome | Key regressor |
# |---|---|---|---|
# | H1 | Do premiums pass climate risk through less under prior approval? | log premium, log losses | log covered-peril expected loss × prior approval |
# | H2 | Are high-risk ZIPs therefore subsidized (higher loss ratios)? | credibility-weighted loss ratio | log expected loss × prior approval |
# | H3 | Which perils are under-priced? | log premium | peril-specific expected losses × prior approval |
# | H4 | When price cannot adjust, do insurers ration quantity instead? | nonrenewal rate | expected loss / under-pricing × prior approval |
# | H5 | Do insurers re-price after losses more slowly under prior approval? | annual premium change (ZIP × year panel) | last year's loss ratio × prior approval |
# | H6 | Who bears the subsidy? | transfer as % of premium | within-state income quintile × prior approval |
# | H7 | Does insurance cost spill over into mortgage credit? | HMDA denial rates | insurance's share of borrower DTI (OLS and 2SLS) |
#
# **Identification.** Every cross-sectional model includes **state fixed effects**, so it compares ZIPs *within the same state*: same insurance department, same tort law, same statewide shocks. The regime enters only through its **interaction** with ZIP-level risk: *does the within-state price-risk slope differ between prior-approval and competitive states?* Because the regime is set at the state level, standard errors are **clustered by state** (51 clusters), which is conservative. Observations are weighted by owner-occupied housing units.
#
# **Losses: raw vs. credibility-weighted.** The primary loss measure is the raw 2018–22 average paid loss per policy. That keeps the catastrophe ZIPs (Camp Fire, CZU, Woolsey, Oregon 2020, Laura/Ida), which carry roughly 30% of losses in CA, OR and LA and *are* the climate signal. The Bühlmann credibility-weighted version from Notebook 01 shrinks such ZIPs toward their state mean; that is right for ordinary noise but wrong for catastrophe signal, so it is used only as a robustness check.
#
# **Controls** (each ZIP): log median home value, log median household income, housing age, owner-occupied share, log population density, and log *excluded*-peril expected loss (flood/earthquake). The last one absorbs general "hazardousness" that a homeowners policy doesn't cover.

# %%
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import style; style.apply()
from style import C_COMP, C_PA, REGIME_COLORS, REGIME_MARKERS, save, source
CLEAN, FIG = ROOT / "data_clean", ROOT / "figures"
pd.set_option("display.width", 170); pd.set_option("display.max_columns", 40)
SRC = "Sources: FIO/NAIC PCMI 2018–22; FEMA NRI v1.20; ACS 2018–22; HMDA 2022; FIO/NAIC rate regimes."

df = pd.read_parquet(CLEAN / "zip_analysis.parquet")
s = df[df["clean_sample"]].copy()
s["PA"] = s["prior_approval"].astype(int)
s["ln_prem"] = np.log(s["premium_pp"])
s["ln_loss"] = np.log(s["loss_pp"].clip(lower=1))               # raw 5-year average paid loss per policy (PRIMARY: keeps catastrophe losses)
s["ln_loss_cred"] = np.log(s["loss_pp_cred"].clip(lower=1))     # credibility-weighted (robustness: shrinks catastrophe ZIPs toward state mean)
s["rel_lr_raw"] = (s["loss_pp"] / s["premium_pp"]) / s["lr_state"]
s["rel_lr_raw"] = s["rel_lr_raw"].clip(upper=s["rel_lr_raw"].quantile(0.995))   # winsorize the top 0.5% (Paradise-type ZIPs) for estimation stability
s["ln_elr"] = np.log(s["elr_covered_per1000"])
s["ln_elr_exc"] = np.log(s["elr_excluded_per1000"])
s["ln_hv"] = np.log(s["median_home_value"])
s["ln_inc"] = np.log(s["median_income"])
s["age"] = 2022 - s["median_year_built"].fillna(s.groupby("state")["median_year_built"].transform("median"))
s["owner_share"] = s["owner_share"].fillna(s["owner_share"].median())
s["ln_dens"] = np.log((s["population"] + 1) / (s["land_area_m2"] / 1e6 + 0.01))
s["lr_cred"] = (s["loss_pp_cred"] / s["premium_pp"]).clip(upper=3)
s["rel_lr_cred"] = s["lr_cred"] / s["lr_state_cred"]
s["transfer_share_cred"] = (s["transfer_pp_cred"] / s["premium_pp"]).clip(-1, 1)
s["nonrenew_pct"] = 100 * s["nonrenewal_rate"]
s = s.dropna(subset=["ln_prem", "ln_elr", "ln_hv", "ln_inc", "ln_dens", "ln_elr_exc"]).reset_index(drop=True)
print(f"Regression sample: {len(s):,} ZIPs, {s.state.nunique()} states (incl. DC); prior approval: {s.PA.mean():.1%} of ZIPs")

CTRL = "ln_hv + ln_inc + age + owner_share + ln_dens + ln_elr_exc"
def fit(formula, d=None, w="w", cluster="state"):
    d = (s if d is None else d).copy()
    cols = [c for c in d.columns if c in formula or c in (w, cluster)]
    d = d.dropna(subset=[c for c in cols if c in d.columns])
    kw = {"weights": d[w]} if w else {}
    mod = (smf.wls if w else smf.ols)(formula, data=d, **kw)
    return mod.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d[cluster])[0]})

def slopes(res, var="ln_elr", inter="ln_elr:PA"):
    """Slope for competitive states (b) and prior-approval states (b + interaction), with clustered SEs."""
    b, V = res.params, res.cov_params()
    comp = (b[var], np.sqrt(V.loc[var, var]))
    pa_b = b[var] + b[inter]; pa_se = np.sqrt(V.loc[var, var] + V.loc[inter, inter] + 2 * V.loc[var, inter])
    return pd.Series({"Competitive": comp[0], "Competitive_se": comp[1], "Prior approval": pa_b, "PA_se": pa_se,
                      "Difference (PA − comp)": b[inter], "diff_se": np.sqrt(V.loc[inter, inter]),
                      "diff_p": res.pvalues[inter], "N": int(res.nobs), "R2": res.rsquared})

def stars(p): return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
def regtable(models, keep, names=None):
    """Compact coefficient table: coef (se) with significance stars."""
    out = {}
    for name, r in models.items():
        col = {}
        for k in keep:
            if k in r.params:
                col[k] = f"{r.params[k]:.4f}{stars(r.pvalues[k])}"; col[k + " (se)"] = f"({r.bse[k]:.4f})"
        col["State FE"] = "Yes" if any("C(state)" in t for t in r.model.exog_names) else "No"
        col["N"] = f"{int(r.nobs):,}"; col["R²"] = f"{r.rsquared:.3f}"
        out[name] = col
    t = pd.DataFrame(out)
    order = [x for k in keep for x in (k, k + " (se)")] + ["State FE", "N", "R²"]
    return t.reindex([o for o in order if o in t.index]).fillna("")

# %% [markdown]
# ## H1. Price–risk pass-through (elasticity)
#
# $$\ln P_z = \alpha_{s} + \beta\,\ln \text{EL}_z + \delta\,(\ln \text{EL}_z \times \text{PA}_s) + X_z'\gamma + \varepsilon_z$$
#
# * $\beta$ is the elasticity of premium to covered-peril expected loss in competitive states; $\beta + \delta$ is the elasticity in prior-approval states. $\delta < 0$ means **compressed** pricing.
# * Premiums also cover non-catastrophe perils (fire, theft, water damage) and expenses, so even perfectly risk-based premiums would have $\beta < 1$. The right benchmark is therefore the same regression with **losses** on the left: how steeply do *realized claims* rise with modelled risk? Comparing the two slopes shows whether prices keep up with the loss gradient.

# %%
m1a = fit(f"ln_prem ~ ln_elr + ln_elr:PA + C(state)")
m1b = fit(f"ln_prem ~ ln_elr + ln_elr:PA + {CTRL} + C(state)")
m1c = fit(f"ln_loss ~ ln_elr + ln_elr:PA + {CTRL} + C(state)")
m1e = fit(f"ln_loss_cred ~ ln_elr + ln_elr:PA + {CTRL} + C(state)")
m1d = fit(f"ln_prem ~ ln_elr + ln_elr:PA + {CTRL} + C(state)", w=None)      # unweighted robustness
keep = ["ln_elr", "ln_elr:PA", "ln_hv", "ln_inc", "age", "owner_share", "ln_dens", "ln_elr_exc"]
t_h1 = regtable({"(1) ln premium": m1a, "(2) ln premium + controls": m1b, "(3) ln losses (raw)": m1c,
                 "(4) ln losses (credibility)": m1e, "(5) ln premium, unweighted": m1d}, keep)
t_h1.to_csv(FIG / "table4_H1_elasticity.csv"); t_h1

# %%
sl = pd.DataFrame({"Premium (controls)": slopes(m1b), "Losses (controls)": slopes(m1c), "Losses, credibility-weighted": slopes(m1e),
                   "Premium (no controls)": slopes(m1a), "Premium (unweighted)": slopes(m1d)}).T
sl.round(4).to_csv(FIG / "table5_H1_slopes_by_regime.csv")
sl.round(4)

# %% [markdown]
# **Excess premium gradient (bootstrap).** A natural summary is the ratio $\beta_{premium}/\beta_{loss}$, but in competitive states the loss slope is close to zero, so the ratio is unstable. We therefore use the **difference** $\beta_{premium} - \beta_{loss}$, the *excess premium gradient*: how much faster premiums rise with modelled risk than realized claims do. Positive = high-risk ZIPs pay increasingly more than their realized claims (a catastrophe load); negative = they pay increasingly less (under-pricing). Its uncertainty comes from a **cluster (state) bootstrap**: resample whole states with replacement within each regime 300 times, re-estimate both regressions, and take percentile intervals.

# %%
rng = np.random.default_rng(7)
states_c = s.loc[s.PA == 0, "state"].unique(); states_p = s.loc[s.PA == 1, "state"].unique()
def boot_once():
    pick = np.concatenate([rng.choice(states_c, len(states_c)), rng.choice(states_p, len(states_p))])
    d = pd.concat([s[s.state == st].assign(state=f"{st}_{i}") for i, st in enumerate(pick)], ignore_index=True)
    out = []
    for y in ["ln_prem", "ln_loss"]:
        r = smf.wls(f"{y} ~ ln_elr + ln_elr:PA + {CTRL} + C(state)", data=d, weights=d["w"]).fit()
        out += [r.params["ln_elr"], r.params["ln_elr"] + r.params["ln_elr:PA"]]
    return out
B = np.array([boot_once() for _ in range(300)])
boot = pd.DataFrame(B, columns=["prem_comp", "prem_PA", "loss_comp", "loss_PA"])
boot["excess_comp"] = boot.prem_comp - boot.loss_comp; boot["excess_PA"] = boot.prem_PA - boot.loss_PA
boot["excess_diff_PA_minus_comp"] = boot.excess_PA - boot.excess_comp
bt = boot.describe(percentiles=[0.025, 0.5, 0.975]).T[["mean", "2.5%", "50%", "97.5%"]]
print(f"Share of bootstrap draws where the excess premium gradient is smaller under prior approval: {(boot.excess_diff_PA_minus_comp < 0).mean():.1%}")
bt.round(3).to_csv(FIG / "table6_H1_passthrough_bootstrap.csv"); bt.round(3)

# %% [markdown]
# ## H2. Loss-ratio gradient: are high-risk ZIPs subsidized?
#
# If prices fully reflect risk, a ZIP's loss ratio relative to its state's should be **unrelated** to its risk. A positive slope means high-risk ZIPs generate more claims per premium dollar, so others in the state cover the gap.

# %%
m2a = fit(f"rel_lr_raw ~ ln_elr + ln_elr:PA + {CTRL} + C(state)")
m2c = fit(f"rel_lr_cred ~ ln_elr + ln_elr:PA + {CTRL} + C(state)")
m2b = fit(f"transfer_share_cred ~ ln_elr + ln_elr:PA + {CTRL} + C(state)")
t_h2 = regtable({"(1) relative loss ratio (raw)": m2a, "(2) relative loss ratio (credibility)": m2c,
                 "(3) transfer, % of premium (credibility)": m2b}, ["ln_elr", "ln_elr:PA"] + keep[2:])
t_h2.to_csv(FIG / "table7_H2_loss_ratio_gradient.csv")
display(t_h2)
pd.DataFrame({"rel. loss ratio (raw)": slopes(m2a), "rel. loss ratio (credibility)": slopes(m2c), "transfer share (credibility)": slopes(m2b)}).T.round(4)

# %% [markdown]
# ## H3. Which perils are under-priced?
#
# Covered-peril risk is split into four families: **hurricane wind**, **wildfire**, **severe convective storms** (tornado + hail + strong wind) and **winter / other** (winter weather, ice storm, lightning). Each enters as log(1 + expected loss per $1,000 × 100) so ZIPs with zero exposure to a peril stay in the sample. Each family gets its own prior-approval interaction.

# %%
s["r_hrcn"] = np.log1p(100 * s["elr_hrcn_per1000"])
s["r_wfir"] = np.log1p(100 * s["elr_wfir_per1000"])
s["r_scs"]  = np.log1p(100 * (s["elr_trnd_per1000"] + s["elr_hail_per1000"] + s["elr_swnd_per1000"]))
s["r_wint"] = np.log1p(100 * (s["elr_wntw_per1000"] + s["elr_istm_per1000"] + s["elr_ltng_per1000"]))
PER = ["r_hrcn", "r_wfir", "r_scs", "r_wint"]
f3 = " + ".join(PER + [f"{p}:PA" for p in PER])
m3p = fit(f"ln_prem ~ {f3} + {CTRL} + C(state)")
m3l = fit(f"ln_loss ~ {f3} + {CTRL} + C(state)")
NAMES = {"r_hrcn": "Hurricane wind", "r_wfir": "Wildfire", "r_scs": "Convective storm", "r_wint": "Winter/other"}
per = []
for y, r in [("Premium", m3p), ("Losses", m3l)]:
    for p in PER:
        x = slopes(r, p, f"{p}:PA"); x["peril"] = NAMES[p]; x["outcome"] = y; per.append(x)
per = pd.DataFrame(per)
per.round(4).to_csv(FIG / "table8_H3_peril_slopes.csv")
per[["outcome", "peril", "Competitive", "Competitive_se", "Prior approval", "PA_se", "Difference (PA − comp)", "diff_p"]].round(4)

# %% [markdown]
# ### Figure 7: price and loss slopes by regime

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})
ax = axes[0]
labels = ["Premium", "Losses"]
for j, (lab, key) in enumerate([("Premium", "Premium (controls)"), ("Losses", "Losses (controls)")]):
    for i, (r, se) in enumerate([("Competitive", "Competitive_se"), ("Prior approval", "PA_se")]):
        y = j + (i - 0.5) * 0.28
        ax.errorbar(sl.loc[key, r], y, xerr=1.96 * sl.loc[key, se], fmt=REGIME_MARKERS[r], color=REGIME_COLORS[r],
                    ms=8, capsize=3, lw=2, label=r if j == 0 else None)
        ax.annotate(f"{sl.loc[key, r]:.3f}", (sl.loc[key, r], y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.5)
ax.set_yticks([0, 1]); ax.set_yticklabels(labels); ax.invert_yaxis(); ax.axvline(0, color="#9c9c9c", lw=1)
ax.set_xlabel("Elasticity w.r.t. covered-peril expected loss (within state)")
ax.set_title("A. All covered perils"); ax.legend(loc="center right")
ax = axes[1]
pp = per[per.outcome == "Premium"].reset_index(drop=True)
for k, row in pp.iterrows():
    for i, (r, se) in enumerate([("Competitive", "Competitive_se"), ("Prior approval", "PA_se")]):
        y = k + (i - 0.5) * 0.28
        ax.errorbar(row[r], y, xerr=1.96 * row[se], fmt=REGIME_MARKERS[r], color=REGIME_COLORS[r], ms=8, capsize=3, lw=2)
ax.set_yticks(range(len(pp))); ax.set_yticklabels(pp.peril); ax.invert_yaxis(); ax.axvline(0, color="#9c9c9c", lw=1)
ax.set_xlabel("Premium semi-elasticity w.r.t. log(1 + 100 × peril expected loss)")
ax.set_title("B. Premium response by peril")
fig.suptitle("Figure 7. Within states, premiums rise with climate risk at similar rates in both regimes; realized losses rise faster under prior approval", x=0, ha="left", fontsize=12.5, fontweight="bold", y=1.03)
source(fig, SRC + " State FE, controls, housing-unit weights; bars = 95% CI clustered by state.")
save(fig, "fig7_elasticities_by_regime", FIG); plt.show()

# %% [markdown]
# ## H4. Quantity rationing: nonrenewals
#
# When regulators slow price increases, insurers can still manage exposure by **not renewing** policies in the riskiest areas. Two tests:
# 1. Does the nonrenewal rate rise more steeply with risk in prior-approval states?
# 2. Does it respond more to **realized under-pricing** (a high credibility-weighted relative loss ratio)?

# %%
m4a = fit(f"nonrenew_pct ~ ln_elr + ln_elr:PA + {CTRL} + C(state)")
s["underpriced"] = s["rel_lr_cred"].clip(upper=3)
m4b = fit(f"nonrenew_pct ~ underpriced + underpriced:PA + ln_elr + {CTRL} + C(state)")
t_h4 = regtable({"(1) nonrenewal %": m4a, "(2) nonrenewal %": m4b}, ["ln_elr", "ln_elr:PA", "underpriced", "underpriced:PA"])
t_h4.to_csv(FIG / "table9_H4_nonrenewal.csv"); display(t_h4)
pd.DataFrame({"risk slope": slopes(m4a), "under-pricing slope": slopes(m4b, "underpriced", "underpriced:PA")}).T.round(4)

# %% [markdown]
# **Robustness of H4: which states drive it?** Texas is already excluded, because its nonrenewals were not reported (see Notebook 01, Section 6). California is the largest prior-approval market and saw wave-like wildfire nonrenewals in 2019–2022, so the test is repeated without it (and without Washington, the other large western prior-approval wildfire state).

# %%
rob4 = {}
for lab, d_ in [("Baseline (TX excluded: not reported)", s), ("Drop CA", s[s.state != "CA"]),
                ("Drop CA and WA", s[~s.state.isin(["CA", "WA"])]), ("Unweighted", None)]:
    r = fit(f"nonrenew_pct ~ ln_elr + ln_elr:PA + {CTRL} + C(state)", d=d_ if d_ is not None else s, w=None if lab == "Unweighted" else "w")
    x = slopes(r); x.name = lab; rob4[lab] = x
rob4 = pd.DataFrame(rob4).T[["Competitive", "Prior approval", "Difference (PA − comp)", "diff_se", "diff_p", "N"]]
rob4.round(4).to_csv(FIG / "table9b_H4_nonrenewal_robustness.csv"); rob4.round(4)

# %% [markdown]
# ## H5. Re-pricing speed after losses (ZIP × year panel)
#
# $$\Delta \ln P_{zt} = \mu_z + \lambda_{s,t} + \phi\, \text{LR}_{z,t-1} + \psi\,(\text{LR}_{z,t-1} \times \text{PA}_s) + u_{zt}, \qquad t = 2019,\dots,2022$$
#
# * **ZIP fixed effects** $\mu_z$ absorb each ZIP's normal premium trend.
# * **State × year fixed effects** $\lambda_{s,t}$ absorb every statewide shock: inflation, reinsurance costs, statewide rate filings.
# * $\phi$ is therefore how much *more* a ZIP's premium rises after it has a bad loss year than other ZIPs in its state that same year. $\psi < 0$ means slower ZIP-level re-pricing under prior approval.
#
# Estimated with `linearmodels.PanelOLS`; standard errors clustered by state.

# %%
from linearmodels.panel import PanelOLS
p = pd.read_parquet(CLEAN / "zip_year_panel.parquet")
p = p[p.zcta.isin(s.zcta)].sort_values(["zcta", "year"]).copy()
p["ln_p"] = np.log(p["premium_pp"])
p["dlnp"] = p.groupby("zcta")["ln_p"].diff()
p["lr_lag"] = p.groupby("zcta")["loss_ratio"].shift(1).clip(-0.5, 3)
p["PA"] = p["prior_approval"].astype(int)
p["lr_lag_PA"] = p["lr_lag"] * p["PA"]
p["state_year"] = pd.factorize(p["state"] + "_" + p["year"].astype(str))[0]
pp_ = p.dropna(subset=["dlnp", "lr_lag"]).set_index(["zcta", "year"])
pp_ = pp_[pp_["dlnp"].abs() < 0.5]
m5 = PanelOLS(pp_["dlnp"], pp_[["lr_lag", "lr_lag_PA"]], entity_effects=True,
              other_effects=pp_[["state_year"]], weights=pp_["w"]).fit(cov_type="clustered", clusters=pp_[["state"]].astype("category").apply(lambda c: c.cat.codes))
print(m5.summary.tables[1])
phi, psi = m5.params["lr_lag"], m5.params["lr_lag_PA"]
print(f"\nA ZIP whose loss ratio was 1.0 higher last year sees premiums rise {100*phi:.2f} pp more than its state that year "
      f"in competitive states, vs {100*(phi+psi):.2f} pp under prior approval (difference p = {m5.pvalues['lr_lag_PA']:.3f}). N = {m5.nobs:,}")
pd.DataFrame({"coef": m5.params, "se": m5.std_errors, "p": m5.pvalues}).round(4).to_csv(FIG / "table10_H5_repricing_panel.csv")

# %%
# Event-style visual: within state-year, premium change by bins of last year's loss ratio
p2 = pp_.reset_index()
p2["dlnp_dm"] = p2["dlnp"] - p2.groupby("state_year")["dlnp"].transform("mean")
p2["lr_bin"] = pd.cut(p2["lr_lag"], [-0.5, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 3.0], labels=["<0.2", "0.2–0.4", "0.4–0.6", "0.6–0.8", "0.8–1.0", "1.0–1.5", ">1.5"])
p2["regime2"] = np.where(p2.PA == 1, "Prior approval", "Competitive")
g5 = p2.groupby(["regime2", "lr_bin"]).apply(lambda d: pd.Series({"m": 100 * np.average(d.dlnp_dm, weights=d.w), "n": len(d)})).reset_index()
fig, ax = plt.subplots(figsize=(8, 4))
for r, d in g5.groupby("regime2"):
    ax.plot(range(len(d)), d.m, color=REGIME_COLORS[r], marker=REGIME_MARKERS[r], label=r)
    ax.annotate(f"{d.m.iloc[-1]:+.1f} pp", (len(d) - 1, d.m.iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5)
ax.axhline(0, color="#9c9c9c", lw=1, ls="--"); ax.set_xticks(range(7)); ax.set_xticklabels(g5.lr_bin.cat.categories)
ax.set_xlabel("ZIP's paid loss ratio in the previous year"); ax.set_ylabel("Premium growth vs. state-year average (pp)")
ax.set_xlim(-0.3, 6.8); ax.legend(loc="upper left")
ax.set_title("Figure 8. ZIP premium growth after a bad loss year, relative to the state-year average")
source(fig, SRC + " ZIP-year panel 2019–22, demeaned within state-year.")
save(fig, "fig8_repricing_after_losses", FIG); plt.show()
g5.round(3)

# %% [markdown]
# ## H6. Incidence: who bears the subsidy?
#
# The transfer (as a share of premium; positive = pays more than own losses justify) is regressed on within-state income quintile dummies (Q1 = poorest, the baseline). `qk` is the gap between quintile k and Q1 in competitive states; `qk_PA` is how much larger that gap is in prior-approval states. Column (1) is the raw within-state gradient; (2) adds housing controls (home value, housing age, owner share, density, excluded-peril risk, but not income itself); (3) adds covered-peril risk, to ask whether the income gradient is *explained* by where the risk is.

# %%
s["incq"] = s["income_quintile_state"]
# Explicit dummies with Q1 as the baseline in BOTH regimes. (Writing C(incq):PA would create a PA dummy for every quintile;
# those five sum to PA, which the state fixed effects already absorb, making the model rank-deficient.)
for q in [2, 3, 4, 5]:
    s[f"q{q}"] = (s["incq"] == q).astype(float); s[f"q{q}_PA"] = s[f"q{q}"] * s["PA"]
QF = " + ".join([f"q{q}" for q in [2, 3, 4, 5]] + [f"q{q}_PA" for q in [2, 3, 4, 5]])
CTRL_NOINC = "ln_hv + age + owner_share + ln_dens + ln_elr_exc"
m6a = fit(f"transfer_share_cred ~ {QF} + C(state)", d=s.dropna(subset=["incq"]))
m6b = fit(f"transfer_share_cred ~ {QF} + {CTRL_NOINC} + C(state)", d=s.dropna(subset=["incq"]))
m6c = fit(f"transfer_share_cred ~ {QF} + ln_elr + ln_elr:PA + {CTRL_NOINC} + C(state)", d=s.dropna(subset=["incq"]))
kk = [f"q{q}" for q in [2, 3, 4, 5]] + [f"q{q}_PA" for q in [2, 3, 4, 5]]
t_h6 = regtable({"(1) no controls": m6a, "(2) + housing controls": m6b, "(3) + risk": m6c}, kk + ["ln_elr", "ln_elr:PA"])
t_h6.to_csv(FIG / "table11_H6_income_incidence.csv"); t_h6

# %% [markdown]
# ## H7. From insurance to mortgage credit (HMDA 2022)
#
# `ins_dti_points` = annual premium as a percentage of the average new borrower's gross income in the ZIP, i.e. the number of **debt-to-income percentage points** that insurance alone takes up. Since the qualified-mortgage standard and most automated underwriting cap DTI at around 43–50%, each point of insurance cost is a point of borrowing capacity lost.
#
# * **OLS:** denial-for-DTI rate on insurance DTI points, with state FE and controls for borrower income, loan size, home value and risk.
# * **2SLS:** a reverse-causality worry is that areas with weaker borrowers might also have pricier insurance. The *covered-peril* expected loss shifts premiums for reasons unrelated to borrower quality, so it serves as an instrument for insurance DTI points. Exclusion-restriction caveat: risk could affect lending directly (e.g. collateral concerns), so 2SLS is supporting evidence, not proof. Excluded-peril (flood/earthquake) risk is kept as a control to absorb general hazard effects.
#
# Sample: ZIPs with ≥20 HMDA applications, weighted by applications.

# %%
h = s[(s.hmda_reliable == 1)].dropna(subset=["ins_dti_points", "denial_dti_rate", "borrower_income_mean", "loan_amt_mean_orig"]).copy()
h["ln_binc"] = np.log(h["borrower_income_mean"]); h["ln_loan"] = np.log(h["loan_amt_mean_orig"])
h["den_dti_pct"] = 100 * h["denial_dti_rate"]; h["den_all_pct"] = 100 * h["denial_rate"]
h["den_coll_pct"] = 100 * h["denial_collateral_rate"]; h["dti43_pct"] = 100 * h["dti43_share"]
HC = "ln_binc + ln_loan + ln_hv + ln_inc + ln_elr_exc + age + owner_share + ln_dens"
m7 = {y: fit(f"{y} ~ ins_dti_points + {HC} + C(state)", d=h, w="hmda_apps")
      for y in ["den_dti_pct", "dti43_pct", "den_all_pct", "den_coll_pct"]}
t_h7 = regtable({f"OLS: {k}": v for k, v in m7.items()}, ["ins_dti_points", "ln_binc", "ln_loan"])
display(t_h7)

from linearmodels.iv import IV2SLS
hd = h.copy()
X = pd.get_dummies(hd["state"], prefix="st", drop_first=True, dtype=float)
for c in ["ln_binc", "ln_loan", "ln_hv", "ln_inc", "ln_elr_exc", "age", "owner_share", "ln_dens"]: X[c] = hd[c]
X["const"] = 1.0
iv_res = {}
for y in ["den_dti_pct", "dti43_pct", "den_all_pct"]:
    iv_res[y] = IV2SLS(hd[y], X, hd[["ins_dti_points"]], hd[["ln_elr"]], weights=hd["hmda_apps"]).fit(
        cov_type="clustered", clusters=pd.Series(pd.factorize(hd["state"])[0], index=hd.index))
fs = iv_res["den_dti_pct"].first_stage.diagnostics
print("First stage (instrument = ln covered-peril expected loss):"); print(fs.round(3))
iv_tab = pd.DataFrame({y: {"2SLS coef on ins_dti_points": f"{r.params['ins_dti_points']:.3f}{stars(r.pvalues['ins_dti_points'])}",
                           "se": f"({r.std_errors['ins_dti_points']:.3f})", "N": f"{int(r.nobs):,}"} for y, r in iv_res.items()})
t_h7.to_csv(FIG / "table12_H7_hmda_ols.csv"); iv_tab.to_csv(FIG / "table13_H7_hmda_2sls.csv")
iv_tab

# %%
# Figure 9: binned scatter, residualized on state FE and controls (Frisch–Waugh–Lovell)
def resid(y, d, w):
    r = smf.wls(f"{y} ~ {HC} + C(state)", data=d, weights=d[w]).fit(); return r.resid + np.average(d[y], weights=d[w])
h["x_r"] = resid("ins_dti_points", h, "hmda_apps"); h["y_r"] = resid("den_dti_pct", h, "hmda_apps"); h["y2_r"] = resid("dti43_pct", h, "hmda_apps")
h["bin"] = pd.qcut(h["x_r"], 20, labels=False)
bs = h.groupby("bin").apply(lambda d: pd.Series({"x": np.average(d.x_r, weights=d.hmda_apps), "y": np.average(d.y_r, weights=d.hmda_apps),
                                                 "y2": np.average(d.y2_r, weights=d.hmda_apps)}))
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, col, ttl, mres in [(axes[0], "y", "Denied for debt-to-income (% of applications)", m7["den_dti_pct"]),
                           (axes[1], "y2", "Applications with DTI ≥ 43% (%)", m7["dti43_pct"])]:
    ax.scatter(bs.x, bs[col], color=C_COMP, s=34, zorder=3)
    xx = np.linspace(bs.x.min(), bs.x.max(), 50); b = mres.params["ins_dti_points"]
    ax.plot(xx, bs[col].mean() + b * (xx - bs.x.mean()), color="#191919", lw=1.5)
    ax.set_title(ttl); ax.set_xlabel("Insurance premium as % of borrower income (residualized)")
    ax.annotate(f"slope = {b:.2f} pp per DTI point\n(clustered p = {mres.pvalues['ins_dti_points']:.3f})", (0.03, 0.95), xycoords="axes fraction", va="top", fontsize=9)
fig.suptitle("Figure 9. Where insurance eats more of borrowers' income, more mortgages hit DTI limits", x=0, ha="left", fontsize=12.5, fontweight="bold", y=1.03)
source(fig, SRC + " 20 equal-count bins after partialling out state FE and controls; applications-weighted.")
save(fig, "fig9_hmda_binscatter", FIG); plt.show()

# %% [markdown]
# ## Robustness of the headline result (H1 interaction)
#
# The key coefficient is $\delta$ (ln EL × PA) in the premium regression. It is re-estimated under alternative choices:

# %%
rob = {}
rob["Baseline"] = m1b
rob["Unweighted"] = m1d
rob["Full sample (incl. flagged ZIPs)"] = None
rob["Drop CA and FL"] = fit(f"ln_prem ~ ln_elr + ln_elr:PA + {CTRL} + C(state)", d=s[~s.state.isin(["CA", "FL"])])
rob["Drop CA, FL, LA, TX"] = fit(f"ln_prem ~ ln_elr + ln_elr:PA + {CTRL} + C(state)", d=s[~s.state.isin(["CA", "FL", "LA", "TX"])])
rob["PA vs file-and-use only"] = fit(f"ln_prem ~ ln_elr + ln_elr:PA + {CTRL} + C(state)", d=s[s.regime.isin(["prior_approval", "file_and_use"])])
rob["All-hazard risk measure"] = fit(f"ln_prem ~ ln_elr_all + ln_elr_all:PA + {CTRL} + C(state)", d=s.assign(ln_elr_all=np.log(s.elr_all_per1000)))
rob["Premium per $1,000 home value"] = fit(f"ln_ptv ~ ln_elr + ln_elr:PA + {CTRL} + C(state)", d=s.assign(ln_ptv=np.log(s.premium_to_value_per1000)))
rob["Large ZIPs only (policy decile ≥ 5)"] = fit(f"ln_prem ~ ln_elr + ln_elr:PA + {CTRL} + C(state)", d=s[s.policy_decile >= 5])
fs_ = df[df.analysis_sample].copy()
for c, f in [("PA", lambda d: d.prior_approval), ("ln_prem", lambda d: np.log(d.premium_pp)), ("ln_elr", lambda d: np.log(d.elr_covered_per1000)),
             ("ln_elr_exc", lambda d: np.log(d.elr_excluded_per1000)), ("ln_hv", lambda d: np.log(d.median_home_value)), ("ln_inc", lambda d: np.log(d.median_income)),
             ("age", lambda d: 2022 - d.median_year_built), ("ln_dens", lambda d: np.log((d.population + 1) / (d.land_area_m2 / 1e6 + 0.01)))]:
    fs_[c] = f(fs_)
rob["Full sample (incl. flagged ZIPs)"] = fit(f"ln_prem ~ ln_elr + ln_elr:PA + {CTRL} + C(state)", d=fs_.replace([np.inf, -np.inf], np.nan))
rows = []
for k, r in rob.items():
    v = "ln_elr_all" if "ln_elr_all" in r.params else "ln_elr"
    x = slopes(r, v, f"{v}:PA"); x.name = k; rows.append(x)
robt = pd.DataFrame(rows)[["Competitive", "Prior approval", "Difference (PA − comp)", "diff_se", "diff_p", "N"]]
robt.round(4).to_csv(FIG / "table14_robustness.csv"); robt.round(4)

# %% [markdown]
# ## Save key estimates for the results summary

# %%
key = {
    "elasticity_prem_comp": sl.loc["Premium (controls)", "Competitive"], "elasticity_prem_PA": sl.loc["Premium (controls)", "Prior approval"],
    "elasticity_prem_diff_p": sl.loc["Premium (controls)", "diff_p"],
    "elasticity_loss_comp": sl.loc["Losses (controls)", "Competitive"], "elasticity_loss_PA": sl.loc["Losses (controls)", "Prior approval"],
    "excess_gradient_comp": bt.loc["excess_comp", "50%"], "excess_gradient_PA": bt.loc["excess_PA", "50%"],
    "excess_gradient_diff_CI_lo": bt.loc["excess_diff_PA_minus_comp", "2.5%"], "excess_gradient_diff_CI_hi": bt.loc["excess_diff_PA_minus_comp", "97.5%"],
    "income_q5_vs_q1_comp": m6b.params["q5"], "income_q5_vs_q1_comp_p": m6b.pvalues["q5"],
    "income_q5_vs_q1_PA_extra": m6b.params["q5_PA"], "income_q5_vs_q1_PA_extra_p": m6b.pvalues["q5_PA"],
    "relLR_cred_slope_comp": slopes(m2c)["Competitive"], "relLR_cred_slope_PA": slopes(m2c)["Prior approval"],
    "relLR_slope_comp": slopes(m2a)["Competitive"], "relLR_slope_PA": slopes(m2a)["Prior approval"], "relLR_diff_p": slopes(m2a)["diff_p"],
    "nonrenew_dropCA_diff": rob4.loc["Drop CA", "Difference (PA − comp)"], "nonrenew_dropCA_p": rob4.loc["Drop CA", "diff_p"],
    "nonrenew_risk_slope_comp": slopes(m4a)["Competitive"], "nonrenew_risk_slope_PA": slopes(m4a)["Prior approval"], "nonrenew_diff_p": slopes(m4a)["diff_p"],
    "repricing_phi_comp": phi, "repricing_phi_PA": phi + psi, "repricing_diff_p": m5.pvalues["lr_lag_PA"],
    "hmda_ols_dti_denial_per_point": m7["den_dti_pct"].params["ins_dti_points"], "hmda_ols_p": m7["den_dti_pct"].pvalues["ins_dti_points"],
    "hmda_2sls_dti_denial_per_point": iv_res["den_dti_pct"].params["ins_dti_points"], "hmda_2sls_p": iv_res["den_dti_pct"].pvalues["ins_dti_points"],
}
pd.Series(key).to_csv(FIG / "key_estimates_nb03.csv"); pd.Series(key).round(4)
