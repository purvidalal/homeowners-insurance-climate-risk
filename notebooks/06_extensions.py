# %% [markdown]
# # Notebook 06: Extensions — FIO reconciliation, border pairs, loss-shock event study, robustness
#
# This notebook adds four checks to the main analysis.
#
# 1. **FIO reconciliation.** Rebuild FIO's risk quintiles (its nine HO perils, NRI expected building loss / total
#    building value, equal-count ZIP quintiles) and change one construction choice at a time, ending at this paper's
#    owner-unit-weighted pooled loss ratio. A state-cluster bootstrap (400 draws) gives each step an interval.
# 2. **Where the excess sits.** Loss-ratio gap by ZIP size, and loss ratios in the riskiest fifth by dominant peril.
# 3. **Border pairs.** ZIPs within 25/50/100 km of a border between a prior-approval and a competitive state,
#    state-pair fixed effects, standard errors clustered by pair.
# 4. **Event study.** Local projections of premium and nonrenewal changes after a ZIP's large-loss year (LR > 1),
#    with state-by-year fixed effects, by regime.
# 5. **Robustness.** Slope differences without catastrophe ZIPs, California, Washington; nonrenewals without 2020;
#    premium slopes by year; peril-specific differences with and without California; HMDA per $1,000 of premium.

# %%
import warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
RAW, CLEAN, FIG = ROOT / "data_raw", ROOT / "data_clean", ROOT / "figures"
FIG.mkdir(exist_ok=True)
C_COMP, C_PA = "#257de0", "#f47230"

z = pd.read_parquet(CLEAN / "zip_analysis.parquet")
pn = pd.read_parquet(CLEAN / "zip_year_panel.parquet")

# %% [markdown]
# ## 1. Rebuild FIO's risk measure from the tract file

# %%
hdr = pd.read_csv(RAW / "NRI_Table_CensusTracts_v1_20.csv", nrows=0).columns
haz = [c for c in hdr if c.endswith("_EALB")]
nri = pd.read_csv(RAW / "NRI_Table_CensusTracts_v1_20.csv", usecols=["TRACTFIPS", "BUILDVALUE", *haz], dtype={"TRACTFIPS": str})
nri["TRACTFIPS"] = nri.TRACTFIPS.str.zfill(11); nri[haz] = nri[haz].fillna(0)
rel = pd.read_csv(RAW / "tab20_zcta520_tract20_natl.txt", sep="|", dtype=str,
                  usecols=["GEOID_ZCTA5_20", "GEOID_TRACT_20", "AREALAND_TRACT_20", "AREALAND_PART"]
                  ).dropna(subset=["GEOID_ZCTA5_20", "GEOID_TRACT_20"])
rel[["AREALAND_TRACT_20", "AREALAND_PART"]] = rel[["AREALAND_TRACT_20", "AREALAND_PART"]].astype(float)
n = rel.groupby("GEOID_TRACT_20").GEOID_ZCTA5_20.transform("size")
rel["w"] = np.where(rel.AREALAND_TRACT_20 > 0, rel.AREALAND_PART / rel.AREALAND_TRACT_20, 1 / n)
rel = rel.rename(columns={"GEOID_ZCTA5_20": "zcta", "GEOID_TRACT_20": "tract"})
m = rel.merge(nri, left_on="tract", right_on="TRACTFIPS", how="left")
un = m.TRACTFIPS.isna()   # Connecticut planning-region tracts: match on state + 6-digit tract code (as in Notebook 01)
ct = nri[nri.TRACTFIPS.str[:2] == "09"].assign(key=lambda d: "09" + d.TRACTFIPS.str[-6:])
ct = ct[~ct.key.duplicated(keep=False)]
fix = rel.loc[un.values].assign(key=lambda d: d.tract.str[:2] + d.tract.str[-6:]).merge(ct.drop(columns="TRACTFIPS"), on="key").drop(columns="key")
m = pd.concat([m[~un], fix]).dropna(subset=["BUILDVALUE"])
cols = haz + ["BUILDVALUE"]; m[cols] = m[cols].mul(m.w, axis=0)
nz = m.groupby("zcta")[cols].sum(); bv = nz.BUILDVALUE.where(nz.BUILDVALUE > 0)
FIO9 = ["HRCN", "TRND", "SWND", "HAIL", "WFIR", "WNTW", "LTNG", "HWAV", "CWAV"]   # FIO report, Section IV.A
MINE = ["HRCN", "TRND", "SWND", "HAIL", "WFIR", "WNTW", "ISTM", "LTNG"]           # this paper
nz["r_fio9"] = nz[[h + "_EALB" for h in FIO9]].sum(axis=1) / bv
nz["r_mine"] = nz[[h + "_EALB" for h in MINE]].sum(axis=1) / bv
z = z.merge(nz[["r_fio9", "r_mine"]], left_on="zcta", right_index=True, how="left")
z["lr_zipavg"] = z.zcta.map(pn.groupby("zcta").loss_ratio.mean())   # FIO-style: average of annual ZIP loss ratios

# %% [markdown]
# ## 2. Bridge table: FIO's headline to the policy-weighted estimate

# %%
def gap(d, col, wt, lossc="loss_pp", lrc="lr_zipavg"):
    q = pd.qcut(d[col].rank(method="first"), 5, labels=False)
    if wt == "zip":
        prem = d.groupby(q).premium_pp.mean(); lr = d.groupby(q)[lrc].mean()
    else:
        ww = d.policy_decile.astype(float) if wt == "decile" else d.w
        prem = (d.premium_pp * ww).groupby(q).sum() / ww.groupby(q).sum()
        lr = (d[lossc] * ww).groupby(q).sum() / (d.premium_pp * ww).groupby(q).sum()
    return 100 * (prem[4] / prem[0] - 1), 100 * (lr[4] / lr[0] - 1)

allz = z[z.r_fio9.notna()].copy()
cl = allz[allz.clean_sample].copy(); cl["lr_zipavg_cred"] = cl.loss_pp_cred / cl.premium_pp
spec = [("Rebuilt FIO measure (NRI v1.20, FIO's 9 perils), all ZIPs, ZIP average", allz, "r_fio9", "zip", "loss_pp", "lr_zipavg"),
        ("  + cleaned sample", cl, "r_fio9", "zip", "loss_pp", "lr_zipavg"),
        ("  + this paper's 8 perils (adds ice storm, drops heat/cold)", cl, "r_mine", "zip", "loss_pp", "lr_zipavg"),
        ("  + weight ZIPs by FIO policy-count decile", cl, "r_mine", "decile", "loss_pp", "lr_zipavg"),
        ("  + weight by owner-occupied units, pooled losses/premiums", cl, "r_mine", "owner", "loss_pp", "lr_zipavg"),
        ("  + credibility-weighted losses (Bühlmann)", cl, "r_mine", "owner", "loss_pp_cred", "lr_zipavg"),
        ("ZIP average but credibility-weighted losses", cl, "r_mine", "zip", "loss_pp_cred", "lr_zipavg_cred"),
        ("Owner-weighted, excluding catastrophe ZIPs (LR>5)", cl[~cl.cat_zip], "r_mine", "owner", "loss_pp", "lr_zipavg"),
        ("ZIP average, excluding catastrophe ZIPs (LR>5)", cl[~cl.cat_zip], "r_mine", "zip", "loss_pp", "lr_zipavg")]
rng = np.random.default_rng(42)
rows = [("FIO report (published, NRI March 2023)", 81.7, 18.3, "published")]
for lab, d, col, wt, lc, lrc in spec:
    pg, lg = gap(d, col, wt, lc, lrc)
    by_state = {s: g for s, g in d.groupby("state")}
    st = list(by_state)
    bs = [gap(pd.concat([by_state[s] for s in rng.choice(st, len(st))], ignore_index=True), col, wt, lc, lrc)[1] for _ in range(400)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    rows.append((lab, round(pg, 1), round(lg, 1), f"[{lo:.1f}, {hi:.1f}]"))
bridge = pd.DataFrame(rows, columns=["step", "premium gap top vs bottom quintile %", "loss-ratio gap %", "95% CI loss-ratio gap (state bootstrap)"])
bridge.to_csv(FIG / "table22_fio_bridge.csv", index=False)
print(bridge.to_string())
print("Spearman(policy decile, owner units):", round(cl[["policy_decile", "owner_units"]].corr("spearman").iloc[0, 1], 3))

# %% [markdown]
# ## 3. Where the excess sits: ZIP size and dominant peril

# %%
s = cl.copy()
s["q"] = pd.qcut(s.elr_covered_per1000.rank(method="first"), 5, labels=False) + 1
s["size"] = pd.qcut(s.owner_units.rank(method="first"), 3, labels=["small", "medium", "large"])
lr_w = lambda d: (d.loss_pp * d.w).sum() / (d.premium_pp * d.w).sum()
rng = np.random.default_rng(1); out = []
for sz, d in s.groupby("size"):
    def gaps(dd):
        a = dd.groupby("q").lr_zipavg.mean(); b = dd.groupby("q").apply(lr_w)
        return 100 * (a[5] / a[1] - 1), 100 * (b[5] / b[1] - 1)
    ga, gb = gaps(d); by_state = {k: g for k, g in d.groupby("state")}; st = list(by_state)
    bs = np.array([gaps(pd.concat([by_state[k] for k in rng.choice(st, len(st))])) for _ in range(300)])
    out.append(dict(size=sz, ZIPs=len(d), gap_zipavg=ga, ci_zipavg=np.percentile(bs[:, 0], [2.5, 97.5]).round(1).tolist(),
                    gap_exposure=gb, ci_exposure=np.percentile(bs[:, 1], [2.5, 97.5]).round(1).tolist()))
pd.DataFrame(out).to_csv(FIG / "table30_gap_by_zip_size.csv", index=False); print(pd.DataFrame(out).round(1))

s["scs"] = s[["elr_trnd_per1000", "elr_swnd_per1000", "elr_hail_per1000", "elr_ltng_per1000"]].sum(axis=1)
s["hur"], s["wf"] = s.elr_hrcn_per1000, s.elr_wfir_per1000
s["win"] = s[["elr_wntw_per1000", "elr_istm_per1000"]].sum(axis=1)
s["dominant"] = s[["hur", "scs", "wf", "win"]].idxmax(axis=1).map({"hur": "Hurricane", "scs": "Severe convective storm", "wf": "Wildfire", "win": "Winter/ice"})
top = s[s.q == 5].groupby("dominant").apply(lambda d: pd.Series({"ZIPs": len(d), "owner_units_m": d.w.sum() / 1e6,
        "premium": np.average(d.premium_pp, weights=d.w), "LR_exposure_wtd": lr_w(d),
        "LR_cred_wtd": (d.loss_pp_cred * d.w).sum() / (d.premium_pp * d.w).sum(), "share_PA": np.average(d.prior_approval, weights=d.w)}))
top.round(4).to_csv(FIG / "table28_top_quintile_by_peril.csv"); print(top.round(3))
print("Bottom quintile home-weighted LR:", round(lr_w(s[s.q == 1]), 3))

# %% [markdown]
# ## 4. Shared regression setup

# %%
r = cl.copy(); r["PA"] = r.prior_approval.astype(int)
r["ln_prem"] = np.log(r.premium_pp); r["ln_loss"] = np.log(r.loss_pp.clip(lower=1)); r["ln_loss_cred"] = np.log(r.loss_pp_cred.clip(lower=1))
r["ln_elr"] = np.log(r.elr_covered_per1000); r["ln_elr_exc"] = np.log(r.elr_excluded_per1000)
r["ln_hv"] = np.log(r.median_home_value); r["ln_inc"] = np.log(r.median_income)
r["age"] = 2022 - r.median_year_built.fillna(r.groupby("state").median_year_built.transform("median"))
r["owner_share"] = r.owner_share.fillna(r.owner_share.median())
r["ln_dens"] = np.log((r.population + 1) / (r.land_area_m2 / 1e6 + 0.01))
r["nonrenew_pct"] = 100 * r.nonrenewal_rate
r["nonrenew_ex20"] = 100 * r.zcta.map(pn[pn.year != 2020].groupby("zcta").nonrenewal_rate.mean())
r.loc[r.state == "TX", ["nonrenew_pct", "nonrenew_ex20"]] = np.nan          # Texas did not report nonrenewals
r = r.replace([np.inf, -np.inf], np.nan).dropna(subset=["ln_prem", "ln_elr", "ln_hv", "ln_inc", "ln_dens", "ln_elr_exc"]).reset_index(drop=True)
CTRL = "ln_hv + ln_inc + age + owner_share + ln_dens + ln_elr_exc"

def fit(f, d, w="w", cl_col="state"):
    d = d.dropna(subset=[c for c in d.columns if c in f or c == w])
    return smf.wls(f, data=d, weights=d[w]).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d[cl_col])[0]})
def sl(res):
    b = res.params; return dict(comp=b["ln_elr"], PA=b["ln_elr"] + b["ln_elr:PA"], diff=b["ln_elr:PA"], p=res.pvalues["ln_elr:PA"], N=int(res.nobs))

# %% [markdown]
# ## 5. Robustness of the regime differences

# %%
rows = []
for lab, d in [("all", r), ("drop catastrophe ZIPs", r[~r.cat_zip]), ("drop CA", r[r.state != "CA"]), ("drop CA, WA", r[~r.state.isin(["CA", "WA"])])]:
    for y in ["ln_prem", "ln_loss", "ln_loss_cred", "nonrenew_pct", "nonrenew_ex20"]:
        rows.append(dict(sample=lab, outcome=y, **sl(fit(f"{y} ~ ln_elr + ln_elr:PA + {CTRL} + C(state)", d))))
rb = pd.DataFrame(rows); rb.round(4).to_csv(FIG / "table25_slope_robustness.csv", index=False); print(rb.round(4).to_string())

p = pn.drop(columns=["w", "elr_covered_per1000"]).merge(r[["zcta", "w", "ln_elr", "PA", "ln_hv", "ln_inc", "age", "owner_share", "ln_dens", "ln_elr_exc"]], on="zcta")
p["ln_prem_t"] = np.log(p.premium_pp.where(p.premium_pp > 0))
yr = pd.DataFrame([dict(year=t, **sl(fit(f"ln_prem_t ~ ln_elr + ln_elr:PA + {CTRL} + C(state)", p[p.year == t]))) for t in range(2018, 2023)])
yr.round(4).to_csv(FIG / "table26_passthrough_by_year.csv", index=False); print(yr.round(4))

# peril-specific differences, with and without California
for c, k in [("elr_wfir_per1000", "wf"), ("elr_hrcn_per1000", "hu")]: r["ln_" + k] = np.log(r[c].clip(lower=1e-4))
r["ln_scs"] = np.log(r[["elr_trnd_per1000", "elr_swnd_per1000", "elr_hail_per1000", "elr_ltng_per1000"]].sum(axis=1).clip(lower=1e-4))
rows = []
west = ["CA", "OR", "NV", "AZ", "ID", "MT", "CO", "UT", "NM"]
for lab, d in [("all", r), ("drop CA", r[r.state != "CA"]), ("CA vs western competitive states", r[r.state.isin(west)])]:
    for y in ["ln_prem", "ln_loss", "nonrenew_pct"]:
        res = fit(f"{y} ~ ln_wf + ln_wf:PA + ln_hu + ln_hu:PA + ln_scs + ln_scs:PA + ln_hv + ln_inc + ln_elr_exc + C(state)", d)
        for k in ["wf", "hu", "scs"]:
            rows.append(dict(sample=lab, outcome=y, peril=k, comp=res.params[f"ln_{k}"], diff=res.params[f"ln_{k}:PA"], p=res.pvalues[f"ln_{k}:PA"], N=int(res.nobs)))
pd.DataFrame(rows).round(4).to_csv(FIG / "table29_peril_PA_CA.csv", index=False); print(pd.DataFrame(rows).round(4).to_string())

# %% [markdown]
# ## 6. Border pairs

# %%
import geopandas as gpd
st = gpd.read_file("zip://" + str(RAW / "cb_2020_us_state_20m.zip")).to_crs(5070)
pa = z.groupby("state").prior_approval.first()
st = st[st.STUSPS.isin(pa.index) & ~st.STUSPS.isin(["AK", "HI"])].copy(); st["PA"] = st.STUSPS.map(pa).astype(int)
S = st.set_index("STUSPS"); segs = []
for a in S.index:
    for b in S.index:
        if a < b and S.loc[a, "PA"] != S.loc[b, "PA"]:
            inter = S.loc[a, "geometry"].boundary.intersection(S.loc[b, "geometry"].boundary)
            if not inter.is_empty and inter.length > 1000: segs.append((a, b, inter))
pts = gpd.GeoDataFrame(z[["zcta", "state"]], geometry=gpd.points_from_xy(z.x_albers, z.y_albers), crs=5070)
dist = pd.concat([pd.DataFrame({"zcta": pts[pts.state == own].zcta, "pair": f"{a}-{b}", "dist_km": pts[pts.state == own].distance(g) / 1000})
                  for a, b, g in segs for own in (a, b)]).sort_values("dist_km").drop_duplicates("zcta")
print(len(segs), "opposite-regime borders")
bd = r.merge(dist, on="zcta", how="left"); bd["lr_c"] = bd.lr_pooled.clip(upper=3)
BC = "ln_hv + ln_inc + ln_elr_exc + median_year_built"
rows = []
for km in [25, 50, 100]:
    d = bd[bd.dist_km < km].dropna(subset=["median_year_built"])
    for y, lab in [("ln_prem", "log premium"), ("ln_loss", "log paid loss"), ("ln_loss_cred", "log credibility loss"), ("lr_c", "pooled loss ratio (capped 3)"), ("nonrenew_pct", "nonrenewal %")]:
        m1 = fit(f"{y} ~ PA + ln_elr + {BC} + C(pair)", d, cl_col="pair"); m2 = fit(f"{y} ~ PA + ln_elr + ln_elr:PA + {BC} + C(pair)", d, cl_col="pair")
        rows.append(dict(band_km=km, outcome=lab, N=int(m1.nobs), PA_level=m1.params["PA"], p_level=m1.pvalues["PA"],
                         slope_comp=m2.params["ln_elr"], slope_PA=m2.params["ln_elr"] + m2.params["ln_elr:PA"], slope_diff=m2.params["ln_elr:PA"], p_slope_diff=m2.pvalues["ln_elr:PA"]))
pd.DataFrame(rows).round(4).to_csv(FIG / "table24_border_pairs.csv", index=False); print(pd.DataFrame(rows).round(3).to_string())

# %% [markdown]
# ## 7. Event study: response to a large-loss year

# %%
ev = pn.drop(columns=["w", "elr_covered_per1000"]).merge(cl[["zcta", "w", "elr_covered_per1000"]], on="zcta").sort_values(["zcta", "year"])
ev["lnp"] = np.log(ev.premium_pp.where(ev.premium_pp > 0)); ev["nr"] = 100 * ev.nonrenewal_rate; ev.loc[ev.state == "TX", "nr"] = np.nan
ev["shock"] = (ev.loss_ratio > 1).astype(int); ev["PA"] = ev.prior_approval.astype(int)
ev["ln_elr"] = np.log(ev.elr_covered_per1000.clip(lower=1e-3)); g = ev.groupby("zcta")
H = {"pre": -2, "h0": 0, "h1": 1, "h2": 2}
for k, h in H.items():
    for v in ["lnp", "nr"]:
        ev[f"{v}_{k}"] = (g[v].shift(1) - g[v].shift(2)) if h == -2 else (g[v].shift(-h) - g[v].shift(1))
ev["st_yr"] = ev.state + "_" + ev.year.astype(str)
res = []
for v, lab in [("lnp", "log premium"), ("nr", "nonrenewal (pp)")]:
    for k, h in H.items():
        d = ev.dropna(subset=[f"{v}_{k}", "ln_elr", "state"])
        mm = smf.wls(f"{v}_{k} ~ shock + shock:PA + ln_elr + C(st_yr)", data=d, weights=d.w).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.state)[0]})
        b, c, V = mm.params["shock"], mm.params["shock:PA"], mm.cov_params()
        res.append(dict(outcome=lab, horizon=h, competitive=b, se_comp=mm.bse["shock"], p_comp=mm.pvalues["shock"], prior_approval=b + c,
                        se_PA=np.sqrt(V.loc["shock", "shock"] + V.loc["shock:PA", "shock:PA"] + 2 * V.loc["shock", "shock:PA"]),
                        diff=c, p_diff=mm.pvalues["shock:PA"], N=int(mm.nobs), shocks=int(d.shock.sum())))
es = pd.DataFrame(res); es.round(4).to_csv(FIG / "table23_event_study.csv", index=False); print(es.round(4).to_string())

# %% [markdown]
# ## 8. HMDA effects per $1,000 of annual premium (comparable to Meisenzahl et al. 2026)

# %%
from linearmodels.iv import IV2SLS
h = r[r.hmda_reliable == 1].dropna(subset=["denial_dti_rate", "borrower_income_mean", "loan_amt_mean_orig"]).copy()
h["ln_binc"] = np.log(h.borrower_income_mean); h["ln_loan"] = np.log(h.loan_amt_mean_orig); h["prem_k"] = h.premium_pp / 1000
for c, v in [("den_all", "denial_rate"), ("den_dti", "denial_dti_rate"), ("den_coll", "denial_collateral_rate"), ("dti43", "dti43_share")]: h[c] = 100 * h[v]
HC = "ln_binc + ln_loan + ln_hv + ln_inc + ln_elr_exc + age + owner_share + ln_dens"
X = pd.get_dummies(h.state, prefix="st", drop_first=True, dtype=float)
for c in HC.split(" + "): X[c] = h[c]
X["const"] = 1.0
hm = []
for y in ["den_all", "den_dti", "den_coll", "dti43"]:
    o = fit(f"{y} ~ prem_k + {HC} + C(state)", h, w="hmda_apps")
    iv = IV2SLS(h[y], X, h[["prem_k"]], h[["ln_elr"]], weights=h.hmda_apps).fit(cov_type="clustered", clusters=pd.Series(pd.factorize(h.state)[0], index=h.index))
    hm.append(dict(outcome=y, ols=o.params["prem_k"], ols_se=o.bse["prem_k"], ols_p=o.pvalues["prem_k"], iv=iv.params["prem_k"], iv_se=iv.std_errors["prem_k"],
                   iv_p=iv.pvalues["prem_k"], firstF=iv.first_stage.diagnostics["f.stat"].iloc[0], N=int(o.nobs), mean=np.average(h[y], weights=h.hmda_apps)))
pd.DataFrame(hm).round(4).to_csv(FIG / "table27_hmda_per1000.csv", index=False); print(pd.DataFrame(hm).round(3).to_string())

# %% [markdown]
# ## 9. Figures 15 and 16

# %%
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight", "legend.frameon": False})
lab = ["FIO report (published)", "Rebuilt FIO measure, ZIP average", "+ cleaned sample", "+ this paper's 8 perils", "+ weight by policy-count decile",
       "+ weight by owner-occupied units", "+ credibility-weighted losses", "ZIP average, credibility losses", "Policy-weighted, no catastrophe ZIPs", "ZIP average, no catastrophe ZIPs"]
v = bridge["loss-ratio gap %"].values
ci = [None] + [tuple(float(x) for x in t.strip("[]").split(",")) for t in bridge.iloc[1:, 3]]
fig, ax = plt.subplots(figsize=(6.6, 3.9)); y = np.arange(len(v))[::-1]; zipavg = {0, 1, 2, 3, 7, 9}
for i, (yy, val) in enumerate(zip(y, v)):
    col = "#1f5aa6" if i in {5, 6, 8} else "#6b6b6b"
    if ci[i]: ax.plot(ci[i], [yy, yy], color=col, lw=1.2, alpha=0.55)
    if i in zipavg: ax.plot(val, yy, marker="s", mfc="white", mec=col, ms=6, mew=1.4, ls="none")
    else: ax.plot(val, yy, marker="o", color=col, ms=6, ls="none")
    ax.text(val, yy + 0.25, f"{val:+.1f}%", ha="center", va="bottom", fontsize=7, color="#333333")
ax.axvline(0, color="#6B6B6B", lw=0.8, ls="--"); ax.set_yticks(y); ax.set_yticklabels(lab); ax.set_ylim(-0.6, len(v) - 0.2)
ax.set_xlabel("Loss-ratio gap, riskiest vs safest fifth of ZIPs (%)")
ax.set_title("The loss-ratio gap depends on how ZIP codes are weighted", loc="left")
fig.legend(handles=[Line2D([], [], marker="s", color="#6b6b6b", mfc="white", ls="none", label="Each ZIP counts equally"),
                    Line2D([], [], marker="o", color="#6b6b6b", ls="none", label="Weighted by policy-count decile"),
                    Line2D([], [], marker="o", color="#1f5aa6", ls="none", label="Weighted by owner-occupied homes"),
                    Line2D([], [], color="#1f5aa6", alpha=0.55, label="95% interval, state bootstrap")],
           loc="lower center", ncol=2, fontsize=7, bbox_to_anchor=(0.55, -0.07))
fig.subplots_adjust(bottom=0.2); fig.savefig(FIG / "fig15_fio_bridge.png"); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
for ax, (o, sc, yl, tt) in zip(axes, [("log premium", 100, "Change in premium per policy (%)", "Premiums rise more under prior approval"),
                                      ("nonrenewal (pp)", 1, "Change in nonrenewal rate (pp)", "Nonrenewal response is no larger under\nprior approval")]):
    d = es[es.outcome == o].sort_values("horizon")
    for c_, se, colr, mk, off, lb in [("competitive", "se_comp", C_COMP, "o", -0.07, "Competitive"), ("prior_approval", "se_PA", C_PA, "s", 0.07, "Prior approval")]:
        ax.errorbar(d.horizon + off, d[c_] * sc, yerr=1.96 * d[se] * sc, fmt=mk + "-", color=colr, ms=5, lw=1.2, capsize=2, label=lb)
    ax.axhline(0, color="#6B6B6B", lw=0.8, ls="--"); ax.axvline(-1, color="#bbbbbb", lw=0.8, ls=":")
    ax.set_xticks([-2, 0, 1, 2]); ax.set_xticklabels(["t−1\n(pre)", "t", "t+1", "t+2"])
    ax.set_xlabel("Years relative to large-loss year"); ax.set_ylabel(yl); ax.set_title(tt, loc="left"); ax.margins(x=0.06, y=0.08)
axes[0].legend(loc="upper left", fontsize=7)
for ax, L in zip(axes, "ab"): ax.text(-0.2, 1.08, L, transform=ax.transAxes, fontweight="bold", fontsize=10)
fig.tight_layout(w_pad=2.5); fig.savefig(FIG / "fig16_event_study.png"); plt.close(fig)
print("done")
