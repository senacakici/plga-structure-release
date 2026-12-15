"""Research question 2: structure–property–release relationships inside single studies.

Three analyses, from least to most model-based:

1. Strictly matched pairs. Two formulations of the same study, drug and emulsion method that
   differ in one design variable while every other design variable (polymer MW, LA:GA, drug:polymer
   ratio, solubility-enhancer concentration of the release medium) is equal within 1 %. Characterisation variables (size, loading, efficiency) may still differ and are
   reported, because they are outcomes of manufacturing. Directions are summarised per study, so a
   study with many pairs counts once.
2. Pooled versus within-study slopes. Ordinary least squares of a target on one variable across
   all formulations (pooled) and after removing each study's mean from both (within; studies in
   which the variable varies), with 95 % intervals from a bootstrap over studies.
3. Within-study prediction. Features and targets are centred on their study mean and a simple
   model predicts each formulation's deviation from its study mean in studies left out of training.
   This asks whether recorded properties rank formulations within a laboratory, which is a different
   question from absolute prediction across laboratories.

None of this establishes causation: within a study, variables other than the one compared can
still differ (unrecorded process changes), and the studies that vary a variable are not a random
sample of all studies.
"""
import itertools

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

from .crossstudy import SEED, GroupedRidge

DESIGN_NUM = ["polymer_MW_kDa", "LA_GA", "DP_ratio", "SE_pct"]
VARIABLES = {  # name: (column in form, transform for slopes, label, expected direction of 'slower release')
    "polymer MW": ("polymer_MW_kDa", np.log10, "log10 polymer MW (kDa)", +1),
    "particle size": ("size_um", np.log10, "log10 particle size (µm)", +1),
    "LA:GA ratio": ("LA_GA", lambda v: v, "LA:GA ratio", +1),
    "drug:polymer ratio": ("DP_ratio", np.log10, "log10 drug:polymer ratio", -1),
    "drug loading (measured)": ("DLC_pct", lambda v: v, "drug loading (%)", -1),
}
TARGETS = {"F_day1": -1, "F_day7": -1, "log10_t50_day": +1}  # sign that means 'slower release'


def _equal(a, b, rtol=0.01):
    if pd.isna(a) and pd.isna(b):
        return True
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return bool(np.isclose(a, b, rtol=rtol, atol=1e-12))


def matched_pairs(form: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    """All strictly matched within-study pairs for each design variable and for particle size."""
    rows = []
    drug = form["drug"].str.lower()
    plan = {"polymer MW": "polymer_MW_kDa", "LA:GA ratio": "LA_GA", "drug:polymer ratio": "DP_ratio",
            "particle size": "size_um"}
    for var, col in plan.items():
        fixed = [c for c in DESIGN_NUM if c != col]  # for size, all design variables are fixed
        for doi, idx in form.groupby("DOI").groups.items():
            for a, b in itertools.combinations(sorted(idx), 2):
                fa, fb = form.loc[a], form.loc[b]
                if drug[a] != drug[b] or fa["method"] != fb["method"]:
                    continue
                if not all(_equal(fa[c], fb[c]) for c in fixed):
                    continue
                va, vb = fa[col], fb[col]
                if _equal(va, vb, rtol=0.05):
                    continue
                lo, hi = (a, b) if va < vb else (b, a)
                r = {"variable": var, "DOI": doi, "drug": drug[a], "fid_low": lo, "fid_high": hi,
                     "value_low": form.at[lo, col], "value_high": form.at[hi, col]}
                for c in ["size_um", "DLC_pct", "EE_pct"]:
                    if c != col:
                        r[f"{c}_ratio_high_over_low"] = form.at[hi, c] / form.at[lo, c]
                for t in TARGETS:
                    r[f"d_{t}"] = tg.at[hi, t] - tg.at[lo, t]
                rows.append(r)
    return pd.DataFrame(rows)


def pair_summary(pairs: pd.DataFrame) -> pd.DataFrame:
    """Per variable and target: pairs, studies, and in how many studies the higher value released slower."""
    rows = []
    for var, t in itertools.product(pairs["variable"].unique(), TARGETS):
        sub = pairs[(pairs["variable"] == var) & pairs[f"d_{t}"].notna()]
        if sub.empty:
            continue
        slower = np.sign(sub[f"d_{t}"]) * TARGETS[t]  # +1 = higher value released slower
        per_study = slower.groupby(sub["DOI"]).median()
        n_slower, n_faster = int((per_study > 0).sum()), int((per_study < 0).sum())
        p = stats.binomtest(n_slower, n_slower + n_faster).pvalue if n_slower + n_faster else np.nan
        rows.append({"variable": var, "target": t, "n_pairs": len(sub), "n_studies": sub["DOI"].nunique(),
                     "studies_slower_with_higher_value": n_slower, "studies_faster_with_higher_value": n_faster,
                     "studies_tied": int((per_study == 0).sum()), "sign_test_p": p,
                     "median_change_in_target": sub[f"d_{t}"].median()})
    return pd.DataFrame(rows)


def _slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.polyfit(x, y, 1)[0]) if np.ptp(x) > 0 else np.nan


def _boot_p(samples) -> float:
    """Two-sided bootstrap p-value for a slope of zero: twice the share of resamples on the far side of zero,
    counted conservatively as (k + 1) / (n + 1), capped at 1."""
    b = np.asarray(samples, float)
    b = b[np.isfinite(b)]
    k = min((b <= 0).sum(), (b >= 0).sum())
    return float(min(1.0, 2 * (k + 1) / (len(b) + 1)))


def pooled_vs_within(form: pd.DataFrame, tg: pd.DataFrame, n_boot=2000, seed=SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for var, (col, f, label, _) in VARIABLES.items():
        for t in TARGETS:
            d = pd.DataFrame({"x": f(form[col].astype(float)), "y": tg[t], "DOI": form["DOI"]}).dropna()
            pooled = _slope(d["x"], d["y"])
            g = d.groupby("DOI")
            w = d[g["x"].transform("nunique").gt(1)].copy()
            w["xc"] = w["x"] - w.groupby("DOI")["x"].transform("mean")
            w["yc"] = w["y"] - w.groupby("DOI")["y"].transform("mean")
            within = float((w["xc"] * w["yc"]).sum() / (w["xc"] ** 2).sum()) if len(w) else np.nan
            studies_all, studies_w = d["DOI"].unique(), w["DOI"].unique()
            bp, bw = [], []
            by_doi = {k: v for k, v in d.groupby("DOI")}
            by_doi_w = {k: v for k, v in w.groupby("DOI")}
            for _ in range(n_boot):
                s = rng.choice(studies_all, len(studies_all))
                dd = pd.concat([by_doi[k] for k in s])
                bp.append(_slope(dd["x"], dd["y"]))
                if len(studies_w) >= 3:
                    s = rng.choice(studies_w, len(studies_w))
                    ww = pd.concat([by_doi_w[k] for k in s])
                    den = (ww["xc"] ** 2).sum()
                    bw.append((ww["xc"] * ww["yc"]).sum() / den if den > 0 else np.nan)
            rows.append({"variable": var, "x": label, "target": t,
                         "pooled_slope": pooled, "pooled_lo": np.nanpercentile(bp, 2.5), "pooled_hi": np.nanpercentile(bp, 97.5),
                         "n_pooled": len(d), "studies_pooled": len(studies_all),
                         "within_slope": within,
                         "within_lo": np.nanpercentile(bw, 2.5) if bw else np.nan,
                         "within_hi": np.nanpercentile(bw, 97.5) if bw else np.nan,
                         "n_within": len(w), "studies_within": len(studies_w),
                         "pooled_p_boot": _boot_p(bp), "within_p_boot": _boot_p(bw) if bw else np.nan})
    return pd.DataFrame(rows)


def _concordance(y, p, groups, tol=0.01):
    """Share of within-study formulation pairs whose order is predicted correctly (|Δy| > tol)."""
    ok = tot = 0
    for gname in np.unique(groups):
        i = np.flatnonzero(groups == gname)
        for a, b in itertools.combinations(i, 2):
            if abs(y[a] - y[b]) <= tol:
                continue
            tot += 1
            ok += (np.sign(y[a] - y[b]) == np.sign(p[a] - p[b]))
    return ok / tot if tot else np.nan, tot


def within_prediction(Xdf: pd.DataFrame, y: pd.Series, doi: pd.Series, repeats=10, seed=SEED) -> pd.DataFrame:
    """Predict deviations from the study mean in held-out studies (studies with >= 2 formulations)."""
    d = Xdf.join(y.rename("y")).join(doi.rename("DOI")).dropna(subset=["y"])
    d = d[d.groupby("DOI")["y"].transform("size") >= 2]
    cols = list(Xdf.columns)
    Xc = (d[cols] - d.groupby("DOI")[cols].transform("mean")).to_numpy()
    yc = (d["y"] - d.groupby("DOI")["y"].transform("mean")).to_numpy()
    g = d["DOI"].to_numpy()
    models = {"zero (study mean)": None, "ridge": GroupedRidge(),
              "random forest": RandomForestRegressor(n_estimators=500, min_samples_leaf=3, max_features=0.5,
                                                     random_state=seed, n_jobs=2)}
    rows = []
    for r in range(repeats):
        folds = list(GroupKFold(n_splits=5, shuffle=True, random_state=seed + r).split(Xc, groups=g))
        for name, m in models.items():
            p = np.zeros(len(yc))
            for tr, te in folds:
                if m is None:
                    continue
                if isinstance(m, GroupedRidge):
                    fit = GroupedRidge().fit(Xc[tr], yc[tr], g[tr])
                else:
                    fit = RandomForestRegressor(**m.get_params()).fit(Xc[tr], yc[tr])
                p[te] = fit.predict(Xc[te])
            conc, npairs = _concordance(yc, p, g)
            if m is None:
                conc = 0.5  # no information about the order: chance level by definition
            rows.append({"model": name, "repeat": r, "R2_of_deviations": r2_score(yc, p),
                         "MAE_of_deviations": mean_absolute_error(yc, p), "pair_order_correct": conc,
                         "n_pairs": npairs, "n_formulations": len(yc), "n_studies": len(np.unique(g))})
    return pd.DataFrame(rows)


def relaxed_lag_pairs(form: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    """LA:GA comparisons with polymer MW allowed to differ (same study, drug, method, drug:polymer ratio).

    Commercial PLGA grades rarely share a molecular weight across LA:GA ratios, so strict matching
    leaves almost nothing. These pairs confound LA:GA with molecular weight and are descriptive only.
    """
    rows = []
    drug = form["drug"].str.lower()
    for doi, idx in form.groupby("DOI").groups.items():
        for a, b in itertools.combinations(sorted(idx), 2):
            fa, fb = form.loc[a], form.loc[b]
            if drug[a] != drug[b] or fa["method"] != fb["method"]:
                continue
            if not (_equal(fa["DP_ratio"], fb["DP_ratio"]) and _equal(fa["SE_pct"], fb["SE_pct"])):
                continue
            if _equal(fa["LA_GA"], fb["LA_GA"], rtol=0.05):
                continue
            lo, hi = (a, b) if fa["LA_GA"] < fb["LA_GA"] else (b, a)
            r = {"variable": "LA:GA ratio (MW may differ)", "DOI": doi, "drug": drug[a], "fid_low": lo, "fid_high": hi,
                 "value_low": form.at[lo, "LA_GA"], "value_high": form.at[hi, "LA_GA"],
                 "MW_ratio_high_over_low": form.at[hi, "polymer_MW_kDa"] / form.at[lo, "polymer_MW_kDa"],
                 "size_um_ratio_high_over_low": form.at[hi, "size_um"] / form.at[lo, "size_um"],
                 "DLC_pct_ratio_high_over_low": form.at[hi, "DLC_pct"] / form.at[lo, "DLC_pct"]}
            for t in TARGETS:
                r[f"d_{t}"] = tg.at[hi, t] - tg.at[lo, t]
            rows.append(r)
    return pd.DataFrame(rows)


def tight(pairs: pd.DataFrame, lo=0.8, hi=1.25) -> pd.DataFrame:
    """Pairs whose other characterisation variables changed by less than about 20 %.

    Particle size must stay within the band for every variable except size itself; measured drug
    loading must stay within it too, except for drug:polymer-ratio pairs, where a change in loading
    is the intended consequence of the change in ratio.
    """
    keep = pd.Series(True, index=pairs.index)
    size_c, dlc_c = "size_um_ratio_high_over_low", "DLC_pct_ratio_high_over_low"
    if size_c in pairs:
        keep &= pairs[size_c].isna() | pairs[size_c].between(lo, hi)
    if dlc_c in pairs:
        keep &= (pairs["variable"] == "drug:polymer ratio") | pairs[dlc_c].isna() | pairs[dlc_c].between(lo, hi)
    return pairs[keep]


def _centred(Xdf, y, doi):
    d = Xdf.join(y.rename("y")).join(doi.rename("DOI")).dropna(subset=["y"])
    d = d[d.groupby("DOI")["y"].transform("size") >= 2]
    cols = list(Xdf.columns)
    Xc = (d[cols] - d.groupby("DOI")[cols].transform("mean")).to_numpy()
    yc = (d["y"] - d.groupby("DOI")["y"].transform("mean")).to_numpy()
    return Xc, yc, d["DOI"].to_numpy(), cols


def within_ranking_null(Xdf, y, doi, n_perm=100, seed=SEED):
    """Ridge pair-ordering accuracy when deviations are shuffled within each study (one fold assignment)."""
    rng = np.random.default_rng(seed)
    Xc, yc, g, _ = _centred(Xdf, y, doi)
    folds = list(GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(Xc, groups=g))

    def score(yy):
        p = np.zeros(len(yy))
        for tr, te in folds:
            p[te] = GroupedRidge().fit(Xc[tr], yy[tr], g[tr]).predict(Xc[te])
        return _concordance(yy, p, g)[0]

    observed = score(yc)
    null = []
    for _ in range(n_perm):
        yp = yc.copy()
        for s in np.unique(g):
            i = np.flatnonzero(g == s)
            yp[i] = yp[rng.permutation(i)]
        null.append(score(yp))
    null = np.array(null)
    return {"observed": observed, "null_mean": null.mean(), "null_95th": np.percentile(null, 95),
            "p_value": (1 + (null >= observed).sum()) / (1 + n_perm), "n_perm": n_perm}


def within_ridge_coefficients(Xdf, y, doi):
    """Standardised ridge coefficients for within-study deviations, fitted on all multi-formulation studies."""
    Xc, yc, g, cols = _centred(Xdf, y, doi)
    m = GroupedRidge().fit(Xc, yc, g)
    ridge = m.model_.named_steps["ridge"]
    return pd.DataFrame({"feature": cols, "standardised_coefficient": ridge.coef_, "alpha": m.alpha_})
