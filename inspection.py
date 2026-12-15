"""Stage 2 checks: data sufficiency, study structure, leakage risks and simple associations."""
import numpy as np
import pandas as pd
from scipy import stats

from .targets import release_at

FEATURES = ["polymer_MW_kDa", "LA_GA", "DP_ratio", "size_um", "DLC_pct", "EE_pct", "SE_pct",
            "drug_MW", "drug_logP", "drug_TPSA"]
TARGETS = ["F_day1", "F_day7", "F_day30", "log10_t50_day"]


def missingness(form: pd.DataFrame) -> pd.DataFrame:
    cols = ["Mw", "Mn", "MW_unspecified", "PDI", "polymer_MW_kDa", "LA_GA", "method", "DP_ratio", "size_um",
            "DLC_pct", "EE_pct", "SE_pct", "drug_MW", "drug_logP", "drug_TPSA"]
    return pd.DataFrame({"n_missing": form[cols].isna().sum(), "pct_missing": 100 * form[cols].isna().mean()}).round(1)


def coverage(form: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in TARGETS:
        ok = tg[c].notna()
        rows.append({"target": c, "n_formulations": int(ok.sum()), "n_DOIs": form.loc[ok, "DOI"].nunique(),
                     "n_drugs": form.loc[ok, "drug"].str.lower().nunique(),
                     "median": tg.loc[ok, c].median(), "q25": tg.loc[ok, c].quantile(.25),
                     "q75": tg.loc[ok, c].quantile(.75)})
    return pd.DataFrame(rows).round(3)


def selection_check(form: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    """Do curves long enough to give F_day30 differ from the rest? (selection on the outcome)"""
    has30 = tg["F_day30"].notna()
    rows = []
    for c in ["t50_day", "F_day1", "F_day7", "size_um", "polymer_MW_kDa", "LA_GA", "DLC_pct"]:
        x = tg[c] if c in tg else form[c]
        a, b = x[has30].dropna(), x[~has30].dropna()
        p = stats.mannwhitneyu(a, b).pvalue if len(a) and len(b) else np.nan
        rows.append({"variable": c, "median_with_day30": a.median(), "median_without_day30": b.median(),
                     "n_with": len(a), "n_without": len(b), "mann_whitney_p": p})
    return pd.DataFrame(rows)


def within_study_variation(form: pd.DataFrame) -> pd.DataFrame:
    """In how many multi-formulation studies does each variable take more than one value?"""
    multi = form[form["n_formulations_in_DOI"] >= 2]
    cols = ["polymer_MW_kDa", "LA_GA", "method", "DP_ratio", "size_um", "DLC_pct", "EE_pct", "SE_pct", "drug"]
    return pd.DataFrame({"n_DOIs_where_it_varies": {c: int((multi.groupby("DOI")[c].nunique() > 1).sum()) for c in cols},
                         "n_multi_formulation_DOIs": multi["DOI"].nunique()})


def duplicate_features(form: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    """Formulations whose recorded features are identical (to 6 significant figures)."""
    keycols = ["drug", "Mw", "Mn", "MW_unspecified", "LA_GA", "method", "DP_ratio", "size_um", "DLC_pct", "EE_pct", "SE_pct"]
    def fmt(v):
        if isinstance(v, (float, np.floating)) and np.isnan(v):
            return "nan"
        return f"{v:.6g}" if isinstance(v, (int, float, np.integer, np.floating)) else str(v).lower()
    key = form[keycols].apply(lambda r: "|".join(fmt(v) for v in r), axis=1)
    dup = key[key.duplicated(keep=False)]
    out = form.loc[dup.index, ["DOI", "drug", "size_um", "DLC_pct", "EE_pct"]].join(tg[["F_day1", "t50_day"]])
    out["duplicate_group"] = dup.map({k: i + 1 for i, k in enumerate(dup.unique())})
    return out.sort_values("duplicate_group")


def time_unit_check(long: pd.DataFrame) -> pd.DataFrame:
    """Release at 24 h (= day 1) versus release read at t = 24 in the file's unit (days).

    The second is computed both strictly (curves that reach day 24 only) and with the last value
    held for shorter curves, which is what numpy.interp does at the end of a curve.
    """
    rows = []
    for fid, s in long.groupby("fid"):
        t, f = s["t_day"].to_numpy(), s["F"].to_numpy()
        held = release_at(t, f, 24.0) if t.max() >= 24 else float(f[np.argmax(t)])
        rows.append({"fid": fid, "F_24h": release_at(t, f, 1.0), "F_t24_strict": release_at(t, f, 24.0),
                     "F_t24_held": held})
    per = pd.DataFrame(rows).set_index("fid")
    summ = []
    for c, lab in [("F_24h", "release at 24 h (day 1)"), ("F_t24_strict", "release at day 24, curves reaching day 24"),
                   ("F_t24_held", "release at day 24, last value held for shorter curves")]:
        v = per[c].dropna()
        summ.append({"quantity": lab, "n": len(v), "mean": v.mean(), "sd": v.std(), "n_ge_0.20": int((v >= 0.2).sum()),
                     "pct_ge_0.20": 100 * (v >= 0.2).mean()})
    return pd.DataFrame(summ).round(3), per


def associations(form: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlations, pooled across studies and within studies.

    Within-study: feature and target are centred on their study (DOI) mean, using studies with at
    least two formulations in which the feature varies; the number of such studies is reported.
    These are descriptive associations, not effects.
    """
    X = form[FEATURES].join(tg[TARGETS]).join(form[["DOI"]])
    rows = []
    for y in TARGETS:
        for x in FEATURES:
            sub = X[[x, y, "DOI"]].dropna()
            rho, p = stats.spearmanr(sub[x], sub[y]) if len(sub) > 3 else (np.nan, np.nan)
            g = sub.groupby("DOI")
            keep = g[x].transform("nunique").gt(1) & g[y].transform("size").ge(2)
            w = sub[keep]
            if w["DOI"].nunique() >= 3:
                wx = w[x] - w.groupby("DOI")[x].transform("mean")
                wy = w[y] - w.groupby("DOI")[y].transform("mean")
                rho_w, p_w = stats.spearmanr(wx, wy)
            else:
                rho_w, p_w = np.nan, np.nan
            rows.append({"target": y, "feature": x, "n": len(sub), "rho_pooled": rho, "p_pooled": p,
                         "n_within": int(keep.sum()), "n_DOIs_within": w["DOI"].nunique(),
                         "rho_within_study": rho_w, "p_within_study": p_w})
    return pd.DataFrame(rows)


def between_study_share(form: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    """One-way random-effects ICC(1): share of target variance between studies (DOIs with >= 2 formulations)."""
    rows = []
    for y in TARGETS:
        sub = tg[[y]].join(form["DOI"]).dropna()
        sub = sub[sub.groupby("DOI")[y].transform("size") >= 2]
        groups = [g[y].to_numpy() for _, g in sub.groupby("DOI")]
        k, N = len(groups), sum(len(g) for g in groups)
        if k < 3:
            continue
        grand = sub[y].mean()
        ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
        ssw = sum(((g - g.mean()) ** 2).sum() for g in groups)
        msb, msw = ssb / (k - 1), ssw / (N - k)
        n0 = (N - sum(len(g) ** 2 for g in groups) / N) / (k - 1)
        icc = (msb - msw) / (msb + (n0 - 1) * msw)
        F = msb / msw
        rows.append({"target": y, "n_formulations": N, "n_DOIs": k, "ICC1_between_study": icc,
                     "F": F, "p": stats.f.sf(F, k - 1, N - k)})
    return pd.DataFrame(rows)


def loading_consistency(form: pd.DataFrame) -> pd.DataFrame:
    """Does the recorded drug loading agree with drug:polymer ratio and encapsulation efficiency?

    With r = initial drug:polymer mass ratio and EE as a fraction, the expected loading is
    DLC = 100 * r*EE / (1 + r*EE) (drug mass over drug + polymer mass).
    """
    r, ee = form["DP_ratio"], form["EE_pct"] / 100
    pred = 100 * r * ee / (1 + r * ee)
    out = form[["DOI", "drug", "DP_ratio", "EE_pct", "DLC_pct"]].copy()
    out["DLC_expected_pct"] = pred
    out["difference_pp"] = form["DLC_pct"] - pred
    return out


def curve_qc_summary(form: pd.DataFrame) -> pd.DataFrame:
    q = {
        "curves": len(form),
        "points per curve, median": form["n_points"].median(),
        "points per curve, min": form["n_points"].min(),
        "points per curve, max": form["n_points"].max(),
        "last sampling day, median": form["t_last_day"].median(),
        "last sampling day, min": form["t_last_day"].min(),
        "last sampling day, max": form["t_last_day"].max(),
        "curves ending between day 14 and 56": int(form["t_last_day"].between(14, 56).sum()),
        "curves with any decrease": int((form["n_decreases"] > 0).sum()),
        "curves with a decrease > 0.05": int((form["largest_decrease"] > 0.05).sum()),
        "curves with release > 1": int((form["n_above_1"] > 0).sum()),
        "curves with maximum > 1.05": int((form["F_max"] > 1.05).sum()),
        "largest release value": form["F_max"].max(),
        "curves with duplicated time stamps": int((form["n_duplicate_times"] > 0).sum()),
        "SMILES parsed by RDKit": int(form["smiles_ok"].sum()),
    }
    return pd.DataFrame({"value": q})
