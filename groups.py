"""Validation groups: one group per study (DOI), with near-duplicate studies merged.

Two formulations from different studies are flagged as near-duplicates when they have the same
drug and either (a) all recorded numeric features agree within 2 % and the method is the same,
or (b) their release curves agree closely (RMS difference < 0.02 over at least five common
time points on a shared grid). Studies linked by a flagged pair are merged into one validation
group, so that the same experiment cannot sit in both a training and a test fold.
"""
import itertools

import numpy as np
import pandas as pd

NUM = ["polymer_MW_kDa", "LA_GA", "DP_ratio", "size_um", "DLC_pct", "EE_pct", "SE_pct"]


def _close(a, b, rtol=0.02):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both_nan = np.isnan(a) & np.isnan(b)
    ok = np.isclose(a, b, rtol=rtol, atol=1e-9) | both_nan
    return bool(ok.all())


def _curve_rms(sa, sb, n_grid=20):
    lo, hi = max(sa["t_day"].min(), sb["t_day"].min()), min(sa["t_day"].max(), sb["t_day"].max())
    if hi <= lo:
        return np.nan, 0
    grid = np.linspace(lo, hi, n_grid)
    fa = np.interp(grid, *_mono(sa))
    fb = np.interp(grid, *_mono(sb))
    npts = int(min(((sa["t_day"] >= lo) & (sa["t_day"] <= hi)).sum(), ((sb["t_day"] >= lo) & (sb["t_day"] <= hi)).sum()))
    return float(np.sqrt(np.mean((fa - fb) ** 2))), npts


def _mono(s):
    t, inv = np.unique(s["t_day"].to_numpy(float), return_inverse=True)
    f = np.bincount(inv, weights=s["F"].to_numpy(float)) / np.bincount(inv)
    return t, f


def near_duplicates(form: pd.DataFrame, long: pd.DataFrame) -> pd.DataFrame:
    curves = {fid: s for fid, s in long.groupby("fid")}
    drug = form["drug"].str.lower()
    rows = []
    for d, idx in form.groupby(drug).groups.items():
        for a, b in itertools.combinations(idx, 2):
            if form.at[a, "DOI"] == form.at[b, "DOI"]:
                continue
            feat_same = _close(form.loc[a, NUM], form.loc[b, NUM]) and form.at[a, "method"] == form.at[b, "method"]
            rms, npts = _curve_rms(curves[a], curves[b])
            curve_same = (npts >= 5) and (rms < 0.02)
            if feat_same or curve_same:
                rows.append(dict(fid_a=a, fid_b=b, drug=d, DOI_a=form.at[a, "DOI"], DOI_b=form.at[b, "DOI"],
                                 features_equal=feat_same, curve_rms=rms, common_points=npts, curve_equal=curve_same))
    return pd.DataFrame(rows)


def validation_groups(form: pd.DataFrame, pairs: pd.DataFrame, merge_on="curve_equal") -> pd.Series:
    """Group label per formulation: DOI, with studies linked by a near-duplicate pair merged.

    By default studies are merged when two of their formulations have near-identical curves
    (the same experiment reported twice). Identical features with different curves are kept apart:
    they are different experiments.
    """
    parent = {d: d for d in form["DOI"].unique()}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if len(pairs):
        for _, p in pairs[pairs[merge_on]].iterrows():
            ra, rb = find(p["DOI_a"]), find(p["DOI_b"])
            if ra != rb:
                parent[rb] = ra
    return form["DOI"].map(find).rename("group")
