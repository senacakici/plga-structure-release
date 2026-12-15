"""Scalar release targets read from each curve, without extrapolation.

Release at a fixed day is taken by linear interpolation between the two neighbouring
measurements and is left missing when the day lies outside the measured time range. t50 is the
first time the curve reaches 50 % of the drug load, by linear interpolation. Measurements that
share a time stamp are averaged first. Release is used as reported (fraction of drug load);
small decreases and values slightly above 1 come from digitisation and are not corrected here.
"""
import numpy as np
import pandas as pd


def _unique_curve(t, f):
    u, inv = np.unique(t, return_inverse=True)
    return u, np.bincount(inv, weights=f) / np.bincount(inv)


def release_at(t, f, day):
    t, f = _unique_curve(np.asarray(t, float), np.asarray(f, float))
    if day < t.min() or day > t.max():
        return np.nan
    return float(np.interp(day, t, f))


def time_to(t, f, level=0.5):
    t, f = _unique_curve(np.asarray(t, float), np.asarray(f, float))
    above = np.flatnonzero(f >= level)
    if above.size == 0:
        return np.nan
    i = above[0]
    if i == 0:
        return float(t[0])
    return float(t[i - 1] + (level - f[i - 1]) * (t[i] - t[i - 1]) / (f[i] - f[i - 1]))


def targets(long: pd.DataFrame, days=(1, 7, 30)) -> pd.DataFrame:
    out = {}
    for fid, s in long.groupby("fid"):
        row = {f"F_day{d}": release_at(s["t_day"], s["F"], d) for d in days}
        row["t50_day"] = time_to(s["t_day"], s["F"], 0.5)
        out[fid] = row
    tg = pd.DataFrame.from_dict(out, orient="index")
    tg.index.name = "fid"
    tg["log10_t50_day"] = np.log10(tg["t50_day"])
    return tg


def t50_diagnostics(long: pd.DataFrame, level=0.5) -> pd.DataFrame:
    """Is the 50 % crossing actually observed between two measured points?

    For each curve: the measured points that bracket the first crossing, whether the first
    measured point is already above the level (crossing not observed), how often the curve falls
    back below the level after crossing (digitisation noise), and the bracket width relative to t50.
    """
    rows = {}
    for fid, s in long.groupby("fid"):
        t, f = _unique_curve(s["t_day"].to_numpy(float), s["F"].to_numpy(float))
        above = np.flatnonzero(f >= level)
        if above.size == 0:
            rows[fid] = dict(t50_observed=False, reason="never reaches 50 %")
            continue
        i = above[0]
        if i == 0:
            rows[fid] = dict(t50_observed=False, reason="first measured point already >= 50 %",
                             t_before=np.nan, t_after=t[0])
            continue
        t50 = t[i - 1] + (level - f[i - 1]) * (t[i] - t[i - 1]) / (f[i] - f[i - 1])
        later = f[i:]
        rows[fid] = dict(t50_observed=True, reason="", t_before=t[i - 1], t_after=t[i],
                         F_before=f[i - 1], F_after=f[i], t50_day=t50,
                         bracket_width_over_t50=(t[i] - t[i - 1]) / t50,
                         falls_back_below=bool((later < level).any()),
                         t50_last_crossing=_last_crossing(t, f, level))
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "fid"
    return out


def _last_crossing(t, f, level):
    """t at the last upward crossing of the level (equals the first one for monotone curves)."""
    idx = [j for j in range(1, len(f)) if f[j - 1] < level <= f[j]]
    if not idx:
        return np.nan
    j = idx[-1]
    return float(t[j - 1] + (level - f[j - 1]) * (t[j] - t[j - 1]) / (f[j] - f[j - 1]))
