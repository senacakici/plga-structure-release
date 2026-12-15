"""Research question 3: a possible day/hour inconsistency in Sharma et al. (2026).

Sharma et al., Pharmaceutics 18, 805 (2026), doi:10.3390/pharmaceutics18070805, analysed this
dataset and describe time as standardised to hours. Their public code
(https://github.com/aryanpshah/plga-microparticle-release-ml, commit 6a42ebe, MIT licence) reads
`Time` from the dataset file and computes the burst as `np.interp(24, t, y)` without a unit
conversion; its README asks the user to make sure the file's time is in hours. The dataset paper
(Bao et al. 2025, Table 2 and Technical Validation) defines the time column in days.

`their_targets` re-implements their target code (n, K, burst) so that it can be run on the
dataset with time as stored (days) and with time converted to hours. The numbers they report are
then compared with both.
"""
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

# Values reported in Sharma et al. 2026 (Results 3.1, Table 1, Table 3, Section 3.6.1)
REPORTED = {
    "burst mean": 0.81, "burst SD": 0.20, "burst n >= 0.20": 316, "burst N": 321,
    "Peppas n mean": 0.71, "Peppas n SD": 0.46, "Peppas K mean": 0.21, "Peppas K SD": 0.20,
    "Peppas N (n <= 2 / n > 2)": "294 / 6",
    "share of profiles over 14-56 (%)": 71.3,
}


def their_targets(long: pd.DataFrame, time_factor: float = 1.0) -> pd.DataFrame:
    """Peppas n, K and 'Burst_24h' computed as in their engineer_targets(), time multiplied by time_factor."""
    rows = []
    for fid, g in long.groupby("fid"):
        if len(g) < 5:
            continue
        g = g.sort_values("t_day")
        t, y = g["t_day"].to_numpy() * time_factor, g["F"].to_numpy()
        burst = np.interp(24, t, y)  # value at t = 24; the last value is held beyond the last point
        mask = y <= 0.60
        if mask.sum() < 3:
            t_fit, y_fit = (t[:5], y[:5]) if len(y) >= 3 else (np.array([]), np.array([]))
        else:
            t_fit, y_fit = t[mask], y[mask]
        v = (t_fit > 0) & (y_fit > 0)
        n = K = np.nan
        if v.sum() >= 3:
            slope, intercept = np.polyfit(np.log(t_fit[v]), np.log(y_fit[v]), 1)
            n, K = slope, np.exp(intercept)
        rows.append({"fid": fid, "n": n, "K": K, "burst_t24": burst})
    return pd.DataFrame(rows).set_index("fid")


def pchip_at(long: pd.DataFrame, t_query: float, extrapolate: bool) -> pd.Series:
    """Release at t_query (file units) by monotone PCHIP interpolation, as the paper's text describes."""
    out = {}
    for fid, g in long.groupby("fid"):
        t, inv = np.unique(g["t_day"].to_numpy(float), return_inverse=True)
        y = np.bincount(inv, weights=g["F"].to_numpy(float)) / np.bincount(inv)
        out[fid] = float(PchipInterpolator(t, y, extrapolate=extrapolate)(t_query))
    return pd.Series(out, name=f"pchip_t{t_query:g}")


def _summary(x: pd.Series) -> dict:
    x = x.dropna()
    return {"N": len(x), "mean": x.mean(), "SD": x.std(), "n >= 0.20": int((x >= 0.2).sum()),
            "% >= 0.20": 100 * (x >= 0.2).mean()}


def comparison(long: pd.DataFrame) -> tuple:
    """Reported values next to the same quantities recomputed with time in days and in hours."""
    days, hours = their_targets(long, 1.0), their_targets(long, 24.0)
    tmax = long.groupby("fid")["t_day"].max()
    rows = []
    for lab, d in [("time as stored (days)", days), ("time converted to hours", hours)]:
        b = _summary(d["burst_t24"])
        nn = d["n"].dropna()
        rows.append({"time handling": lab, "burst mean": b["mean"], "burst SD": b["SD"],
                     "burst n >= 0.20": b["n >= 0.20"], "burst N": b["N"],
                     "Peppas n mean": nn.mean(), "Peppas n SD": nn.std(),
                     "Peppas K mean": d["K"].mean(), "Peppas K SD": d["K"].std(),
                     "Peppas N (n <= 2 / n > 2)": f"{int((nn <= 2).sum())} / {int((nn > 2).sum())}"})
    rows.append({"time handling": "reported by Sharma et al.", **REPORTED})
    table = pd.DataFrame(rows).set_index("time handling")
    # share of profiles 'characterised over 14-56': last time point in (14, 56] file units
    table["share of profiles over 14-56 (%)"] = [100 * ((tmax > 14) & (tmax <= 56)).mean(),
                                                 100 * ((tmax * 24 > 14) & (tmax * 24 <= 56)).mean(),
                                                 REPORTED["share of profiles over 14-56 (%)"]]
    # interpolation variants for the burst: at day 1 (24 h) and at t = 24 file units
    variants = []
    for lab, s in [("np.interp at day 1 (24 h)", pd.Series({f: np.interp(1.0, *_tf(g)) for f, g in long.groupby("fid")})),
                   ("PCHIP at day 1 (24 h)", pchip_at(long, 1.0, extrapolate=False)),
                   ("np.interp at t = 24 (last value held)", days["burst_t24"]),
                   ("PCHIP at t = 24, no extrapolation", pchip_at(long, 24.0, extrapolate=False)),
                   ("PCHIP at t = 24, extrapolated", pchip_at(long, 24.0, extrapolate=True))]:
        variants.append({"quantity": lab, **_summary(s)})
    return table, pd.DataFrame(variants), days.join(hours, lsuffix="_days", rsuffix="_hours")


def _tf(g):
    t, inv = np.unique(g["t_day"].to_numpy(float), return_inverse=True)
    return t, np.bincount(inv, weights=g["F"].to_numpy(float)) / np.bincount(inv)


def burst_classes(long: pd.DataFrame) -> pd.DataFrame:
    """Class balance of their binary burst target (>= 0.20) under both time readings."""
    d1 = pd.Series({f: np.interp(1.0, *_tf(g)) for f, g in long.groupby("fid")})
    d24 = their_targets(long, 1.0)["burst_t24"]
    return pd.DataFrame([
        {"burst definition": "release at 24 h (day 1)", "high (>= 0.20)": int((d1 >= 0.2).sum()), "low": int((d1 < 0.2).sum())},
        {"burst definition": "value at t = 24 in file units (day 24)", "high (>= 0.20)": int((d24 >= 0.2).sum()), "low": int((d24 < 0.2).sum())},
    ])
