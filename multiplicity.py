"""Multiple-comparison control for the hypothesis tests of the project.

Each research question has its own family of tests. Within a family, p-values are adjusted with
Holm's step-down method (family-wise error rate; valid under any dependence between the tests) and
with the Benjamini-Hochberg procedure (false discovery rate; valid under positive dependence, which
is expected here because the targets come from the same curves).

Families
  A  matched-pair sign tests (strict pairs): 3 testable variables x 3 targets = 9 tests
     (LA:GA ratio has one strictly matched pair and is not tested)
  B  within-study slopes, bootstrap over studies: 5 variables x 3 targets = 15 tests
  C  within-study pair ordering against a within-study permutation null: 3 tests
  D  cross-study R2 against a shuffled-target null: 2 models x 3 targets = 6 tests
  E  sensitivity: matched-pair sign tests in the tight subset (size and loading within 20 %): 9 tests
Model comparisons (MAE, RMSE, R2 across models) are descriptive and not tested.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

TARGET_LABEL = {"F_day1": "release at day 1", "F_day7": "release at day 7", "log10_t50_day": "log10 t50"}


def holm(p):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def bh(p):
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)[::-1]
    adj = np.empty(m)
    running = 1.0
    for k, i in enumerate(order):
        rank = m - k
        running = min(running, p[i] * m / rank)
        adj[i] = running
    return adj


def _adjust(df, family):
    df = df.copy()
    df.insert(0, "family", family)
    df["p_holm"] = holm(df["p"])
    df["q_bh"] = bh(df["p"])
    return df


def family_tables(res_dir):
    """All test families as one table: family, test, effect, n, p, Holm-adjusted p, BH q."""
    out = []

    ps = pd.read_csv(res_dir / "within_pair_summary.csv")
    for family, pair_set in [("A. matched pairs, strict (sign test)", "strict"),
                             ("E. matched pairs, tight subset (sensitivity)", "strict, size and loading within 20 %")]:
        s = ps[(ps["pair_set"] == pair_set) & (ps["variable"] != "LA:GA ratio")]
        out.append(_adjust(pd.DataFrame({
            "test": s["variable"] + " vs " + s["target"].map(TARGET_LABEL),
            "effect": [f"{a} slower / {b} faster / {c} tied studies" for a, b, c in
                       zip(s["studies_slower_with_higher_value"], s["studies_faster_with_higher_value"],
                           s["studies_tied"])],
            "n": s["n_studies"].to_numpy(), "p": s["sign_test_p"].to_numpy()}), family))

    sl = pd.read_csv(res_dir / "within_pooled_vs_within_slopes.csv")
    out.append(_adjust(pd.DataFrame({
        "test": sl["variable"] + " vs " + sl["target"].map(TARGET_LABEL),
        "effect": [f"within slope {w:+.3f} [{lo:+.3f}, {hi:+.3f}]" for w, lo, hi in
                   zip(sl["within_slope"], sl["within_lo"], sl["within_hi"])],
        "n": sl["studies_within"].to_numpy(), "p": sl["within_p_boot"].to_numpy()}),
        "B. within-study slopes (bootstrap over studies)"))

    rn = pd.read_csv(res_dir / "within_ranking_null.csv")
    out.append(_adjust(pd.DataFrame({
        "test": "ridge pair ordering, " + rn["target"].map(TARGET_LABEL),
        "effect": [f"{100 * o:.1f} % correct vs null 95th pct {100 * q:.1f} %" for o, q in
                   zip(rn["observed"], rn["null_95th"])],
        "n": rn["n_perm"].to_numpy(), "p": rn["p_value"].to_numpy()}),
        "C. within-study ranking (permutation)"))

    nl = pd.read_csv(res_dir / "crossstudy_null_R2.csv")
    ns = pd.read_csv(res_dir / "crossstudy_null_summary.csv")
    sd = nl.groupby(["target", "model"])["R2_shuffled"].std().rename("null_sd").reset_index()
    ns = ns.merge(sd, on=["target", "model"])
    z = (ns["observed_R2_repeat0"] - ns["null_mean"]) / ns["null_sd"]
    d = _adjust(pd.DataFrame({
        "test": ns["model"] + ", " + ns["target"].map(TARGET_LABEL),
        "effect": [f"R2 {o:+.3f} vs null max {mx:+.3f}" for o, mx in zip(ns["observed_R2_repeat0"], ns["null_max"])],
        "n": ns["n_perm"].to_numpy(), "p": ns["p"].to_numpy()}),
        "D. cross-study R2 vs shuffled target (permutation)")
    d["z_vs_null"] = z.to_numpy()
    d["p_normal_approx"] = norm.sf(z.to_numpy())
    d["p_normal_approx_holm"] = holm(d["p_normal_approx"])
    out.append(d)
    return pd.concat(out, ignore_index=True)
