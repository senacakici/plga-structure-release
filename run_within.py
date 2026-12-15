"""Research question 2: structure–property–release relationships inside single studies.

    python run_within.py

Writes data/results/within_*.csv (about 3 minutes).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from plga_release import data as D, features as F, targets as T, within as W


def main():
    out = ROOT / "data" / "results"
    out.mkdir(parents=True, exist_ok=True)
    long = D.load_long()
    form = D.formulations(long)
    tg = T.targets(long)

    pairs = W.matched_pairs(form, tg)
    lag = W.relaxed_lag_pairs(form, tg)
    pairs.to_csv(out / "within_matched_pairs.csv", index=False)
    lag.to_csv(out / "within_lag_pairs_relaxed.csv", index=False)
    summ = pd.concat([W.pair_summary(pairs).assign(pair_set="strict"),
                      W.pair_summary(W.tight(pairs)).assign(pair_set="strict, size and loading within 20 %"),
                      W.pair_summary(lag).assign(pair_set="LA:GA with MW free (confounded)")])
    summ.to_csv(out / "within_pair_summary.csv", index=False)

    W.pooled_vs_within(form, tg, n_boot=2000).to_csv(out / "within_pooled_vs_within_slopes.csv", index=False)

    Xw = F.build(form)[F.DESIGN + F.CHARACTERISATION]
    wp = []
    for t in ["F_day1", "F_day7", "log10_t50_day"]:
        r = W.within_prediction(Xw, tg[t], form["DOI"], repeats=10)
        r.insert(0, "target", t)
        wp.append(r)
    wp = pd.concat(wp)
    wp.to_csv(out / "within_prediction_all_repeats.csv", index=False)
    g = wp.groupby(["target", "model"])
    s = g[["R2_of_deviations", "MAE_of_deviations", "pair_order_correct"]].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s = s.join(g[["n_formulations", "n_studies", "n_pairs"]].first())
    s.to_csv(out / "within_prediction_summary.csv")
    nulls, coefs = [], []
    for t in ["F_day1", "F_day7", "log10_t50_day"]:
        nulls.append({"target": t, **W.within_ranking_null(Xw, tg[t], form["DOI"], n_perm=100)})
        c = W.within_ridge_coefficients(Xw, tg[t], form["DOI"])
        c.insert(0, "target", t)
        coefs.append(c)
    pd.DataFrame(nulls).to_csv(out / "within_ranking_null.csv", index=False)
    pd.concat(coefs).to_csv(out / "within_ridge_coefficients.csv", index=False)
    print(pd.DataFrame(nulls).round(3).to_string(index=False))
    print(summ.round(3).to_string(index=False))
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
