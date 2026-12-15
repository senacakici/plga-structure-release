"""Figures 2-4 and the summary figure from data/results/ (figure 1 is written by run_inspection.py).

    python make_figures.py

Run after run_crossstudy.py, run_within.py, run_unitcheck.py and run_multiplicity.py. Takes a few seconds.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from plga_release import data as D, figures as FG, targets as T, unitcheck as U


def main(close=True):
    res, out = ROOT / "data" / "results", ROOT / "figures"
    out.mkdir(exist_ok=True)
    long = D.load_long()
    form = D.formulations(long)
    tg = T.targets(long)
    figs = {}

    # Figure 2: cross-study prediction (research question 1)
    summary = pd.read_csv(res / "crossstudy_summary.csv")
    grouped = summary[summary["feature_set"] == "design+char+drug"].assign(scheme="grouped 5-fold")
    schemes = pd.concat([pd.read_csv(res / "crossstudy_validation_schemes.csv"), grouped], ignore_index=True)
    controls = pd.read_csv(res / "crossstudy_synthetic_controls.csv")
    cond = pd.read_csv(res / "crossstudy_error_by_condition.csv")
    figs["fig2_crossstudy.png"] = FG.fig_crossstudy(summary, schemes, controls, cond)

    # Figure 3: within-study relationships (research question 2)
    figs["fig3_within_study.png"] = FG.fig_within(
        pd.read_csv(res / "within_pooled_vs_within_slopes.csv"), pd.read_csv(res / "within_pair_summary.csv"),
        pd.read_csv(res / "within_prediction_summary.csv"), pd.read_csv(res / "within_matched_pairs.csv"), tg, form)

    # Figure 4: time unit of a published burst metric (research question 3)
    per = pd.read_csv(res / "unitcheck_per_formulation.csv", index_col="fid")
    figs["fig4_time_unit.png"] = FG.fig_timeunit(per, tg["F_day1"], U.REPORTED)

    # Summary figure for the one-page summary
    figs["fig_summary.png"] = FG.fig_summary(schemes, pd.read_csv(res / "within_pair_summary.csv"),
                                             pd.read_csv(res / "multiplicity_tests.csv"))

    for name, fig in figs.items():
        fig.savefig(out / name)
        if close:
            plt.close(fig)
    return figs


if __name__ == "__main__":
    main()
