"""Stage 2: data and feasibility inspection of the PLGA microparticle release dataset.

    python run_inspection.py

Writes
    data/processed/formulations.csv      one row per formulation: features, targets, curve QC
    data/processed/release_long.csv      cleaned long table (one row per measurement)
    data/inspection/*.csv                missingness, coverage, selection, within-study variation,
                                         duplicates, time-unit check, associations, between-study share
    figures/fig1_data_overview.png
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plga_release import data as D, inspection as I, targets as T
from plga_release.figures import fig_data_overview


def main():
    proc, ins, fig = ROOT / "data" / "processed", ROOT / "data" / "inspection", ROOT / "figures"
    for p in (proc, ins, fig):
        p.mkdir(parents=True, exist_ok=True)

    long = D.load_long()
    form = D.formulations(long)
    tg = T.targets(long)
    long.to_csv(proc / "release_long.csv", index=False)
    form.join(tg).to_csv(proc / "formulations.csv")

    cov = I.coverage(form, tg)
    var = I.within_study_variation(form)
    assoc = I.associations(form, tg)
    unit_summary, unit_per = I.time_unit_check(long)
    I.missingness(form).to_csv(ins / "missingness.csv")
    cov.to_csv(ins / "target_coverage.csv", index=False)
    I.selection_check(form, tg).to_csv(ins / "day30_selection_check.csv", index=False)
    var.to_csv(ins / "within_study_variation.csv")
    I.duplicate_features(form, tg).to_csv(ins / "duplicate_feature_vectors.csv")
    unit_summary.to_csv(ins / "time_unit_check.csv", index=False)
    assoc.to_csv(ins / "associations_spearman.csv", index=False)
    I.between_study_share(form, tg).to_csv(ins / "between_study_share_icc.csv", index=False)
    I.loading_consistency(form).to_csv(ins / "loading_consistency.csv")
    I.curve_qc_summary(form).to_csv(ins / "curve_qc_summary.csv")

    f = fig_data_overview(long, form, tg, cov, var, assoc, unit_per)
    f.savefig(fig / "fig1_data_overview.png")
    plt.close(f)
    print(f"{len(form)} formulations, {form['DOI'].nunique()} studies, {len(long)} measurements")
    print(cov.to_string(index=False))


if __name__ == "__main__":
    main()
