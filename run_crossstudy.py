"""Research question 1: cross-study prediction of release at day 1 and day 7 and of t50.

    python run_crossstudy.py [--repeats 10] [--fast] [--steps main day30 schemes bracketed importance controls null nullsummary]

Writes data/results/crossstudy_*.csv and out-of-fold predictions. Takes about 40 minutes on a
two-core machine (about 4 minutes with --fast, which skips the null distributions and uses 3 repeats).
Each step writes its own files, so an interrupted run can be resumed with --steps.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from plga_release import crossstudy as C, data as D, features as F, groups as G, targets as T

STEPS = ["main", "day30", "schemes", "bracketed", "importance", "controls", "null", "nullsummary"]
TARGETS = {"F_day1": "release at day 1", "F_day7": "release at day 7", "log10_t50_day": "log10 t50 (days)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--steps", nargs="+", default=STEPS, choices=STEPS)
    a = ap.parse_args()
    run = set(a.steps)
    reps = 3 if a.fast else a.repeats
    out = ROOT / "data" / "results"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    long = D.load_long()
    form = D.formulations(long)
    tg = T.targets(long)
    pairs = G.near_duplicates(form, long)
    grp = G.validation_groups(form, pairs)
    pairs.to_csv(out / "near_duplicate_pairs.csv", index=False)
    grp.to_frame().join(form["DOI"]).to_csv(out / "validation_groups.csv")
    T.t50_diagnostics(long).to_csv(out / "t50_diagnostics.csv")
    Xall = F.build(form)
    Xall.to_csv(out / "feature_matrix.csv")
    print(f"{len(form)} formulations, {grp.nunique()} validation groups ({form['DOI'].nunique()} DOIs)")

    # 1. all targets x feature sets x models, grouped 5-fold repeated
    allres, summ, oof_rows = [], [], []
    for t, tlabel in (TARGETS.items() if "main" in run else []):
        ok = tg[t].notna().to_numpy()
        y, g = tg[t].to_numpy()[ok], grp.to_numpy()[ok]
        for fs, cols in F.FEATURE_SETS.items():
            X = Xall[cols].to_numpy()[ok]
            res, oof = C.evaluate(X, y, g, C.models(), repeats=reps, keep_oof=(fs == "design+char+drug"))
            res.insert(0, "feature_set", fs); res.insert(0, "target", t)
            allres.append(res)
            s = C.summarise(res).reset_index(); s.insert(0, "feature_set", fs); s.insert(0, "target", t)
            s["n_formulations"], s["n_groups"] = len(y), len(np.unique(g))
            summ.append(s)
            for (m, r), p in oof.items():
                if r == 0:
                    oof_rows.append(pd.DataFrame({"fid": tg.index[ok], "target": t, "model": m, "observed": y,
                                                  "predicted": p, "group": g}))
        print(f"  {t}: done ({time.time() - t0:.0f} s)")
    if "main" in run:
        pd.concat(allres).to_csv(out / "crossstudy_all_repeats.csv", index=False)
        pd.concat(summ).to_csv(out / "crossstudy_summary.csv", index=False)
        oof_all = pd.concat(oof_rows)
        oof_all.to_csv(out / "crossstudy_oof_predictions.csv", index=False)
        C.error_by_condition(oof_all[oof_all["model"].isin(["mean", "random forest", "ridge"])], form,
                             Xall[F.FEATURE_SETS["design+char+drug"]], grp).to_csv(
            out / "crossstudy_error_by_condition.csv", index=False)

    # 2. secondary target: day 30 (slow-formulation subset only)
    ok = tg["F_day30"].notna().to_numpy()
    s30 = []
    for fs, cols in (F.FEATURE_SETS.items() if "day30" in run else []):
        res, _ = C.evaluate(Xall[cols].to_numpy()[ok], tg["F_day30"].to_numpy()[ok], grp.to_numpy()[ok],
                            C.models(), repeats=reps)
        s = C.summarise(res).reset_index(); s.insert(0, "feature_set", fs)
        s["n_formulations"], s["n_groups"] = int(ok.sum()), grp[ok].nunique()
        s30.append(s)
    if s30:
        pd.concat(s30).to_csv(out / "crossstudy_day30_secondary.csv", index=False)
        print(f"  day 30: done ({time.time() - t0:.0f} s)")

    # 3. validation schemes compared on the full feature set: leave-one-study-out and leaky random split
    cols = F.FEATURE_SETS["design+char+drug"]
    sch = []
    for t in (TARGETS if "schemes" in run else []):
        ok = tg[t].notna().to_numpy()
        X, y, g = Xall[cols].to_numpy()[ok], tg[t].to_numpy()[ok], grp.to_numpy()[ok]
        for scheme, r in [("leave one study out", 1), ("random 5-fold (leaky)", reps)]:
            res, _ = C.evaluate(X, y, g, C.models(), scheme=scheme, repeats=r)
            s = C.summarise(res).reset_index(); s.insert(0, "scheme", scheme); s.insert(0, "target", t)
            sch.append(s)
    if sch:
        pd.concat(sch).to_csv(out / "crossstudy_validation_schemes.csv", index=False)
        print(f"  schemes: done ({time.time() - t0:.0f} s)")

    # 4. sensitivity: t50 without poorly bracketed crossings
    if "bracketed" in run:
        diag = T.t50_diagnostics(long)
        good = (diag["bracket_width_over_t50"] <= 1).reindex(tg.index).to_numpy()
        res, _ = C.evaluate(Xall[cols].to_numpy()[good], tg["log10_t50_day"].to_numpy()[good], grp.to_numpy()[good],
                            C.models(), repeats=reps)
        s = C.summarise(res).reset_index(); s["n_formulations"] = int(good.sum())
        s.to_csv(out / "crossstudy_t50_well_bracketed.csv", index=False)

    # 5. permutation importance (held-out folds) for ridge and random forest, full feature set
    imp = []
    for t in (TARGETS if "importance" in run else []):
        ok = tg[t].notna().to_numpy()
        X, y, g = Xall[cols].to_numpy()[ok], tg[t].to_numpy()[ok], grp.to_numpy()[ok]
        for name in ["ridge", "random forest"]:
            pi = C.permutation_importance_grouped(X, y, g, C.models()[name], cols, F.BLOCKS, repeats=min(reps, 5))
            pi = pi.reset_index(); pi.insert(0, "model", name); pi.insert(0, "target", t)
            imp.append(pi)
    if imp:
        pd.concat(imp).to_csv(out / "crossstudy_permutation_importance.csv", index=False)
        print(f"  importance: done ({time.time() - t0:.0f} s)")

    # 6. synthetic controls: what the grouped and the random split recover
    ctrl = []
    X = Xall[cols].to_numpy()
    for lab, ys in (C.synthetic_controls(X, grp.to_numpy()).items() if "controls" in run else []):
        for scheme in ["grouped 5-fold", "random 5-fold (leaky)"]:
            res, _ = C.evaluate(X, ys, grp.to_numpy(), {k: C.models()[k] for k in ["mean", "ridge", "random forest"]},
                                scheme=scheme, repeats=3)
            s = C.summarise(res).reset_index(); s.insert(0, "scheme", scheme); s.insert(0, "control", lab)
            ctrl.append(s)
    if ctrl:
        pd.concat(ctrl).to_csv(out / "crossstudy_synthetic_controls.csv", index=False)
        print(f"  controls: done ({time.time() - t0:.0f} s)")

    # 7. null distribution of R2 under a shuffled target (random forest and ridge), full feature set
    if "null" in run and not a.fast:
        nulls = []
        for t in TARGETS:
            ok = tg[t].notna().to_numpy()
            X, y, g = Xall[cols].to_numpy()[ok], tg[t].to_numpy()[ok], grp.to_numpy()[ok]
            for name in ["ridge", "random forest"]:
                r2 = C.null_distribution(X, y, g, C.models()[name], n_perm=100)
                nulls.append(pd.DataFrame({"target": t, "model": name, "R2_shuffled": r2}))
        pd.concat(nulls).to_csv(out / "crossstudy_null_R2.csv", index=False)
        print(f"  null: done ({time.time() - t0:.0f} s)")
    if "nullsummary" in run and (out / "crossstudy_null_R2.csv").exists():
        C.null_summary(pd.read_csv(out / "crossstudy_null_R2.csv"), pd.read_csv(out / "crossstudy_all_repeats.csv")
                       ).to_csv(out / "crossstudy_null_summary.csv", index=False)
    print(f"finished in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
