# Stage 2: data and feasibility inspection (PLGA machine-learning project)

Sena Çakıcı · December 2026 · code: `run_inspection.py` and `src/plga_release/` · tables: `data/inspection/` ·
figure: `figures/fig1_data_overview.png`

**Verdict: feasible with a narrow, honest scope.** The file supports models of release at day 1 and day 7 and of t50
for all or nearly all 321 formulations from 113 studies, validated by holding out whole studies. Release at day 30 can
be computed for only 128 curves, which are systematically the slow ones. About two thirds of the variance of every
target lies between studies, and the variables the brief asks about (lactide:glycolide ratio, molecular weight, method)
rarely vary inside a study, so modest cross-study accuracy and mostly between-study importances are the realistic
outcome.

## 1. What the file contains

`mp_dataset_initial.xlsx` ([Bao 2025](https://doi.org/10.1038/s41597-025-04621-9); data
[doi:10.17632/zzvtdrcy76.2](https://doi.org/10.17632/zzvtdrcy76.2), CC BY 4.0) has 4913 rows, one per release
measurement, for 321 formulations. Every column except time and release is constant within a formulation (checked on
load). Units follow the dataset paper: kDa, µm, %, days and fraction of drug load.

| Quantity | Value | Source |
|---|---|---|
| Formulations / studies (DOIs) / drug names / distinct SMILES | 321 / 113 / 89 / 88 | load; `formulations.csv` |
| Points per curve, median (range) | 13 (5–48) | `curve_qc_summary.csv` |
| Last sampling day, median (range) | 28.0 (3.0–237.7) | `curve_qc_summary.csv` |
| Formulations per study, median (max); studies with one formulation | 2 (19); 56 | load |
| Emulsion method O/W, S/O/W, W/O/W, S/W/O/W | 204, 74, 42, 1 | load |
| LA:GA ratio 1.0 (50:50), 3.0 (75:25), other | 227, 85, 9 | load |

Dexamethasone and betamethasone share one SMILES string because stereochemistry is not encoded, so their computed
descriptors are identical. Rhodamine B, a dye, appears as a model compound.

## 2. Missing values and reporting

Recorded features are complete except polymer molecular weight: weight-average Mw is missing for 40.8 % of
formulations, number-average Mn for 94.7 %, and dispersity (PDI) for 96.0 % (`missingness.csv`). Every formulation has
at least one molecular-weight value. Taking Mw first, then Mn, then the unspecified value (the dataset paper's rule)
gives 190 Mw, 4 Mn and 127 unspecified values. Because Mw and Mn of one polymer differ by the dispersity, the type is
kept as a separate indicator. PDI cannot be used.

Drug loading agrees with the recorded drug:polymer ratio and encapsulation efficiency (expected loading
100·r·EE/(1 + r·EE)) to a median of 0.51 percentage points; 18 formulations differ by more than 5 points, probably
because some papers define loading differently (`loading_consistency.csv`). They are flagged, not corrected.

## 3. Release curves

All 321 curves contain at least five points, release above 60 % and a duration of at least three days, as the inclusion
rules require. Digitisation leaves small artefacts: 112 curves decrease at least once, but only 7 by more than 0.05;
52 curves exceed a fraction of 1 somewhere, only 6 above 1.05, and the largest value is 1.08; 4 curves contain
duplicated time stamps (`curve_qc_summary.csv`). Values are used as reported; duplicated time stamps are averaged.

## 4. Targets

Release at a fixed day is read by linear interpolation between neighbouring measurements and left missing outside the
measured range; t50 is the first crossing of 50 % of the drug load (`src/plga_release/targets.py`).

| Target | Formulations | Studies | Median (IQR) |
|---|---|---|---|
| Release at day 1 | 321 | 113 | 0.157 (0.049–0.353) |
| Release at day 7 | 308 | 106 | 0.503 (0.233–0.719) |
| Release at day 30 | 128 | 50 | 0.829 (0.662–0.935) |
| t50 (days), modelled as log10 | 321 | 113 | 6.6 (2.5–14.8) |

Source: `target_coverage.csv` (log10 values converted to days for the last row).

**Day 30 is selected on the outcome.** Curves that reach day 30 have a median t50 of 16.1 days against 5.0 days for
those that end earlier, and a median day-1 release of 0.09 against 0.21 (Mann–Whitney p < 0.001;
`day30_selection_check.csv`). Release usually stops being measured once it has levelled off, so the missing day-30
values are missing because release was fast. A day-30 model can only speak for slow formulations.

## 5. Study structure and leakage risks

Of the 57 studies with at least two formulations, the lactide:glycolide ratio varies in 5, the emulsion method in 4,
the drug in 5 and the solubility-enhancer concentration in none; polymer molecular weight varies in 19, drug:polymer
ratio in 29, particle size in 55, and drug loading and encapsulation efficiency in all 57
(`within_study_variation.csv`). The effects of composition, method and release medium can therefore be learned only
from differences between studies, which also differ in everything that is not recorded.

Study identity explains 60 to 68 % of the variance of each target (one-way random-effects ICC(1) over studies with at
least two formulations: day 1, 0.675; day 7, 0.601; day 30, 0.602; log10 t50, 0.623; `between_study_share_icc.csv`).

Two pairs of formulations have identical recorded features in different papers (`duplicate_feature_vectors.csv`). A
risperidone pair (doi:10.3109/03639045.2016.1143952 and doi:10.1007/s11095-015-1731-1) also has almost identical curves
(t50 18.0 and 18.4 days), most likely one formulation reported twice; the two papers must sit in the same validation
group. A dexamethasone pair (doi:10.1016/j.ejpb.2023.08.006 and doi:10.1016/j.ijpharm.2012.04.053) has identical
features but t50 of 4.5 and 56.4 days, a direct illustration that the recorded features do not determine release.

## 6. Associations (descriptive only)

Spearman correlations were computed pooled over all formulations and within studies, after centring both variables on
their study mean (`associations_spearman.csv`). Several pooled associations vanish or reverse within studies:

| Feature vs day-1 release | Pooled ρ (n = 321) | Within-study ρ (studies) |
|---|---|---|
| Encapsulation efficiency | −0.42 | −0.03 (57) |
| Drug loading | −0.26 | +0.15 (57), p = 0.017 |
| Drug:polymer ratio | −0.12 | +0.24 (29), p = 0.001 |
| Particle size | −0.11 | −0.15 (55), p = 0.016 |
| Polymer molecular weight | −0.22 | −0.08 (19) |

Within studies, more drug goes with more early release and larger particles with less, in the directions expected from
the literature ([Makadia 2011](https://doi.org/10.3390/polym3031377);
[Klose 2006](https://doi.org/10.1016/j.ijpharm.2005.07.031) (not read in full)); across studies, the pooled signs say
more about which laboratories made which particles. Polymer molecular weight goes with slower release both pooled and
within studies for the later targets (day 7: ρ = −0.31 pooled, −0.37 within 19 studies; log10 t50: +0.26 pooled,
+0.36 within). With 80 tests these are screening results, not effects.

## 7. Check of a published analysis

Release at 24 h (day 1) has a mean of 0.218 and is at least 0.20 in 135 of 321 formulations. Read at t = 24 in the
file's unit (days), with the last value held for curves that end earlier, release has a mean of 0.811, SD 0.197, and is
at least 0.20 in 316 of 321 (98.4 %) (`time_unit_check.csv`). The second set of numbers matches the "24-hour burst"
reported by [Sharma 2026](https://doi.org/10.3390/pharmaceutics18070805) to every digit given, which suggests that
analysis read days as hours. Its release exponent n does not depend on the time unit; its rate constant K and burst
results would.

## 8. Consequences for Stage 3

- Primary targets: release at day 1 and day 7 and log10 t50. Day-30 release only as a secondary target, reported for
  the slow-formulation subset it represents.
- Validation by study (DOI): grouped cross-validation with the risperidone pair in one group, all preprocessing inside
  the folds, and mean and median predictors as baselines.
- Two feature sets to compare: design variables only (polymer molecular weight and its type, LA:GA, method,
  drug:polymer ratio, solubility enhancer, drug descriptors) and design plus characterisation (adding particle size,
  drug loading, encapsulation efficiency), because the last three are measured outcomes of manufacturing.
- Importance by permutation on held-out studies, read together with the within-study associations above.
