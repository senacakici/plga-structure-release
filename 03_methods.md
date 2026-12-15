# Stage 3: research questions and methods

*Structure–Release Relationships and Machine Learning Limitations in Biodegradable PLGA Microparticles*

Sena Çakıcı · December 2026 · code: `src/plga_release/`, `run_crossstudy.py`, `run_within.py`, `run_unitcheck.py`

The project is not a search for the highest R². It asks three questions of the Bao et al. (2025) dataset
([doi:10.1038/s41597-025-04621-9](https://doi.org/10.1038/s41597-025-04621-9)) and answers each with the simplest
method that can.

1. **Prediction across publications.** Can recorded polymer, particle and drug properties predict release at day 1,
   release at day 7 and t50 for formulations from studies the model has not seen?
2. **Relationships inside publications.** Within one study, where laboratory, protocol and analytics are shared, how
   do polymer molecular weight, particle size, lactide:glycolide ratio and drug loading go with release, and do these
   within-study relationships agree with the pooled ones?
3. **A possible time-unit inconsistency in the literature.** Do the targets reported by
   [Sharma 2026](https://doi.org/10.3390/pharmaceutics18070805) for this dataset correspond to time in hours, as the
   paper states, or to time in days, as the file stores it?

## 1. Targets

| Target | Definition | Formulations / studies |
|---|---|---|
| Release at day 1 | linear interpolation between neighbouring measurements | 321 / 113 |
| Release at day 7 | same; missing when the curve ends before day 7 | 308 / 106 |
| log10 t50 | first crossing of 50 % of the drug load, linear interpolation | 321 / 113 |
| Release at day 30 (secondary) | same; only 128 slow curves reach day 30 | 128 / 50 |

**t50 check.** For every one of the 321 curves the 50 % crossing lies between two measured points: no curve is
already above 50 % at its first point, none falls back below 50 % after crossing, and the first and last upward
crossings agree. In 27 curves the bracketing interval is wider than t50 itself (coarse sampling); the models are
re-run without them as a sensitivity check (`t50_diagnostics.csv`).

## 2. Features

All enter on the formulation level (one row per formulation; the release points of a curve are never separate rows).

| Set | Variables |
|---|---|
| Design | log10 polymer MW; MW type reported (Mn, unspecified; Mw is the reference); LA:GA ratio; emulsion method (S/O/W, W/O/W; O/W reference; the single S/W/O/W counted as W/O/W); log10 drug:polymer ratio; log10(1 + solubility-enhancer %) |
| Characterisation | log10 particle size; drug loading (%); encapsulation efficiency (%) |
| Drug (from SMILES, RDKit) | log10 molecular weight, Crippen logP, TPSA, H-bond donors, H-bond acceptors |

Four sets are compared: design, design + drug, design + characterisation, design + characterisation + drug. Design
variables are chosen before manufacture; characterisation variables are measured on the particles and are partly
outcomes of the same unrecorded process conditions that shape release. Comparing the sets tells how much of the
predictable signal is available before particles are made.

## 3. Leakage controls

- **Grouping by study.** Every split keeps whole studies together. Studies that report the same experiment are
  merged into one validation group. A search across studies flagged five same-drug pairs (`near_duplicate_pairs.csv`):
  four with near-identical curves (RMS difference < 0.02 over at least five common points; camptothecin, cannabidiol,
  dexamethasone, risperidone), which are merged, giving 109 groups from 113 DOIs; and one dexamethasone pair with
  identical recorded features but t50 of 4.5 and 56.4 days, which are different experiments and stay separate.
- **Inside the folds only.** Scaling, the ridge penalty (chosen by grouped five-fold cross-validation within the
  training studies) and the baseline mean or median are fitted on the training part of each split.
- **No tuning on test data.** Random forest (500 trees, minimum 3 samples per leaf, 50 % of features per split) and
  XGBoost (300 trees, depth 3, learning rate 0.05, subsample and column fraction 0.8) use settings fixed before
  any result was seen.
- **Asserted.** The code checks for every split that no group appears on both sides.

## 4. Question 1: cross-study prediction

Models: mean and median predictors (baselines), linear regression, ridge regression, random forest and XGBoost.
Validation: five-fold cross-validation over validation groups, repeated ten times with different group assignments;
MAE, RMSE and R² on the pooled out-of-fold predictions of each repeat, reported as mean ± SD over repeats.
Supporting analyses on the full feature set:

- leave-one-study-out validation (the strictest split);
- a random five-fold split that ignores studies, reported only to measure how much a leaky split inflates scores;
- two synthetic targets with known structure, run through the same code: a linear signal in the features (the
  grouped split should recover it) and a random offset per study with no feature signal (a leaky split should appear
  to predict it, the grouped split should not);
- a null distribution of R² from 100 runs with the target shuffled across formulations;
- permutation importance on held-out folds for ridge and random forest (increase in MAE when a feature, or the
  block of one-hot columns of a categorical variable, is shuffled within the test fold);
- t50 without the 27 coarsely bracketed curves;
- release at day 30, reported separately because it describes only slow formulations.

## 5. Question 2: within-study relationships

- **Strictly matched pairs.** Two formulations of the same study, drug and emulsion method (and the same
  solubility-enhancer concentration in the release medium, the only recorded property of the medium) that differ
  in one design variable (polymer MW, LA:GA ratio or drug:polymer ratio) by more than 5 % while every other design
  variable agrees within 1 %. For particle size, all design variables must agree. Characterisation variables may
  still differ and are reported. A sensitivity set keeps only pairs whose other characterisation variables changed by
  less than about 20 %. Each study counts once: its direction is the median sign of its pairs, and directions are
  compared across studies with a two-sided sign test.
- **LA:GA ratio.** Strict matching leaves one pair, because commercial PLGA grades rarely share a molecular weight
  across ratios. Pairs with MW allowed to differ are listed as confounded and descriptive.
- **Pooled versus within-study slopes.** Least-squares slope of each target on each variable across all formulations,
  and after removing each study's mean from both variables (studies in which the variable varies), with 95 % intervals
  from 2000 bootstrap resamples of studies.
- **Within-study prediction.** Features and targets are centred on their study mean; ridge regression and random
  forest predict each formulation's deviation from its study mean in studies left out of training (studies with at
  least two formulations, grouped five-fold, ten repeats). Metrics: R² and MAE of the deviations, and the share of
  within-study formulation pairs whose order (which one releases more) is predicted correctly, where chance is 50 %.
  This is a relative prediction: it uses the held-out study's own mean.

None of these analyses supports a causal statement unless the other variables are held constant, and even then
unrecorded process changes can accompany the compared variable.

**Multiple comparisons.** Tests are grouped into families by research question (matched-pair sign tests;
within-study slopes, with a two-sided bootstrap p-value from the same 2000 resamples as the interval; within-study
ranking permutations; cross-study R² against the shuffled-target null; the tight-subset sensitivity set). Within each
family, p-values are adjusted with Holm's method (family-wise error rate) and the Benjamini–Hochberg procedure (false
discovery rate), in `multiplicity.py` (added at Stage 6, after the Stage 4–5 results had been seen; the families
follow the analyses as they were specified here, and no test was added or dropped).

## 6. Question 3: time unit

The public code of Sharma et al. (MIT licence; https://github.com/aryanpshah/plga-microparticle-release-ml, commit
6a42ebe, read, not run) is re-implemented in `unitcheck.py` and applied to the dataset with time as stored (days) and
converted to hours. The reported burst, Peppas n and K statistics and the share of profiles spanning "14–56 h" are
compared with both. The burst at 24 h is also recomputed with the PCHIP interpolation described in the paper's text.
The paper's supplementary files could not be downloaded from this environment (the publisher's site was blocked).

## 7. What is new here and what is not

Already shown in the literature: low cross-study predictability and a large between-study variance share for
Korsmeyer–Peppas and burst targets ([Sharma 2026](https://doi.org/10.3390/pharmaceutics18070805)); moderate
correlations for early release from formulation descriptors with drug-grouped validation
([Robles 2026](https://doi.org/10.1016/j.ijpharm.2026.126922)); qualitative effects of composition, molecular weight,
size and loading ([Makadia 2011](https://doi.org/10.3390/polym3031377)). This project contributes: release at fixed
days and t50 under study-grouped validation with duplicate-merged groups, baselines and synthetic controls; the split
between design and characterisation variables; matched-pair and within-study analyses that separate laboratory
differences from formulation differences; and an independent check of a published target definition.
