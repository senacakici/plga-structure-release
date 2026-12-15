# Stages 4–5: results and validation

*Structure–Release Relationships and Machine Learning Limitations in Biodegradable PLGA Microparticles*

Sena Çakıcı · December 2026 · every number below is read from a file in `data/results/` written by
`run_crossstudy.py`, `run_within.py`, `run_unitcheck.py` or `run_multiplicity.py`; figures in
`figures/fig2_crossstudy.png`, `figures/fig3_within_study.png` and `figures/fig4_time_unit.png`. Associations are
reported as associations: none of the analyses is an experiment, and none supports a causal statement.

## Summary

1. **Across publications, release is barely predictable from the recorded properties.** With whole studies held
   out, the best model (random forest) explains 13.5 % of the variance of release at day 1, 7.5 % at day 7 and 6.9 %
   of log10 t50, and lowers the mean absolute error of a mean predictor by 6–13 %; the gain is small but exceeds all
   100 runs with a shuffled target (z = 3.7–4.9 against the shuffled-target distribution). Linear regression is worse than the mean in 10 of 12 target × feature-set cells;
   ridge regression is no better than it. Variables fixed before manufacture (polymer MW, LA:GA, method,
   drug:polymer ratio) give no skill at all (R² ≤ 0 for every model); the small gain comes from measured particle
   properties (size, loading, encapsulation efficiency).
2. **The gain is confined to drugs that other studies also used.** For the 98 formulations whose drug appears in a
   training study, R² is 0.34 (day 1), 0.23 (day 7) and 0.20 (t50); for the 223 others it is about 0.
3. **Inside a study, polymer MW is the most robust correlate of release; particle size points the same way less
   firmly.** In strictly matched pairs, a higher polymer MW goes with slower release at day 7 in 12 of 13 studies
   with a direction (p = 0.003; Holm-adjusted over nine tests, 0.031), and the within-study slope for log10 t50 is
   positive (false discovery rate q = 0.038). Larger particles go with slower release at day 1 and day 7 (17 vs 6 and
   18 vs 6 studies, p = 0.035 and 0.023), but these do not survive correction (q = 0.087; Holm 0.18–0.24).
   Drug:polymer ratio has no consistent direction, and the LA:GA ratio cannot be tested within studies.
4. **Inside a study, direction is predictable but size is not.** Models trained on other studies order formulations
   within a held-out study correctly in 62 % of pairs at day 1 and day 7 (ridge; chance 50 %, Holm-adjusted
   permutation p = 0.03), yet their deviations from the study mean have R² ≤ 0.
5. **A published "24-hour burst" for this dataset may be release at day 24.** Every reported burst,
   Peppas K and profile-length statistic of [Sharma 2026](https://doi.org/10.3390/pharmaceutics18070805) is reproduced
   when the stored time (days) is read as hours, and none when it is converted. This is presented as a possible
   methodological inconsistency, not a confirmed error: the paper's supplementary files could not be inspected.

## 1. Cross-study prediction (research question 1)

### 1.1 Main results

Grouped five-fold cross-validation over 109 validation groups (113 DOIs, four duplicate pairs merged), repeated ten
times; MAE, RMSE and R² of the pooled held-out predictions, mean (± SD for R²) over the ten repeats. Day 1 and t50:
321 formulations; day 7: 308 formulations, 102 groups. Source: `crossstudy_summary.csv`.

**Release at day 1 (fraction of load)**

| Model | Design: MAE | RMSE | R² | Design + characterisation: MAE | RMSE | R² |
|---|---|---|---|---|---|---|
| mean | 0.164 | 0.198 | −0.031 ± 0.020 | 0.164 | 0.198 | −0.031 ± 0.020 |
| median | 0.159 | 0.209 | −0.142 ± 0.027 | 0.159 | 0.209 | −0.142 ± 0.027 |
| linear | 0.179 | 0.213 | −0.186 ± 0.056 | 0.163 | 0.202 | −0.073 ± 0.127 |
| ridge | 0.166 | 0.200 | −0.045 ± 0.023 | 0.161 | 0.196 | −0.006 ± 0.061 |
| random forest | 0.163 | 0.200 | −0.047 ± 0.061 | 0.142 | 0.182 | +0.135 ± 0.057 |
| XGBoost | 0.163 | 0.207 | −0.128 ± 0.098 | 0.147 | 0.189 | +0.061 ± 0.050 |

**Release at day 7 (fraction of load)**

| Model | Design: MAE | RMSE | R² | Design + characterisation: MAE | RMSE | R² |
|---|---|---|---|---|---|---|
| mean | 0.236 | 0.277 | −0.048 ± 0.032 | 0.236 | 0.277 | −0.048 ± 0.032 |
| median | 0.237 | 0.278 | −0.056 ± 0.037 | 0.237 | 0.278 | −0.056 ± 0.037 |
| linear | 0.242 | 0.287 | −0.128 ± 0.059 | 0.234 | 0.277 | −0.047 ± 0.094 |
| ridge | 0.237 | 0.279 | −0.063 ± 0.053 | 0.231 | 0.271 | −0.006 ± 0.060 |
| random forest | 0.236 | 0.282 | −0.083 ± 0.042 | 0.225 | 0.266 | +0.037 ± 0.037 |
| XGBoost | 0.246 | 0.298 | −0.214 ± 0.076 | 0.233 | 0.279 | −0.066 ± 0.057 |

**log10 t50 (days)**

| Model | Design: MAE | RMSE | R² | Design + characterisation: MAE | RMSE | R² |
|---|---|---|---|---|---|---|
| mean | 0.432 | 0.544 | −0.025 ± 0.015 | 0.432 | 0.544 | −0.025 ± 0.015 |
| median | 0.426 | 0.548 | −0.039 ± 0.012 | 0.426 | 0.548 | −0.039 ± 0.012 |
| linear | 0.464 | 0.573 | −0.137 ± 0.061 | 0.442 | 0.560 | −0.089 ± 0.124 |
| ridge | 0.434 | 0.546 | −0.031 ± 0.031 | 0.424 | 0.537 | +0.002 ± 0.049 |
| random forest | 0.431 | 0.547 | −0.036 ± 0.070 | 0.407 | 0.519 | +0.069 ± 0.057 |
| XGBoost | 0.456 | 0.582 | −0.176 ± 0.106 | 0.435 | 0.554 | −0.062 ± 0.067 |

An MAE of 0.43 in log10 t50 is a factor of 2.7 on t50 itself; the best model brings it to 0.41, a factor of 2.6.

**Feature sets.** Random-forest R² with design / design + drug / design + characterisation / all four blocks:
day 1 −0.047 / −0.036 / +0.135 / +0.102; day 7 −0.083 / −0.012 / +0.037 / +0.075; t50 −0.036 / −0.026 / +0.069 /
+0.058. Drug descriptors computed from SMILES (molecular weight, logP, polar surface area, H-bond donors and
acceptors) add nothing consistent, and for linear regression they make the error worse (day 1: −0.186 to −0.405),
the sign of a model fitting 88 drug structures that mostly occur in one study each.

**Release at day 30 (secondary).** Only 128 formulations from 48 groups reach day 30, all slow ones; every model is
at or below the mean predictor (best: mean, R² −0.063; random forest −0.063 to −0.217 depending on the feature set;
`crossstudy_day30_secondary.csv`).

### 1.2 Validation checks

| Check | Result | What it shows |
|---|---|---|
| Leave one study out (all features) | RF R² 0.102 / 0.102 / 0.050 (day 1 / day 7 / t50); ridge 0.002 / 0.040 / −0.013 | The strictest split gives the same picture as grouped five-fold |
| Random split ignoring studies (leaky) | RF R² 0.413 / 0.440 / 0.340; XGBoost 0.412 / 0.435 / 0.331 | Ignoring studies raises R² by about 0.3: formulations of one study resemble each other, and a model that has seen a study's other formulations recognises the study |
| t50 without the 27 coarsely bracketed curves | RF R² 0.000 ± 0.047 (294 formulations); mean −0.045 | Low t50 skill is not caused by interpolation error in coarse curves |
| Synthetic linear signal in the features (ceiling R² ≈ 0.6) | grouped split: ridge 0.603, RF 0.501; random split: ridge 0.601, RF 0.523 | When the features carry a signal, the grouped pipeline recovers it; low skill on the real targets is not a pipeline failure |
| Synthetic study offset only (no feature signal) | grouped split: ridge −0.034, RF −0.207; random split: RF 0.352 | A random split "predicts" a pure laboratory effect with R² 0.35, close to what it reports for the real targets; the grouped split does not |
| Target shuffled across formulations, 100 times (all features, first fold assignment) | RF observed 0.102 / 0.075 / 0.066 vs null 95th percentile −0.017 / −0.024 / −0.019 and maximum −0.001 / 0.016 / 0.010 (p = 0.01 each, the smallest possible; z = 4.9 / 4.0 / 3.7); ridge p = 0.40 / 0.01 / 0.02 | The random-forest gain is small but not chance; ridge at day 1 is indistinguishable from chance (multiplicity: section 3) |

`crossstudy_validation_schemes.csv`, `crossstudy_t50_well_bracketed.csv`, `crossstudy_synthetic_controls.csv`,
`crossstudy_null_R2.csv`, `crossstudy_null_summary.csv`.

### 1.3 Why the skill is low, and where the features carry information

- **Study identity dominates.** In Stage 2, the study explained 60–68 % of the variance of each target. Many of the
  conditions that differ between laboratories are not in the dataset (release medium composition, temperature,
  agitation, sampling and assay method, polymer end group, particle porosity, solvent-removal conditions), or do not
  vary within studies (LA:GA ratio, emulsion method). A model that holds out studies has to predict this
  between-laboratory part from the recorded variables, and they do not contain it.
- **What is known before manufacture does not transfer.** The design block gives R² ≤ 0 for every model and
  target. Measured particle properties help a little, but they are outcomes of the same unrecorded process
  conditions that shape release, so they serve as indicators of the process more than as design levers.
- **Known drugs, not nearby formulations.** Splitting held-out formulations by whether their drug occurs in a
  training study (random forest, all features, first fold assignment; `crossstudy_error_by_condition.csv`):

  | Target | Drug seen (n = 98, 11 drugs): MAE / R² | Drug unseen (n = 223, 210 at day 7): MAE / R² | Mean predictor R², seen / unseen |
  |---|---|---|---|
  | Release at day 1 | 0.131 / 0.343 | 0.154 / −0.030 | −0.010 / −0.041 |
  | Release at day 7 | 0.203 / 0.232 | 0.226 / −0.002 | −0.029 / −0.058 |
  | log10 t50 | 0.373 / 0.195 | 0.409 / −0.001 | −0.010 / −0.023 |

  Dexamethasone alone contributes 33 of the 98. Splitting instead by distance to the nearest training formulation in
  feature space gives no consistent pattern (far tercile, day 7: R² −0.27; middle: +0.16). So the recorded
  properties inform about release mainly when the same drug has been seen in another laboratory; similarity of the
  polymer and particle descriptors alone does not.
- **Model complexity is not the limit.** Linear regression is worse than the mean in 10 of the 12 set × target cells
  (at day 7 with characterisation variables it equals or slightly beats it: −0.047 and −0.016 vs −0.048); ridge
  shrinks to the mean; random forest gains little; XGBoost, with fixed settings, is worse than random forest
  throughout. Under a random split both tree models reach R² ≈ 0.4, so they can fit the structure of the data; what
  they cannot do is carry it to a new laboratory. A larger model would only fit the study-specific part better.
- **What the models use.** Permutation importance on held-out folds (increase in MAE when one feature, or the block of
  one-hot columns of a categorical variable, is shuffled within the test fold; all features, 5 repeats;
  `crossstudy_permutation_importance.csv`). For random forest the largest increases are encapsulation efficiency
  (day 1: +0.014; t50: +0.025) and polymer MW (day 7: +0.015; t50: +0.021); particle size follows at day 1 (+0.004).
  Ridge ranks encapsulation efficiency and polymer MW first as well, except at day 7, where the drug's molecular
  weight comes first (+0.025 ± 0.009). All increases are small next to the MAE itself (0.14–0.41).
  Encapsulation efficiency is informative across studies but not within them: its Spearman correlation with day-1
  release is −0.42 pooled and −0.03 within studies (Stage 2, `data/inspection/associations_spearman.csv`). It marks
  which laboratory, drug and process a formulation came from rather than acting as a setting that changes release
  when it varies inside one study. A plausible reading, not tested here, is that a drug that stays out of the
  external water phase during emulsification is both well encapsulated and slow to leave the particle. Polymer MW is
  the one variable that ranks high across studies and also holds within them (section 2).

## 2. Relationships inside publications (research question 2)

### 2.1 Strictly matched pairs

Two formulations of one study with the same drug and emulsion method, differing in one design variable by more
than 5 % while every other design variable agrees within 1 % (polymer MW, LA:GA ratio, drug:polymer ratio and the
solubility-enhancer concentration of the release medium, the only recorded property of the medium; for particle size,
all of them agree). Each study counts once, by the median direction of its pairs; two-sided sign test across studies.
Source: `within_pair_summary.csv`, `within_matched_pairs.csv`.

| Variable (higher value) | Pairs / studies | Day 1: slower vs faster (p) | Day 7: slower vs faster (p) | t50: longer vs shorter (p) |
|---|---|---|---|---|
| Polymer MW | 75 / 14 | 8 vs 5 (0.58) | **12 vs 1 (0.003)** | **10 vs 2 (0.039)** |
| Particle size | 276 / 27 | **17 vs 6 (0.035)** | **18 vs 6 (0.023)** | 17 vs 8 (0.11) |
| Drug:polymer ratio | 307 / 26 | 8 vs 17 (0.11) | 10 vs 14 (0.54) | 10 vs 16 (0.33) |
| LA:GA ratio | 1 / 1 | not testable | not testable | not testable |

Ties (studies whose pairs split evenly) are left out of the sign test. After Holm adjustment over the nine tests,
only polymer MW vs release at day 7 remains below 0.05 (0.031); the size results have q = 0.087 (section 3). In the strict pairs the measured
characterisation variables may still differ. Keeping only pairs whose size and loading changed by less than 20 %
leaves 27 MW pairs in 7 studies (day 7: 6 vs 1, p = 0.125; t50: 6 vs 1, p = 0.125) and 172 size pairs in 23 studies
(day 7: 13 vs 6, p = 0.17): the same directions with less power. LA:GA ratio with MW allowed to differ (13 pairs,
5 studies) gives mixed directions (day 7: 3 vs 2) and is confounded with MW.

### 2.2 Pooled versus within-study slopes

Least-squares slope of each target on each variable across all formulations (pooled), and after subtracting each
study's mean from both (within), in studies where the variable varies; 95 % intervals from 2000 bootstrap resamples
of studies. Source: `within_pooled_vs_within_slopes.csv`.

| Variable | Target | Pooled slope [95 % CI] | Within-study slope [95 % CI] (studies) |
|---|---|---|---|
| log10 polymer MW | day 7 | −0.253 [−0.385, −0.126] | −0.336 [−0.613, −0.044] (19) |
| log10 polymer MW | log10 t50 | +0.385 [0.123, 0.680] | +0.442 [0.145, 0.773] (19) |
| log10 polymer MW | day 1 | −0.115 [−0.230, −0.010] | −0.042 [−0.141, 0.065] (19) |
| log10 particle size | day 1 | −0.085 [−0.155, −0.006] | −0.092 [−0.182, 0.033] (55) |
| log10 particle size | day 7 | −0.049 [−0.147, 0.049] | −0.175 [−0.286, −0.040] (53) |
| log10 drug:polymer | day 1 | −0.030 [−0.090, 0.043] | +0.099 [−0.026, 0.189] (28) |
| log10 drug:polymer | log10 t50 | +0.114 [−0.077, 0.271] | −0.113 [−0.332, 0.203] (28) |
| drug loading (%) | day 1 | −0.003 [−0.007, 0.000] | +0.004 [−0.000, 0.007] (57) |
| LA:GA ratio | log10 t50 | +0.003 [−0.107, 0.124] | +0.054 [0.007, 0.181] (5) |

- **Polymer MW**: pooled and within-study slopes agree in sign and size. A tenfold increase in MW goes with about
  0.3 less of the load released by day 7 and a t50 about 2.8 times longer (10^0.44) inside studies (bootstrap
  p = 0.015 and 0.005; q = 0.056 and 0.038).
- **Particle size**: the within-study slope at day 7 is 3.6 times steeper than the pooled one (bootstrap p = 0.013,
  q = 0.056). Between laboratories, size is mixed with other differences that partly cancel its association.
- **Drug:polymer ratio and loading**: the sign reverses between pooled and within (higher loading: less early
  release pooled, more early release within studies), but each of these intervals includes or touches zero. Pooled
  feature importance for loading would mix chemistry with laboratory differences.
- **LA:GA ratio**: five studies vary it; the within slope is positive for t50 but rests on 18 formulations.

### 2.3 Predicting within-study changes

Features and targets centred on their study mean; models trained on other studies predict each formulation's
deviation from its own study mean (studies with at least two formulations; grouped five-fold, ten repeats). Source:
`within_prediction_summary.csv`, `within_ranking_null.csv`.

| Target | Formulations / studies / pairs | Ridge: R² of deviations | Ridge: pairs ordered right | Random forest: R² / pairs right |
|---|---|---|---|---|
| Release at day 1 | 265 / 57 / 753 | −0.026 ± 0.054 | 61.6 % ± 2.3 | −0.052 / 49.9 % |
| Release at day 7 | 258 / 56 / 821 | −0.009 ± 0.036 | 62.1 % ± 1.7 | −0.039 / 51.4 % |
| log10 t50 | 265 / 57 / 853 | −0.053 ± 0.081 | 56.6 % ± 2.4 | −0.070 / 46.1 % |

Shuffling the deviations among the formulations of each study 100 times (ridge, first fold assignment; observed
63.2 / 62.6 / 56.6 %) gives a null mean of about 50 % and a 95th percentile of about 55 %; p = 0.01, 0.01 and 0.02
(Holm-adjusted 0.03 for all three). So the recorded
variables carry information on the direction of a change inside a laboratory, but not on its size: the predicted
deviations are too small or too noisy to beat the study mean in squared error. The ridge coefficients are small
(penalty 316) and keep the signs of section 2.1: at day 7, MW −0.021 and size −0.017 per standard deviation; for
log10 t50, MW +0.027 and size +0.025 (`within_ridge_coefficients.csv`). Random forest, which can fit interactions,
orders pairs at or below chance: the within-study signal is weak and close to monotonic.

### 2.4 Physical reading, without causal claims

- **Polymer MW and later release.** Longer PLGA chains need more ester cleavages before fragments become
  water-soluble and before the matrix loses integrity, and higher-MW grades have a higher glass transition, so slower
  release after the first day is the expected direction ([Makadia 2011](https://doi.org/10.3390/polym3031377)).
  The first-day release, which depends mostly on drug at or near the surface, does not follow MW in these data.
  Even within a study, a change of polymer grade can change end groups, viscosity of the organic phase and hence
  particle morphology, so the comparison is not of MW alone.
- **Particle size and release.** For diffusion from a sphere the characteristic time grows with the square of the
  radius and the surface-to-volume ratio falls as 1/r, so larger particles releasing more slowly is the expected
  direction. Size is not set directly: it follows from stirring rate, polymer concentration and other process
  settings that can also change porosity and surface drug.
- **Drug loading.** More drug per particle can create connected drug domains and pores that speed early release; the
  within-study day-1 tendency (17 studies faster vs 8 slower with higher drug:polymer ratio, p = 0.11) points that
  way but is not significant.
- **LA:GA ratio.** Glycolide-rich PLGA hydrolyses faster ([Makadia 2011](https://doi.org/10.3390/polym3031377)),
  but this dataset cannot test that: its pooled slope is near zero, yet LA:GA is almost constant inside studies and
  confounded with everything else between them, so neither number isolates the composition effect.

## 3. Multiple comparisons

Each research question has its own family of hypothesis tests. Within a family, p-values are adjusted with Holm's
step-down method, which holds the family-wise error rate at 5 % under any dependence between tests, and with the
Benjamini–Hochberg procedure, which controls the false discovery rate (reported as q). Model comparisons (MAE, RMSE,
R² across models) are descriptive and not tested. Source: `multiplicity_tests.csv` (`run_multiplicity.py`).

| Family | Tests | Raw p < 0.05 | Holm < 0.05 | BH q < 0.05 |
|---|---|---|---|---|
| A. Matched pairs, strict (sign test; MW, size, drug:polymer × 3 targets) | 9 | 4 | 1 | 1 |
| B. Within-study slopes (bootstrap over studies; 5 variables × 3 targets) | 15 | 5 | 1 | 2 |
| C. Within-study pair ordering vs within-study permutation null | 3 | 3 | 3 | 3 |
| D. Cross-study R² vs shuffled target (ridge, random forest × 3 targets) | 6 | 5 | 0 | 5 |
| E. Matched pairs, tight subset (sensitivity) | 9 | 0 | 0 | 0 |

- **A.** Only polymer MW vs release at day 7 survives (p = 0.0034, Holm 0.031, q 0.031). Polymer MW vs t50 and
  particle size vs release at day 1 and day 7 are nominally significant (p = 0.023–0.039) but not after correction
  (Holm 0.18–0.24, q 0.087).
- **B.** Polymer MW vs log10 t50 has q = 0.038 (Holm 0.070); polymer MW and particle size vs release at day 7 have
  q = 0.056. The one Holm survivor, LA:GA ratio vs release at day 1 (+0.010 per unit, Holm 0.015), is not
  interpreted: it rests on five studies, a bootstrap over five clusters is unreliable, and LA:GA changes together with
  MW in those studies.
- **C.** All three within-study ranking tests survive (Holm 0.030).
- **D.** With 100 permutations the smallest attainable p is 0.0099, which becomes 0.059 after Holm over six tests:
  the exact test cannot reach 5 % at this resolution. The random-forest R² values lie 3.7–4.9 standard deviations
  above the shuffled-target distribution (normal approximation, Holm-adjusted p ≤ 0.0005); ridge at day 1 does not
  differ from chance (p = 0.40).
- **E.** Holding size and loading within 20 % leaves 7 studies for MW and 22–23 for size: the directions are kept but
  no test reaches p < 0.05, a loss of power rather than a reversal.

In short, the polymer-MW association with later release is the most robust within-study finding; the particle-size
association is consistent in direction across two analyses but should be read as a hypothesis to test, not as an
established effect in these data.

## 4. The time unit in a published analysis (research question 3)

**What was examined.** The paper ([Sharma 2026](https://doi.org/10.3390/pharmaceutics18070805)) and its public code
(https://github.com/aryanpshah/plga-microparticle-release-ml, commit 6a42ebe, MIT licence; read, not run). The code
computes the burst as `np.interp(24, t, y)` on the time column of the processed file with no unit conversion, and its
README asks the user to make sure that time in that file is in hours. The raw file's column is headed `Time` with no
unit; the dataset's descriptor (Bao 2025) gives time in days. `unitcheck.py` re-implements the burst and the Peppas
fit (log–log fit to points with release ≤ 0.60) and applies them both ways. Source:
`unitcheck_reported_vs_recomputed.csv`, `unitcheck_interpolation_variants.csv`, `unitcheck_burst_classes.csv`.

| Quantity | Time as stored (days), read as hours | Time converted to hours | Reported |
|---|---|---|---|
| "24 h burst", mean / SD | 0.811 / 0.197 | 0.218 / 0.196 | 0.81 / 0.20 |
| Burst ≥ 0.20 | 316 of 321 | 135 of 321 | 316 of 321 |
| Peppas K, mean / SD | 0.209 / 0.203 | 0.065 / 0.101 | 0.21 / 0.20 |
| Peppas n, mean / SD | 0.710 / 0.458 | 0.710 / 0.458 | 0.71 / 0.46 |
| Profiles with n ≤ 2 / n > 2 | 294 / 6 | 294 / 6 | 294 / 6 |
| Profiles whose last point lies in 14–56 time units | 71.3 % | 0 % | 71.3 % |

Peppas n does not depend on the time unit, so it confirms the re-implementation but not the unit. The burst, K and
profile-length statistics match the reported values to every digit only when the stored numbers are read as hours.
No curve in the dataset ends before 3 days (72 h), so no profile can end between 14 and 56 hours.

**Interpolation.** The paper's text mentions PCHIP interpolation. PCHIP at day 1 gives a mean of 0.221; PCHIP at
t = 24 without extrapolation gives a value for only 191 curves; with extrapolation the mean is −5.3. Only `np.interp`,
which holds the last value for curves that end earlier, gives 321 values with the reported mean. 130 of the 321
curves end before day 24, so for 40 % of formulations the "burst" under this reading is the last measured release.

**Consequences, if the reading is right.** The burst target would be cumulative release at about day 24 (or at the
end of the curve), not the 24-hour burst. Split at 20 %, its high/low classes would be 316 vs 5 (98.4 % in one
class) instead of 135 vs 186 for release at 24 hours. Peppas n results are unaffected. The paper's main conclusion,
low cross-study predictability, agrees with what section 1 finds for day-1, day-7 and t50 targets read on the stored
time axis.

**Why this is not called an error.** The paper's supplementary files, which may contain the processed file actually
used, could not be downloaded here (the publisher's site refused the connection). If that file holds time in hours
derived some other way, or the reported numbers come from a different pipeline, the agreement above would be a
coincidence, which is unlikely for six reported statistics (burst mean, SD and count; K mean and SD; the 14–56
share) but cannot be excluded without the file. The right step is to check the supplement and, if the reading holds,
to contact the authors.

## 5. What is new here and what is not

Already shown in the literature, and not claimed as new:

- release from PLGA particles is hard to predict across studies, and much of the variance lies between studies
  ([Sharma 2026](https://doi.org/10.3390/pharmaceutics18070805));
- formulation descriptors correlate only moderately with early release under drug-grouped validation
  ([Robles 2026](https://doi.org/10.1016/j.ijpharm.2026.126922));
- the qualitative effects of MW, LA:GA ratio, particle size and loading on PLGA degradation and release
  ([Makadia 2011](https://doi.org/10.3390/polym3031377)).

What this project adds:

1. targets that are interpretable on the experimental time axis (release at day 1 and day 7, t50 with a check that
   each 50 % crossing is observed), evaluated with study-grouped validation in which duplicate reports of one
   experiment are merged, against mean and median baselines, with leaky-split, synthetic and permutation controls;
2. the separation of design variables (zero skill) from measured characterisation variables (small skill);
3. the finding that what skill exists comes from drugs seen in other studies, not from polymer or particle
   similarity;
4. matched-pair and within-study analyses, with multiple-comparison control, that show which relationships hold
   inside laboratories (polymer MW robustly; particle size in direction but not after correction) and which change
   sign between pooled and within-study analysis (loading);
5. evidence that within-study direction, but not magnitude, can be predicted from other studies;
6. an independent, code-level check of a published target definition, with a re-implementation that reproduces the
   published statistics.

## 6. Figures

![Cross-study prediction](../figures/fig2_crossstudy.png)

**Figure 2. Cross-study prediction.** (a–c) R² under grouped five-fold cross-validation (whole validation groups
held out; 109 groups, 321 formulations; day 7: 102 groups, 308 formulations), mean ± SD over ten repeats, for six
models and four feature sets. (d) Random forest with all features under a random split that ignores studies, the
grouped split and leave-one-study-out. (e) Two synthetic targets with known answers run through the same code
(three repeats): a linear signal in the features and a random offset per study with no feature signal. (f) R² of
held-out random-forest predictions (all features, first fold assignment) for formulations whose drug occurs in a
training study (98) and for the others (223; 210 at day 7).

![Within-study relationships](../figures/fig3_within_study.png)

**Figure 3. Relationships inside publications.** (a, b) Slopes of release at day 7 and of log10 t50 on each
variable, across all formulations (pooled) and after removing study means (within); bars are 95 % bootstrap
intervals over studies; grey numbers give the studies in each within-study slope. (c) Strictly matched pairs: number
of studies in which the higher value goes with slower or faster release at day 7 (ties not shown). (d, e) One point
per study with matched pairs: median ratio of polymer MW (d, 14 studies) or particle size (e, 26 studies) between the
two formulations of a pair, against the median ratio of t50 (d) or change in release at day 7 (e); colour gives the
median direction of the study's pairs. (f) Share of within-study formulation pairs ordered correctly by models
trained on other studies, mean ± SD over ten repeats; chance is 50 %. Holm-adjusted results: section 3.

![Time unit](../figures/fig4_time_unit.png)

**Figure 4. Time unit of a published burst metric.** (a) Release at 24 hours (day 1) and the value at t = 24 in the
file's own unit (day 24, last value held for 130 shorter curves), with the published mean (dashed). (b) Peppas K
with time converted to hours and with time as stored, re-implemented from the public code of Sharma et al.; grey
lines: means of the two (dotted: hours; solid: as stored); dashed: the published mean. 321 curves.

## 7. Limits

- Results hold for this curated set of 321 formulations; the dataset records neither release conditions nor polymer
  end groups, and both matter.
- Matched pairs control only the recorded variables. Polymer grade, process settings and analytics can change
  together with the compared variable.
- The condition analysis (drug seen or not) uses one model and one fold assignment; the subsets differ in size and
  composition.
- The time-unit finding rests on the public code, the README and the reported numbers; the supplement was not seen.

## 8. Reproducibility

Every result file and figure in the repository except the shuffled-target null (`crossstudy_null_R2.csv`, 600
cross-validation runs, done once in the project's working environment) was produced in a fresh virtual environment
with the pinned `requirements.txt`, from the raw file. Repeated runs agree to within 10⁻¹⁵: random-forest predictions
are summed over two threads, so the last binary digit can differ between runs; the figures and every number quoted
here are unaffected. `run_crossstudy.py` writes each step's files separately, so an interrupted run can be resumed
with `--steps`.
