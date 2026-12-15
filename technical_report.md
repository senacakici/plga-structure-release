---
title: "Structure–Release Relationships and Machine Learning Limitations in Biodegradable PLGA Microparticles"
---

Sena Çakıcı · computational project for the AGRIPOLYS doctoral position, KTH · December 2026 · [GitHub repository URL]

## Summary

Using 321 drug-loaded PLGA microparticle formulations from 113 publications [1, 2], this project asks how polymer and
particle properties relate to release and how far machine learning (ML) transfers across laboratories. With whole
publications held out, the best model explains 7–14 % of the variance of release. Inside publications, higher polymer
molecular weight (MW) goes with slower release after day 1, the only matched-pair association that survives
multiple-comparison control; larger particles point the same way without surviving it. A published "24-hour burst"
[3] matches time in days read as hours: a possible inconsistency, not a confirmed error. All results are associations.

## 1. Data and methods

**Data.** Release curves (4913 points, time in days) with polymer MW, lactide:glycolide (LA:GA) ratio, emulsion
method, drug:polymer ratio, particle size, drug loading, encapsulation efficiency (EE) and drug SMILES [1, 2].
Targets are read on the measured time axis by linear interpolation, never extrapolated: release at day 1 (321
formulations), day 7 (308) and log10 t50 (321); every 50 % crossing lies between two measured points.

**Cross-study prediction.** Mean and median predictors, linear and ridge regression, random forest (RF) and XGBoost
(fixed settings) on design variables, + drug descriptors (RDKit), + characterisation variables (size, loading, EE),
and all. Five-fold cross-validation over publications, ten repeats; four duplicate reports are merged (109 groups);
scaling, penalties and baselines are fitted in training folds only. Checks: leave-one-study-out, a leaky random
split, two known-answer synthetic targets, a shuffled-target null (100 runs) and held-out permutation importance.

**Inside publications.** Strictly matched pairs (same publication, drug and method; one design variable differs by
more than 5 %, the others agree within 1 %), each publication counted once (sign test); pooled versus
within-publication slopes (2000 bootstrap resamples of publications); within-publication ranking by models trained on
other publications. P-values are adjusted within each family of tests by Holm's method [6] and the
Benjamini–Hochberg false discovery rate, q [7].

## 2. Results

**Machine learning across publications.** Skill is small (Table 1, Fig. 1). Design variables alone give R² ≤ 0 for
every model; the gain comes from measured size, loading and EE. Linear regression is worse than the mean in 10 of 12
cases; XGBoost trails RF. The RF gain is real but modest (3.7–4.9 SD above the shuffled-target distribution;
leave-one-study-out R² 0.10 / 0.10 / 0.05). A random split raises R² to 0.34–0.44, and on
a synthetic target made only of study offsets it reports R² = 0.35 where the grouped split gives −0.21. Skill is
confined to the 98 formulations whose drug occurs in another publication (R² 0.34 / 0.23 / 0.20; about 0 for the other
223). EE ranks first in importance, yet correlates with day-1 release at −0.42 pooled and −0.03 within publications:
it marks laboratory and drug, not a design lever. Publication identity explains 60–68 % of each target's variance,
and what differs between laboratories (medium, temperature, agitation, end groups, porosity) is not recorded.

**Table 1.** Grouped five-fold cross-validation, mean of ten repeats; release as a fraction of the load.

| Target | Mean predictor: MAE / RMSE / R² | Best model: MAE / RMSE / R² |
|----------------|------------------------|---------------------------------------------------|
| Release, day 1 | 0.164 / 0.198 / −0.03 | RF, design + characterisation: 0.142 / 0.182 / 0.135 |
| Release, day 7 | 0.236 / 0.277 / −0.05 | RF, all features: 0.219 / 0.260 / 0.075 |
| log10 t50 | 0.432 / 0.544 / −0.03 | RF, design + characterisation: 0.407 / 0.519 / 0.069 |

![Cross-study prediction. (a–c) R² (mean ± SD of ten repeats) of six models on four feature sets, publications held out. (d) RF under a random split, the grouped split and leave-one-study-out. (e) Synthetic targets with known answers. (f) RF R² when the drug does or does not occur in a training publication.](../figures/fig2_crossstudy.png){width=70%}

**Structure–release relationships inside publications.** Polymer MW is the most consistent correlate of release
(Table 2, Fig. 2). Higher MW goes with slower day-7 release in 12 of 13 publications with a direction
(Holm-adjusted p = 0.031), and a tenfold higher MW with a 2.8-fold longer t50 inside publications (q = 0.038); pooled
and within-publication slopes agree. Day-1 release does not follow MW. Larger particles go with slower release at day 1 and day 7 (17 vs 6 and 18 vs 6 publications), with a within-publication slope 3.6 times
steeper than the pooled one, but q = 0.056–0.087 and no Holm survivor. The drug:polymer ratio shows no consistent
direction; LA:GA cannot be tested (one matched pair). Models trained on other publications order formulations within
a held-out publication correctly in 62 % (day 1, day 7) and 57 % (t50) of pairs (chance 50 %; Holm p = 0.03) but not
the size of the change (R² ≤ 0). The directions fit expected physics (longer chains need more ester cleavages before
fragments dissolve [5]; diffusion time grows with radius squared), but matching fixes only recorded variables: no
causal claim is made.

**Table 2.** Matched pairs (sign test, 9 tests) and within-publication slopes per decade (bootstrap, 15 tests).

| Association (higher value) | Slower–faster | p / Holm / q | Within slope [95 % CI] | p / Holm / q |
|----------------------|------------|-------------------------|-------------------------|----------------------|
| MW, release day 7 | 12–1 | 0.003 / **0.031** / **0.031** | −0.34 [−0.61, −0.04] | 0.015 / 0.18 / 0.056 |
| MW, log10 t50 | 10–2 | 0.039 / 0.24 / 0.087 | +0.44 [0.15, 0.77] | 0.005 / 0.07 / **0.038** |
| Size, release day 1 | 17–6 | 0.035 / 0.24 / 0.087 | −0.09 [−0.18, 0.03] | 0.12 / 1 / 0.22 |
| Size, release day 7 | 18–6 | 0.023 / 0.18 / 0.087 | −0.18 [−0.29, −0.04] | 0.013 / 0.17 / 0.056 |
| Drug:polymer, day 1 | 8–17 | 0.11 / 0.54 / 0.16 | +0.10 [−0.03, 0.19] | 0.12 / 1 / 0.22 |

![Inside publications. (a, b) Pooled and within-publication slopes, 95 % bootstrap intervals (grey: publications). (c) Matched pairs: publications with slower or faster day-7 release. (d, e) One point per publication: median MW (d) or size (e) ratio of its matched pairs against the median change of t50 or day-7 release. (f) Within-publication pair ordering by models trained on other publications.](../figures/fig3_within_study.png){width=70%}

**A possible time-unit inconsistency.** The code of [3] computes the burst as `np.interp(24, t, y)` without unit
conversion, its documentation requires hours, and the dataset stores days. Six reported statistics match only days
read as hours: burst mean and SD 0.81 and 0.20 (0.22 and 0.20 after conversion), 316 formulations with a burst of at
least 0.20 (135), Peppas K mean and SD 0.21 and 0.20 (0.06 and 0.10), and 71.3 % of profiles ending within 14–56 time
units (0 %: no curve ends before 72 h). The "burst" would then be release at day 24, or the last value for the 130
shorter curves. The supplementary files could not be inspected, so this stays a possible inconsistency; the paper's
main conclusion, poor transfer across studies, agrees with ours.

## 3. Contribution and recommendations for AGRIPOLYS

Weak cross-study transfer [3], moderate correlations for early release [4] and the roles of MW, size and loading [5]
are known. New here: targets on the measured time axis; grouped validation with merged duplicates and known-answer
controls; the design versus characterisation split; skill traced to known drugs; within-publication analyses with
multiple-comparison control; and a code-level check of a published target. For degradable particles releasing small
molecules or fertilisers, the results argue for: **(i)** polymers whose MW,
dispersity and composition are set independently, for example by controlled polymerisation, in a factorial series;
**(ii)** one batch sieved into size fractions, so size varies alone; **(iii)** replicate batches and a reference
formulation in every series; **(iv)** recording Mn, Mw, dispersity, end groups, Tg, porosity, release medium,
temperature, agitation and the unit of every column; **(v)** dense sampling in the first day and around t50; and
**(vi)** validation by batch or laboratory, with targets and corrections fixed in advance.

<small>

**References.** [1] Z. Bao, J. Kim, C. Kwok, F. Le Devedec, C. Allen, *Sci. Data* 2025, 12, 364, doi:10.1038/s41597-025-04621-9.
[2] Bao et al., dataset, Mendeley Data, doi:10.17632/zzvtdrcy76.2 (CC BY 4.0).
[3] K. Sharma, A. Shah, S. Sharma et al., *Pharmaceutics* 2026, 18, 805, doi:10.3390/pharmaceutics18070805; code: github.com/aryanpshah/plga-microparticle-release-ml.
[4] K. N. Robles, M. D. Samad, *Int. J. Pharm.* 2026, 698, 126922, doi:10.1016/j.ijpharm.2026.126922.
[5] H. K. Makadia, S. J. Siegel, *Polymers* 2011, 3, 1377–1397, doi:10.3390/polym3031377.
[6] S. Holm, *Scand. J. Stat.* 1979, 6, 65–70.
[7] Y. Benjamini, Y. Hochberg, *J. R. Stat. Soc. B* 1995, 57, 289–300, doi:10.1111/j.2517-6161.1995.tb02031.x.

</small>
