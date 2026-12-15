# Structure–Release Relationships and Machine Learning Limitations in Biodegradable PLGA Microparticles

Sena Çakıcı · for Prof. Eva Malmström (AGRIPOLYS, KTH) · December 2026 · [email] · [GitHub URL]

**Why.** Machine learning is often proposed to design controlled-release particles from literature data. Before
relying on it, one must know which properties really go with release and whether a model trained on some
laboratories predicts others.

**What I did.** Using an open dataset of 321 drug-loaded PLGA microparticle formulations from 113 publications [1], I
built a reproducible Python analysis: release at day 1 and day 7 and time to 50 % release; five model types against
mean and median baselines, validated with whole publications held out; known-answer controls; matched comparisons
inside publications; and Holm and false-discovery-rate correction within each family of tests.

**What I found.**

1. **Machine learning does not transfer across laboratories.** The best model explains 7–14 % of the variance of
   release in unseen publications; design variables alone explain nothing. A split that mixes publications would
   report about 40 %, showing how easily such work overstates success (Fig. a).
2. **Polymer molecular weight is the most robust correlate of release inside a publication.** Higher MW goes with
   slower release at day 7 in 12 of 13 publications (Holm-adjusted p = 0.03) and with a longer t50 (Fig. b).
3. **Particle size points the same way, less firmly.** Larger particles go with slower release in 18 of the 24
   publications that show a direction, but this does not survive multiple-comparison correction (q = 0.09). The LA:GA ratio cannot be
   tested, because it changes together with MW in commercial grades.
4. **A possible time-unit inconsistency.** A published "24-hour burst" analysis of the same data [2] is reproduced
   exactly when time in days is read as hours. Its supplementary files were not available to me, so I report this as
   a possible inconsistency, not an error.

All results are associations in observational data, not causal effects.

![](../figures/fig_summary.png)

**Figure.** (a) Random-forest R² when formulations of one publication are spread across training and test (light)
and when whole publications are held out (dark). (b) Publications whose matched formulations release more slowly
(dark) or faster (light) at higher polymer MW or larger particle size, release at day 7.

**Relevance to AGRIPOLYS.** Polymers made by controlled radical polymerisation allow molecular weight, dispersity and
composition to be set independently, which commercial PLGA grades do not. That makes the missing experiment
possible: a factorial series crossing molecular weight and composition, with particles of one batch sieved into size
fractions, replicate batches, a reference formulation in every series, release media and time units recorded, and
dense sampling in the first day. Such a series would turn the associations found here into tested structure–release
rules for particles that deliver small molecules or fertilisers.

<small>
[1] Z. Bao et al., *Sci. Data* 2025, 12, 364, doi:10.1038/s41597-025-04621-9; data doi:10.17632/zzvtdrcy76.2 ·
[2] K. Sharma et al., *Pharmaceutics* 2026, 18, 805, doi:10.3390/pharmaceutics18070805
</small>
