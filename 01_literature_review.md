# Stage 1: literature review (PLGA machine-learning project)

Project: *Machine Learning-Based Analysis of Polymer Properties Affecting Controlled Release* · Sena Çakıcı · December 2026

Papers marked "(not read in full)" were read from their abstract or a secondary description only; every other
paper was read in full text.

## Prior work on this dataset

### The dataset itself

The data come from a literature-mined collection of drug-loaded PLGA microparticles: 321 in vitro release
experiments with 4913 release points, extracted with WebPlotDigitizer from 113 papers covering 89 drugs
([Bao 2025](https://doi.org/10.1038/s41597-025-04621-9); data [Bao 2024](https://doi.org/10.17632/zzvtdrcy76.2),
CC BY 4.0). Papers were kept only if the particles were made by an emulsion method, release was followed for at least
72 hours and the final release exceeded 60 %, and units were standardised to kDa for polymer molecular weight, days for
time and fractions for release. The authors report that, apart from time, formulation descriptors correlate only weakly
(Pearson) with release and conclude that the relationships are likely non-linear and multidimensional. Two properties of
the design shape every later analysis. First, the inclusion rule selects formulations that released at least 60 % within
the study period, so very slow or incomplete releasers are absent by construction. Second, release-test conditions
other than the concentration of a solubility enhancer in the medium (temperature, buffer, agitation, sink conditions,
method) are not recorded, nor are polymer end groups or process parameters.

### Machine-learning studies on this and related data

Published models split into those that use time as an input and predict every point of a curve, and those that predict
a scalar summary of each curve. The first family reports high scores that mostly reflect the rising shape of cumulative
release. A precursor dataset from the same group (181 profiles, 43 drug–polymer combinations, PLGA, PLA and PCL) was
modelled with time and the measured release at 6, 12 and 24 h as inputs; light gradient boosting reached a mean absolute
error of 0.114 in fractional release under drug–polymer-grouped validation
([Bannigan 2023](https://doi.org/10.1038/s41467-022-35343-w)). On the present dataset, a two-stage model with time as
input reached a mean absolute error of 0.126 and Pearson r = 0.83 under formulation-grouped five-fold validation, rising
to 0.174 when whole drugs were held out ([Song 2026](https://doi.org/10.3390/ph19050767)); those authors added polymer
end group, polymer concentration and agitation rate from the source papers and dropped formulations lacking them.
A conference paper reports R² = 0.94 for 113 PLGA formulations
([Catapano 2025](https://pubmed.ncbi.nlm.nih.gov/41726439/)) (not read in full), but the abstract does not state how
training and test data were separated.

When the target is a scalar property of each formulation and time is not an input, performance is much lower. Release
at 24, 48 and 72 h predicted from formulation descriptors with whole drugs held out correlated with the measured values
at r = 0.32 to 0.37, and linear regression matched tree ensembles in error
([Robles 2026](https://doi.org/10.1016/j.ijpharm.2026.126922)). The most systematic analysis to date predicted
Korsmeyer–Peppas parameters and a 24-hour burst metric with formulation-grouped validation (R² 0.10 to 0.34 depending
on target and model) and then held out whole studies: under leave-one-study-out validation the R² of their stacked
ensemble became negative for every target (−0.04 to −0.18), study identity explained 46 to 70 % of the variance, and adding the emulsion-method category changed
R² by less than 0.01 ([Sharma 2026](https://doi.org/10.3390/pharmaceutics18070805)). Their conclusion, that the
covariates reported in the literature carry little information that transfers between laboratories, is the main
prior expectation for this project.

One detail of that study needs care. Its 24-hour burst statistics (mean 0.81, SD 0.20, 316 of 321 formulations at or
above 20 %) are reproduced exactly by this project's code when release is read at t = 24 in the file's own time unit,
which the dataset paper defines as days, with the last value held for shorter curves. Release at 24 hours (day 1) in
the same file has a mean of 0.22 and only 135 of 321 formulations at or above 20 %
(`data/inspection/time_unit_check.csv`). The study's own text states that time was handled in hours. This points to a
possible unit inconsistency (examined in `docs/04_results.md`, section 3; not confirmed, since the paper's supplementary
files could not be inspected) that would affect its burst and rate-constant results, though not its release exponent n,
which does not depend on the time unit; it does not change its central finding of poor cross-study transfer, which this project's Stage 2
variance analysis supports independently.

Earlier work established the approach on smaller sets. Neural networks and genetic programming were applied to
macromolecule release from PLGA particles with about 300 candidate descriptors
([Szlęk 2013](https://doi.org/10.2147/IJN.S53364)) (not read in full), followed by multi-objective feature selection
on the same problem ([Zawbaa 2016](https://doi.org/10.1371/journal.pone.0157610)) (not read in full). Other studies
pooled PLGA micro- and nanoparticle data from about 50 papers with four descriptors
([Sun 2025](https://doi.org/10.1038/s41598-024-82728-6)) (not read in full), combined machine learning with release
theory on 1537 literature-derived profiles of long-acting injectables
([Wang 2026](https://doi.org/10.1007/s13346-026-02184-9)) (not read in full), and reviewed the place of machine
learning in microparticle development ([Bao 2025b](https://doi.org/10.1016/j.ijpharm.2025.125906)) (not read in full).

## Mechanistic expectations

### Polymer composition and molecular weight

PLGA degrades by hydrolysis of its ester bonds, and the rate rises with glycolide content because glycolide units make
the polymer more hydrophilic; 50:50 copolymers degrade fastest, followed by 65:35, 75:25 and 85:15
([Makadia 2011](https://doi.org/10.3390/polym3031377)). Higher molecular weight generally slows degradation because
longer chains take longer to fall to soluble fragments, and drug release typically follows a burst, a diffusion phase
through a drug-depleted layer, and an erosion phase once oligomers dissolve. These are the directions against which the
models of Stages 3–5 can be checked: a higher lactide:glycolide ratio or a higher molecular weight should, all else
equal, delay release. In this dataset, however, the lactide:glycolide ratio is 50:50 or 75:25 in 312 of 321
formulations (Stage 2), so its effect can barely be estimated.

### Particle size, porosity and drug loading

Size acts in two directions. Larger particles lengthen the diffusion path but can also degrade faster through
autocatalysis by acidic degradation products; for porous lidocaine-loaded PLGA microparticles the diffusion effect
dominated and relative release slowed with increasing size
([Klose 2006](https://doi.org/10.1016/j.ijpharm.2005.07.031)) (not read in full). Higher drug content gives a larger
burst because less polymer surrounds the drug, an effect that levels off above a drug-dependent loading
([Makadia 2011](https://doi.org/10.3390/polym3031377)). Release mechanisms in PLGA systems are numerous and coupled,
which is why results from one system generalise poorly to another
([Fredenberg 2011](https://doi.org/10.1016/j.ijpharm.2011.05.049)) (not read in full).

### Variables the dataset does not record

Polymer end group (acid- versus ester-capped), polymer concentration in the organic phase and agitation during the
release test all influence release, and adding them improved a model on this dataset
([Song 2026](https://doi.org/10.3390/ph19050767)). Porosity, internal morphology and solvent-removal kinetics are named
as the likely missing drivers of between-study variance
([Sharma 2026](https://doi.org/10.3390/pharmaceutics18070805)). None of these is in the file, so any model here can only
learn what the recorded descriptors carry.

## Validation and interpretation

### Leakage and grouped validation

Data leakage, any route by which information about the test set reaches the model, is a recurring cause of inflated
performance in machine-learning-based science; non-independence between training and test samples, duplicates, and
features that would not be available at prediction time are among its documented forms
([Kapoor 2023](https://doi.org/10.1016/j.patter.2023.100804)). In this dataset the release points of one curve are not
independent, formulations from one paper share unrecorded methods, and one pair of formulations appears with identical
features and almost identical curves in two papers (Stage 2). Splitting by publication (DOI), with near-duplicate papers
merged into one group, is therefore the minimum standard, and a time-as-input model would need the same grouping.

### Importance is not causation

Impurity-based random-forest importance is biased towards variables with many distinct values or categories
([Strobl 2007](https://doi.org/10.1186/1471-2105-8-25)) (not read in full); permutation importance computed on held-out
studies avoids that bias but still measures how much a model relies on a variable, not what the variable does to
release. Stage 2 shows why the distinction matters: drug loading correlates negatively with day-1 release across
studies but positively within studies.

## Gaps this project can address

The published record leaves three concrete openings. No study has reported the standard targets (release at fixed
days, t50) under publication-grouped validation together with a mean-predictor baseline, so it is unknown how much of
the modest performance reported elsewhere survives the stricter split. No study has separated within-study from
between-study association for the design variables, although that separation decides which relationships are
chemistry and which are laboratory. And the time-unit question above shows that independent re-computation of targets
from the raw file is itself a contribution.

## Reference table

| Paper | Journal | DOI | Method | Data availability | Use in this project |
|---|---|---|---|---|---|
| Bao, Kim, Kwok, Le Devedec, Allen 2025 | Sci. Data 12, 364 | [10.1038/s41597-025-04621-9](https://doi.org/10.1038/s41597-025-04621-9) | Literature-mined dataset, 113 papers | Open (CC BY 4.0) | Source data, inclusion rules, units |
| Bao et al. 2024 (dataset) | Mendeley Data | [10.17632/zzvtdrcy76.2](https://doi.org/10.17632/zzvtdrcy76.2) | Data files and curation code | Open (CC BY 4.0) | Raw input |
| Sharma et al. 2026 | Pharmaceutics 18, 805 | [10.3390/pharmaceutics18070805](https://doi.org/10.3390/pharmaceutics18070805) | Stacked ensemble; grouped CV; leave-one-study-out; ICC | Same dataset | Prior expectation of weak transfer; time-unit check |
| Robles, Samad 2026 | Int. J. Pharm. 698, 126922 | [10.1016/j.ijpharm.2026.126922](https://doi.org/10.1016/j.ijpharm.2026.126922) | LR, RF, XGBoost, RNN; drug-grouped nested CV | Same dataset; code public | Benchmark for early-release targets |
| Song et al. 2026 | Pharmaceuticals 19, 767 | [10.3390/ph19050767](https://doi.org/10.3390/ph19050767) | Logistic regression + XGBoost, time as input | Same dataset plus added features | Missing-variable evidence; time-as-input contrast |
| Bannigan et al. 2023 | Nat. Commun. 14, 35 | [10.1038/s41467-022-35343-w](https://doi.org/10.1038/s41467-022-35343-w) | 11 algorithms, nested drug–polymer-grouped CV | Precursor dataset | Model families; grouping precedent |
| Catapano et al. 2025 (not read in full) | AMIA Annu. Symp. Proc. | PMID [41726439](https://pubmed.ncbi.nlm.nih.gov/41726439/) | Several ML models | 113 formulations from literature | Example of unreported split |
| Szlęk et al. 2013 (not read in full) | Int. J. Nanomedicine 8, 4601 | [10.2147/IJN.S53364](https://doi.org/10.2147/IJN.S53364) | ANN, genetic programming | Literature data | Historical precedent |
| Zawbaa et al. 2016 (not read in full) | PLoS ONE 11, e0157610 | [10.1371/journal.pone.0157610](https://doi.org/10.1371/journal.pone.0157610) | Multi-objective feature selection | Literature data | Historical precedent |
| Sun et al. 2025 (not read in full) | Sci. Rep. 15, 4218 | [10.1038/s41598-024-82728-6](https://doi.org/10.1038/s41598-024-82728-6) | LR, PCA, GPR, ANN | Literature data | Related scope |
| Wang et al. 2026 (not read in full) | Drug Deliv. Transl. Res. | [10.1007/s13346-026-02184-9](https://doi.org/10.1007/s13346-026-02184-9) | Hybrid ML with release theory | 1537 literature profiles | Possible future extension |
| Bao et al. 2025b (not read in full) | Int. J. Pharm. 682, 125906 | [10.1016/j.ijpharm.2025.125906](https://doi.org/10.1016/j.ijpharm.2025.125906) | Review | – | Context |
| Makadia, Siegel 2011 | Polymers 3, 1377–1397 | [10.3390/polym3031377](https://doi.org/10.3390/polym3031377) | Review | – | Expected directions of effects |
| Fredenberg et al. 2011 (not read in full) | Int. J. Pharm. 415, 34–52 | [10.1016/j.ijpharm.2011.05.049](https://doi.org/10.1016/j.ijpharm.2011.05.049) | Review of release mechanisms | – | Context |
| Klose et al. 2006 (not read in full) | Int. J. Pharm. 314, 198–206 | [10.1016/j.ijpharm.2005.07.031](https://doi.org/10.1016/j.ijpharm.2005.07.031) | Experimental, size fractions | – | Direction of size effect |
| Kapoor, Narayanan 2023 | Patterns 4, 100804 | [10.1016/j.patter.2023.100804](https://doi.org/10.1016/j.patter.2023.100804) | Survey and taxonomy of leakage | – | Validation design |
| Strobl et al. 2007 (not read in full) | BMC Bioinformatics 8, 25 | [10.1186/1471-2105-8-25](https://doi.org/10.1186/1471-2105-8-25) | Simulation | – | Choice of importance method |
