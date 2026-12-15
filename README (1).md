# Structure–Release Relationships and Machine Learning Limitations in Biodegradable PLGA Microparticles

Sena Çakıcı · computational project for the AGRIPOLYS doctoral position at KTH (Prof. Eva Malmström) · December 2026

How do polymer and particle properties of PLGA microparticles go with drug release, and how far does machine
learning trained on published data carry to a new laboratory? This repository answers both questions with an open
dataset of 321 drug-loaded formulations from 113 publications (Bao et al. 2025), using Python only: no new
experiments, no fabricated or imputed release data.

**Reports:** [technical report (3 pages)](reports/technical_report.pdf) ·
[one-page summary](reports/research_summary.pdf) · [notebook](notebooks/plga_structure_release.ipynb) ·
stage notes in [`docs/`](docs/)

## Main contributions

1. **Polymer molecular weight and release.** Inside publications, a higher polymer MW goes with slower release
   after the first day: slower release at day 7 in 12 of 13 publications with matched formulations (sign test
   p = 0.003; Holm-adjusted over nine tests, 0.031), and a 2.8-fold longer t50 per tenfold MW (false discovery rate
   q = 0.038). Pooled and within-publication slopes agree. This is the most robust finding of the project.
2. **Particle size and release.** Larger particles go with slower release at day 1 and day 7 (17 vs 6 and 18 vs 6
   publications), with a within-publication slope 3.6 times steeper than the pooled one, but the association does not
   survive multiple-comparison correction (q = 0.056–0.087). It is a hypothesis for designed experiments.
3. **Comparisons inside the same publication.** Strictly matched pairs, pooled versus within-publication slopes and
   within-publication prediction separate laboratory effects from formulation effects. Models trained on other
   publications order formulations inside a held-out publication correctly in 62 % of pairs (chance 50 %; Holm
   p = 0.03), but cannot predict the size of the change.
4. **Limits of machine learning across publications.** With whole publications held out, the best model (random
   forest) explains 13.5 % of the variance of release at day 1, 7.5 % at day 7 and 6.9 % of log t50; design
   variables alone explain nothing, and a split that mixes publications would report R² ≈ 0.4. The small skill
   comes from drugs that also occur in other publications.
5. **A possible time-unit inconsistency in the literature.** The "24-hour burst" and Peppas K statistics of an
   earlier analysis of the same data (Sharma et al. 2026) are reproduced exactly when time stored in days is read as
   hours. The paper's supplementary files could not be inspected, so this is a possible methodological
   inconsistency, not a confirmed error.
6. **Recommendations for systematic experiments (AGRIPOLYS).** Polymers with MW, dispersity and composition set
   independently, one batch sieved into size fractions, replicate batches with a reference formulation, full
   recording of polymer, release conditions and units, dense early sampling, and validation by batch or laboratory.

All results are associations in observational data. None is presented as a causal effect.

## Figures

| File | Content |
|---|---|
| `figures/fig1_data_overview.png` | Dataset: curves, target coverage, variation within publications, time-unit check |
| `figures/fig2_crossstudy.png` | Cross-study prediction: models × feature sets, validation schemes, known-answer controls, drug seen or not |
| `figures/fig3_within_study.png` | Inside publications: pooled vs within slopes, matched pairs, MW and size per publication, ranking |
| `figures/fig4_time_unit.png` | Time-unit check of a published burst metric |
| `figures/fig_summary.png` | Two-panel summary used in the one-page summary |

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_inspection.py      # data tables and figure 1 (seconds)
python run_unitcheck.py       # research question 3 (seconds)
python run_within.py          # research question 2 (about 7 minutes)
python run_crossstudy.py      # research question 1 (about 40 minutes on two cores; --fast for a short check)
python run_multiplicity.py    # Holm and Benjamini-Hochberg adjustment (seconds)
python make_figures.py        # figures 2-4 and the summary figure
jupyter nbconvert --to notebook --execute notebooks/plga_structure_release.ipynb
```

`run_crossstudy.py` writes each step's files separately (`--steps main day30 schemes bracketed importance controls
null nullsummary`), so an interrupted run can be resumed. The notebook reads the cross-study and within-study results
from `data/results/` and recomputes the fast steps; set `RUN_HEAVY = True` in it to recompute everything. Results were
checked in a fresh environment with the pinned versions: repeated runs agree to within 10⁻¹⁵ (random-forest
predictions are summed over two threads). Reports are built with `reports/build_reports.sh` (pandoc and XeLaTeX).

## Layout

```
run_inspection.py      Stage 2: processed data, inspection tables, figure 1
run_crossstudy.py      question 1: cross-study prediction and its checks
run_within.py          question 2: matched pairs, pooled vs within slopes, within-study prediction
run_unitcheck.py       question 3: time-unit check of a published analysis
run_multiplicity.py    Holm and Benjamini-Hochberg adjustment within each family of tests
make_figures.py        figures 2-4 and the summary figure from data/results/
src/plga_release/      data, targets, groups, features, cross-study models, within-study analysis,
                       unit check, multiplicity, figures
notebooks/             plga_structure_release.ipynb (executed)
reports/               technical report and one-page summary (Markdown and PDF), build script
docs/                  stage notes: 01 literature, 02 data inspection, 03 methods, 04 results
data/raw/              mp_dataset_initial.xlsx (Bao et al., CC BY 4.0)
data/processed/        formulations.csv, release_long.csv
data/inspection/       Stage 2 tables
data/results/          every number in the reports and docs/04_results.md
figures/               figures
```

## Data, code and licences

- Data: Z. Bao, J. Kim, C. Kwok, F. Le Devedec, C. Allen, *Sci. Data* 2025, 12, 364,
  [doi:10.1038/s41597-025-04621-9](https://doi.org/10.1038/s41597-025-04621-9); dataset
  [doi:10.17632/zzvtdrcy76.2](https://doi.org/10.17632/zzvtdrcy76.2), redistributed under CC BY 4.0.
- Analysis examined in question 3: K. Sharma et al., *Pharmaceutics* 2026, 18, 805,
  [doi:10.3390/pharmaceutics18070805](https://doi.org/10.3390/pharmaceutics18070805); public code
  github.com/aryanpshah/plga-microparticle-release-ml (read, not run).
- Code in this repository: MIT licence (`LICENSE`). Cite with `CITATION.cff`.

Contact: Sena Çakıcı · [email] · [GitHub repository URL]
