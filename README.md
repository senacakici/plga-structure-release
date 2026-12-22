# What controls drug release from PLGA microparticles, and can machine learning predict it?

**Sena Çakıcı** · December 2026 · Computational project prepared for the AGRIPOLYS doctoral position at KTH (Prof. Eva Malmström)

## In brief

Some medicines are packed inside tiny biodegradable plastic beads that release the drug slowly over days or weeks.
This project used published data on 321 such bead recipes to ask two questions:

1. **Which properties of the beads go with slower or faster release?**
   Longer polymer chains go with slower release after the first day. This was the most reliable pattern. Larger beads
   point the same way, but the evidence is weaker.
2. **Can a computer model trained on some laboratories' results predict release in another laboratory?**
   Only slightly. The best models explained about 7–14 % of the differences in release.

**The main message:** the published data are useful for finding patterns, but not sufficient for designing new
particles by computer. That needs new, systematic experiments in which one property is changed at a time.

No new laboratory experiments were done. All data come from an open, published dataset.

## Background

**PLGA** (poly(lactic-co-glycolic acid)) is a biodegradable polymer used in medicines. In water it slowly breaks
down into lactic acid and glycolic acid. A drug trapped in a PLGA particle therefore comes out gradually, so one
injection can replace many doses.

The difficulty is controlling the speed. Released too fast, the drug may cause side effects; released too slowly, it
may not work. Finding the right recipe usually takes many experiments, so it is tempting to let a computer learn from
experiments that are already published. This project tests how far that idea works.

| Term | Meaning in this project |
|---|---|
| Formulation | One particle recipe: a drug, a polymer and a way of making the particles |
| Molecular weight (MW) | A measure of how long the polymer chains are |
| Release at day 1 or day 7 | The share of the drug that has come out by that day |
| t50 | The time needed for half of the drug to come out |
| Machine learning | A computer method that learns patterns from examples and uses them to predict new cases |

## What was done

1. **Collected the data.** The open dataset of Bao et al. (2025) contains 321 formulations from 113 publications,
   covering 89 drugs.
2. **Described each release curve with three numbers:** release at day 1, release at day 7, and t50.
3. **Tested prediction fairly.** Five types of model were trained on some publications and tested on *other*
   publications they had never seen. They were compared with a simple guess: the average.
4. **Compared like with like.** Within a single publication, formulations were paired that differed in one recorded
   design property while the others stayed the same. This removes many differences between laboratories.
5. **Checked the reliability of the findings,** with artificial data whose answer was known, and with statistical
   corrections for testing many relationships at once.

## Results

![Summary of the two main results](figures/fig_summary.png)

*Left: how much of the variation in release one model (a random forest using all properties) explains; 0 means no
better than guessing the average and 1 means perfect. Light bars: publications mixed between training and testing.
Dark bars: tested only on unseen publications. Right: number of publications in which higher molecular weight or
larger particles went with slower (dark) or faster (light) release at day 7.*

### 1. Longer polymer chains go with slower release

In 12 of the 13 publications that showed a direction, the formulation with the higher molecular weight had released
less drug by day 7. This result holds after correction for multiple testing (adjusted p = 0.03). On average, a tenfold
higher molecular weight went with a t50 about 2.8 times longer. No clear pattern was seen at day 1.

### 2. Larger particles probably release more slowly, but this is not confirmed

Larger particles went with slower release at day 7 in 18 of 24 publications. After correction for multiple testing,
the evidence is not strong enough for a firm conclusion. It is an idea to test, not an established result.

### 3. Models do not transfer well to a new laboratory

| What is predicted | Variation explained in unseen publications (best model) |
|---|---|
| Release at day 1 | 13.5 % |
| Release at day 7 | 7.5 % |
| t50 (log scale) | 6.9 % |

- Using only what is chosen *before* making the particles, such as the polymer and the drug-to-polymer ratio, the
  models did no better than guessing the average.
- The small success came from drugs that also appeared in other publications. For new drugs it was about zero.
- Within an unseen publication, a simpler model could tell which of two formulations releases more by day 7 in
  62 % of cases (a coin toss gives 50 %), but not how large the difference is.

### 4. The way a model is tested can make it look much better than it is

When formulations from the same publication appeared in both training and testing, the models seemed to explain
34–44 % of the variation. Much of this comes from recognising the laboratory, not from understanding release.

### 5. A published analysis may have mixed up days and hours

An earlier study of the same dataset (Sharma et al. 2026) reports the drug released in the first 24 *hours*. Its
numbers are reproduced here only when the time column, which is in *days*, is read as hours. The study's supplementary
files could not be checked, so this is reported as a possible inconsistency, not a confirmed error.

## What the results do not show

- **They do not prove cause and effect.** Properties not recorded in the dataset may also have changed.
- **Important information is missing from the dataset,** including the temperature and stirring of the release test,
  the chemical end groups of the polymer, and the porosity of the particles.
- **The effect of the lactic-to-glycolic acid ratio could not be tested,** because it almost never changes on its own
  within a publication.
- **The dataset contains only formulations that released more than 60 % of their drug,** so very slow ones are absent.

## Why it matters and what comes next

The same principle, a biodegradable material that releases its content slowly, can be applied to fertilisers, which is
the link to AGRIPOLYS. The results suggest how to build data that a model can learn from:

- change molecular weight, composition and particle size one at a time;
- repeat batches and include the same reference formulation in every series;
- record all test conditions and units, and measure often during the first day;
- always test models on batches or laboratories they have not seen.

## Read more

- [One-page summary](reports/research_summary.pdf)
- [Technical report](reports/technical_report.pdf), with methods and statistics
- [Notebook](notebooks/plga_structure_release.ipynb), with code and results together
- [Detailed notes](docs/): literature, data, methods and full results

---

## For technical readers

<details>
<summary><b>Run the analysis again</b></summary>

The analysis was checked with Python 3.13 and the package versions in `requirements.txt`.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_inspection.py      # data tables and figure 1 (seconds)
python run_unitcheck.py       # days/hours check (seconds)
python run_within.py          # comparisons within publications (about 7 minutes)
python run_crossstudy.py      # prediction across publications (about 40 minutes on two cores; --fast for a short check)
python run_multiplicity.py    # corrections for multiple testing (seconds)
python make_figures.py        # figures 2-4 and the summary figure
jupyter nbconvert --to notebook --execute notebooks/plga_structure_release.ipynb
```

`run_crossstudy.py` saves each step separately, so an interrupted run can be resumed with `--steps` (`main day30
schemes bracketed importance controls null nullsummary`). The notebook reads the slow results from `data/results/`;
set `RUN_HEAVY = True` in it to recompute everything. The reports are built with `reports/build_reports.sh` (pandoc
and XeLaTeX).

</details>

<details>
<summary><b>Folder structure</b></summary>

| Path | Content |
|---|---|
| `data/raw/` | Original dataset, unchanged |
| `data/processed/`, `data/inspection/` | Cleaned data and data-quality tables |
| `data/results/` | Result tables behind the numbers in this README |
| `src/plga_release/` | Analysis code |
| `run_*.py`, `make_figures.py` | Scripts that run each step |
| `figures/` | Figures |
| `notebooks/` | Executed notebook |
| `reports/` | Technical report and one-page summary |
| `docs/` | Detailed notes for each stage |

</details>

## Data, licence and citation

- **Dataset:** Bao, Z., Kim, J., Kwok, C., Le Devedec, F. & Allen, C. A dataset on formulation parameters and
  characteristics of drug-loaded PLGA microparticles. *Scientific Data* 12, 364 (2025).
  [doi:10.1038/s41597-025-04621-9](https://doi.org/10.1038/s41597-025-04621-9). Downloaded from Mendeley Data,
  version 2 ([doi:10.17632/zzvtdrcy76.2](https://doi.org/10.17632/zzvtdrcy76.2)), and redistributed unchanged under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Units and file details are in
  [`data/raw/README.md`](data/raw/README.md).
- **Analysis examined in result 5:** Sharma, K. et al. *Pharmaceutics* 18, 805 (2026).
  [doi:10.3390/pharmaceutics18070805](https://doi.org/10.3390/pharmaceutics18070805).
- **Code:** MIT licence ([`LICENSE`](LICENSE)). To cite this project, use [`CITATION.cff`](CITATION.cff).
