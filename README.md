# The Tabular Turing Test: spotting fake rows and naming who made them

**22nd of 295 teams (top 8%)** in the Kaggle competition [Dal Tabular Turing Test](https://www.kaggle.com/competitions/dal-tabular-turing), December 2026.

[![tests](https://github.com/OsamaMonzer/tabular-turing-test/actions/workflows/tests.yml/badge.svg)](https://github.com/OsamaMonzer/tabular-turing-test/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Someone hands you a table. Some rows are real. The others were invented by nine different generators, from simple tricks to neural networks. Column names are hidden. Which rows are fake, and which generator made each one?

![Nine ways to fake a table](figures/generator_gallery.png)

*Nine generators on the same made-up table. Orange rows break a rule that every real row obeys. G2 and G5 never break this one, so other clues have to catch them.*

## Result

| | Score | Place |
|---|---|---|
| Public leaderboard (20% of the test rows) | 0.98157 | 21st |
| **Private leaderboard (final)** | **0.97906** | **22nd of 295** |
| First place, private | 0.99132 | 1st |

The score is the average of two AUCs. *Detection* asks if a row is fake, *naming* asks which generator made it. 0.5 is guessing and 1.0 is perfect.

## The idea in one minute

There were 71,118 test rows to judge and only 2,000 labelled fakes, for 40 of the 342 table and generator pairs. That is far too few to train on. So the solution makes its own:

1. **Work out what each anonymous generator is.** Guess a recipe, make copies, and check if a classifier can tell them from the host's fakes. Repeat until it can't.
2. **Make thousands of labelled fakes** for every table with those nine recipes.
3. **Describe each row by how well its cells fit together**, not by the cells themselves.
4. **Train one model per table** and average many of them.

## What are G1 to G9?

![Which recipe explains which generator?](figures/identification_matrix.png)

| | Recipe | | Recipe | | Recipe |
|---|---|---|---|---|---|
| **G1** | A real row, slightly disturbed | **G4** | Decision trees, column by column | **G7** | Adversarial random forest |
| **G2** | Two real rows cut and joined | **G5** | SMOTE | **G8** | CTGAN (probably) |
| **G3** | TVAE | **G6** | Diffusion model | **G9** | Marginals with weak links (an approximation) |

The host has not published the answers, so these are inferences. Seven of the nine recipes are the best fit for their generator in this test. G6 and G8 are not: the quick neural versions in this repo are too rough, and G8 stays a "probably". The second-place solution, published after the end, names the same family for G1 to G8 but a different one for G9. How each one was found, and the wrong turns: [docs/02-generators.md](docs/02-generators.md).

## How do you catch a good fake?

Cell by cell, a good fake looks perfect. What it gets wrong is how the cells belong together.

![Three clues](figures/three_clues.png)

The third clue is my favourite. If a column is the mean of 7 whole numbers, it can only be a multiple of 1/7. Real rows always obey this. A generator doesn't know the rule exists, so it breaks it in most rows, and no amount of realism elsewhere can hide that. More in [docs/03-clues.md](docs/03-clues.md).

## The road from 0.889 to 0.981

![Score timeline](figures/score_timeline.png)

The big jumps came from understanding the data: what the generators are and what real rows have in common. Bigger models and more averaging gave the small steps at the end.

## Try it

No competition data needed. The example invents a table, lets a "host" fake rows from hidden sources, and catches them:

```bash
git clone https://github.com/OsamaMonzer/tabular-turing-test.git
cd tabular-turing-test
pip install -e .
python examples/quickstart.py
```

```text
rule: grade_mean is a mean of N = count whole numbers (real rows pass 99.9%, shuffled 17.2%)
rule: grade_sd is a std of N = count whole numbers (real rows pass 99.9%, shuffled 23.2%)

     detection  + rules   naming
G1       0.970    1.000    0.830
G2       0.986    0.986    0.938
G4       1.000    1.000    0.872
G5       0.825    1.000    0.994
G7       0.985    1.000    0.829
G9       1.000    1.000    0.977

score without rules 0.934, with rules 0.952
```

To run it on the real competition tables, see [docs/06-reproducing.md](docs/06-reproducing.md).

## This code against the final submission

This repository is a **clean, compact rewrite** of the core ideas. It is not the exact competition code, which averaged many GPU models and hundreds of experiments.

| | Detection | Naming | Mean |
|---|---|---|---|
| Compact version, this repo (CPU, about 9 minutes on 4 cores, plus 20 for the neural copies) | 0.929 | 0.862 | 0.896 |
| Final submission, public leaderboard | about 0.990 | about 0.972 | 0.981 |

*The two rows are not measured the same way. The compact version is scored on the 40 labelled pairs of the training files, the final submission on the public leaderboard.*

## What's inside

| Path | Contents |
|---|---|
| [`src/tabturing/generators.py`](src/tabturing/generators.py) | G1, G2, G4, G5, G7 and G9 in NumPy and scikit-learn |
| [`src/tabturing/deep.py`](src/tabturing/deep.py) | G3, G6 and G8, the neural generators (optional) |
| [`src/tabturing/features.py`](src/tabturing/features.py) | Links, borders, value and category clues |
| [`src/tabturing/rules.py`](src/tabturing/rules.py) | Exact arithmetic for means and standard deviations |
| [`src/tabturing/model.py`](src/tabturing/model.py) | One model per table, built so that no copy meets its parent row |
| [`scripts/`](scripts) | Run on the competition data, identify the generators, draw the figures |
| [`docs/`](docs) | The full story in six short pages |

**Docs:** [1 The problem](docs/01-the-problem.md) · [2 The generators](docs/02-generators.md) · [3 The clues](docs/03-clues.md) · [4 The model](docs/04-model.md) · [5 Validation and lessons](docs/05-validation-and-lessons.md) · [6 Reproducing](docs/06-reproducing.md)

## Lessons I'm taking with me

- **Understand how the data was made before reaching for a bigger model.** Getting one generator's recipe right moved the score more than any single model change after it.
- **Test for leaks on purpose.** The best-looking validation scores were often the wrong ones. A classifier that can tell known real rows from unseen real rows has found a leak.
- **Decide what counts as success before looking at the result.** After hundreds of experiments, something always looks good by luck.

More, including everything that didn't work: [docs/05-validation-and-lessons.md](docs/05-validation-and-lessons.md).

## Data and licences

No competition data is included, nor anything made from its rows. Please download it from [Kaggle](https://www.kaggle.com/competitions/dal-tabular-turing/data). The code is under the [MIT licence](LICENSE). The full solution also used the pretrained models TabPFN 3.5 (Prior Labs) and LimiX-2 (StableAI), which have their own non-commercial licences and are not part of this repository. Built with PriorLabs-TabPFN.

## References

- Watson et al., [Adversarial random forests for density estimation and generative modeling](https://arxiv.org/abs/2205.09435), 2023
- Xu et al., [Modeling tabular data using conditional GAN](https://arxiv.org/abs/1907.00503), 2019 (CTGAN and TVAE)
- Kotelnikov et al., [TabDDPM: modelling tabular data with diffusion models](https://arxiv.org/abs/2209.15421), 2023
- McKenna et al., [Winning the NIST contest: a scalable and general approach to differentially private synthetic data](https://arxiv.org/abs/2108.04978), 2021 (MST)
- [Second-place notebook of this competition](https://www.kaggle.com/code/nadeembinshajahan/dal-2nd-place-rebuild-the-final-file), by nadeembinshajahan, 2026
- Chawla et al., [SMOTE: synthetic minority over-sampling technique](https://arxiv.org/abs/1106.1813), 2002
- Nowok et al., [synthpop: bespoke creation of synthetic data in R](https://doi.org/10.18637/jss.v074.i11), 2016
- Brown and Heathers, [The GRIM test](https://doi.org/10.1177/1948550616673876), 2017

Thanks to Mohamed Eltayeb for hosting a competition where looking closely pays off.
