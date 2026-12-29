# 6. Running it, and what is not here

## Without any data

```bash
pip install -e .
python examples/quickstart.py
```

Makes a table, lets a "host" fake rows from hidden sources, and catches them. Takes under a minute.

## On the competition tables

1. Accept the rules on the [competition page](https://www.kaggle.com/competitions/dal-tabular-turing) and download the data. Unzip it so that a folder holds `train/` and `test/`.
2. Install the neural generators as well: `pip install -e ".[deep]"`
3. Run:

```bash
export OMP_NUM_THREADS=1    # one thread per worker

# score the 40 labelled pairs
python scripts/run_competition.py --data path/to/data --cache .cache --out results/compact_full.json

# also write a submission file
python scripts/run_competition.py --data path/to/data --cache .cache --submission submission.csv

# the matrix of generators against recipes
python scripts/identify_generators.py --data path/to/data --cache .cache
```

On 4 CPU cores, making the neural copies takes about 20 minutes (once, then they are cached), scoring the labelled pairs about 9 and the matrix about 3. Expected result:

```text
40 labelled pairs: detection 0.9290, naming 0.8623, mean 0.8956
```

Library versions can change the last digits. `results/` holds these numbers per pair. Naming is scored against our own held-out copies of the other generators, because a training table has labelled rows from three generators at most. Without `--cache` the three neural generators are skipped, which is faster but leaves G3, G6 and G8 without a name.

The labelled fakes are not used for training. They did help to work out the recipes and the G2 cuts, so the score on them is somewhat optimistic.

## Figures and tests

```bash
pip install -e ".[deep,figures,dev]"
python scripts/make_figures.py
pytest
```

## What is not in this repository

- **Competition data**, or anything made from its rows: copies, scores per row, trained weights. Please get the data from Kaggle.
- **The exact code of the final submissions.** That was a week of fast experiments, spread over hundreds of scripts and about 90 hours of GPU time by our estimate. This repository is a clean rewrite of its core ideas. It scores lower than the final submission and does not rebuild it.
- **A full repeat of the training.** The final files can be rebuilt exactly from saved model scores. The GPU training behind those scores was never repeated from start to finish, and a repeat would come out close, not identical.
