# 1. The problem

The [Dal Tabular Turing Test](https://www.kaggle.com/competitions/dal-tabular-turing) is a Turing test for tables. Real rows and artificial rows are mixed, and you have to pull them apart again.

## What you get

| | |
|---|---|
| Tables | 38, called T01 to T38. Between 10 and 30 anonymous columns each |
| Known real rows | 94,993 in total, between 844 and 8,826 per table |
| Labelled fakes | 2,000 in total: 40 (table, generator) pairs with 50 rows each |
| Test rows | 71,118, real and fake mixed |
| Generators | Nine, called G1 to G9. Each name means the same method in every table |

Column names, category names and number scales are all hidden, so there is no meaning to lean on. A column is just `f07`.

## What you predict

Ten numbers per test row: `synthetic` (how likely the row is fake) and `G1` to `G9` (how likely each generator made it).

```
score = 0.5 x detection AUC + 0.5 x naming AUC
```

Both parts are computed per (table, generator) pair and then averaged:

- **Detection** compares one generator's rows with the table's real rows.
- **Naming** compares one generator's rows with the *other* generators' rows. Real rows play no part in it.

The code is in [`metric.py`](../src/tabturing/metric.py).

## Three things that follow from the metric

1. **Only the order inside one table matters.** Scores never have to be comparable between tables, so every table can have its own model.
2. **Small groups count as much as big ones.** A generator with 30 rows in a table weighs the same as one with 700.
3. **Labels are too few to learn from directly.** There are 38 x 9 = 342 possible pairs and labels for only 40 of them. A model that needs labelled fakes for each pair has nothing to train on in most cases.

The third point shapes the whole solution: if labelled fakes are missing, make them. That needs to know what G1 to G9 are, which is [the next page](02-generators.md).
