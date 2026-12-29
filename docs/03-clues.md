# 3. The clues that expose a fake

A good fake has no strange cell. What it gets wrong is how the cells fit together. All clues compare a row with a set of real *reference* rows of the same table.

![Three clues](../figures/three_clues.png)

*Drawn from the made-up table in [`toy.py`](../src/tabturing/toy.py), not from competition data.*

## Tight links

In 27 of the 38 tables, some numbers follow others almost exactly, for example a total that is nearly a weighted sum of its parts. Fakes miss by a little. Ranks and normal scores, the usual inputs for such models, are too coarse to show it.

For each link the code finds the 12 to 16 closest reference rows, fits a straight line on them and measures the miss, both absolute and relative to the local noise. This was the biggest single step in detection.

## Borders

Real rows often fill only part of the space: a net amount never exceeds the gross amount, an end never comes before a start. Nobody has to know what the columns mean. The convex hull of the real rows in two or three columns draws the border, and the feature is the signed distance to it.

## Exact arithmetic

The most surprising find. Suppose a table holds a mean of N whole numbers and N itself. With N = 7 the mean can only be a multiple of 1/7, so after rounding most values are simply impossible:

| N | Mean | Possible? |
|---|---|---|
| 7 | 3.286 | yes, 23/7 |
| 7 | 3.300 | no, 23/7 = 3.286 and 24/7 = 3.429 |

Psychologists use the same check to find errors in published papers, under the name GRIM test. It also works for standard deviations. In many competition tables, columns like this were hidden behind rescaling: first find the grid a column sits on, then test which whole-number column, shifted by a constant, makes the arithmetic work. In some tables N wasn't even in the data and had to be inferred from several columns that share it.

Two rules for using it:

- **Known real rows must pass almost always, and must fail often when N is shuffled.** Without the second test you collect coincidences.
- **Only a broken rule is evidence.** A row that passes can still be fake, because G2 copies both cells from the same real row when they lie on the same side of the cut.

[`rules.py`](../src/tabturing/rules.py) holds a clean version for tables in their original units. The rescaled version used in the competition is much longer and is not included.

## Values and categories

- Has this exact number been seen before, and how often? Copying generators repeat values, trained ones invent them.
- How many cells lie outside the known range?
- How common is each pair of categories, and how many categories match the closest real row?

## Related tables

Some competition tables contain some of the same rows. A test row that fits a row of a linked table exactly is probably real. One that fits with small changes was probably made from it. The host confirmed that using the competition's tables together is allowed. This part is only in the full solution.

## What each group adds

![Ablation](../figures/compact_ablation.png)

Mean AUC over the 40 labelled pairs, for the compact version in this repository:

| Clues | Detection | Naming |
|---|---|---|
| Single values | 0.828 | 0.786 |
| + links | 0.917 | 0.852 |
| + borders | 0.920 | 0.857 |
| + categories | 0.929 | 0.862 |

**Links do most of the work:** +0.089 in detection (standard error 0.017) and +0.065 in naming. Borders and categories add a little each, between one and two and a half standard errors, so their exact size is uncertain. The order matters too: a border often marks the edge of a link, so part of what borders could do is already done by the links. The exact rules are not in this table, because the compact version doesn't use them on the competition tables.
