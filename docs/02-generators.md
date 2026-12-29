# 2. Working out the nine generators

The host named the generators only G1 to G9. The plan was to find a recipe for each, run it on all 38 tables, and so get as many labelled fakes as needed.

## How a recipe is tested

1. Guess a recipe and make copies from the known real rows.
2. Train a classifier to tell the host's 50 labelled rows from those copies.
3. If its AUC is near 0.5, it can't tell them apart and the recipe fits. If it is near 1, look at *which clue* gave the copies away. That clue is the next hint.

![Identification matrix](../figures/identification_matrix.png)

The matrix runs this test for all nine generators against all nine recipes in this repository ([`identify_generators.py`](../scripts/identify_generators.py)). Rows are the host's generators, columns are our recipes.

For seven of the nine generators the right recipe is also the best fit. The copies of G1 (0.56) and G2 (0.58) are nearly perfect.

**G6 and G8 are the exceptions, and the diagonal is not the lowest there.** Both are neural networks, and this repository trains one small, quick version of each. The competition used a fuller diffusion model and a mix of many CTGAN runs. A single training run also has habits of its own, so two runs of the same method never match exactly. That fuller model did match G6 well in some tables. G8 stays a "probably": it behaves like CTGAN, but no copy ever matched it well.

With 50 host rows per pair, single cells are uncertain by a few hundredths.

## The nine recipes

| | What it does | How it gave itself away |
|---|---|---|
| **G1** | Takes one real row and disturbs it: each number becomes another real value of the column, at most 5.5% of the ranks away. About 18% of the category cells are redrawn | Every number exists in the real data, neighbouring columns are slightly off, categories sometimes clash |
| **G2** | Cuts two real rows at the same columns and joins them: 40% of the columns from one, 60% from the other | Links inside each part are perfect, links across the cut are gone |
| **G3** | TVAE, a variational autoencoder | Smooth numbers, never outside the real range, extremes are rare |
| **G4** | Decision trees, one column after the other (CART synthesis). New values are real values from the same leaf | Every number exists in the real data, no category clashes, tight links blurred |
| **G5** | SMOTE: a point on the straight line between two similar real rows | Links survive, but values have never been seen before |
| **G6** | Diffusion model of the TabDDPM type | Good links, numbers pile up at the ends of the range |
| **G7** | Adversarial random forest | Good shape locally, cut off exactly at the smallest and largest value |
| **G8** | CTGAN, a generative adversarial network | Single columns look right, links are mostly gone |
| **G9** | Approximated by MST-type private marginals: 64 equal-count bins per number, one tree of column pairs, strong noise | Values uniform inside bins, nothing beyond the outer 0.5%, links nearly gone |

They fall into two families with very different problems:

- **Copying generators (G1, G2, G4, G5)** reuse real values. Their rows look excellent cell by cell. They are hard to *detect*.
- **Trained generators (G3, G6, G7, G8, G9)** draw new values from a model. Most are easy to detect, but they look like each other, so they are hard to *name*.

![Gallery](../figures/generator_gallery.png)

## Wrong turns worth knowing

- **G1 looked like decision trees** for a full day, because trees also return real values. The disturbed row fitted much better. Swapping the recipe, together with better G3 and G8 copies, took the public score from 0.950 to 0.961.
- **G2 first looked like two independent halves.** The real rule is a fixed 40/60 cut per table. The cut can be read off the data: two G2 rows made from the same hidden row agree on every column of one side. [`g2_columns.json`](../configs/g2_columns.json) lists the cuts, with how sure we are of each.
- **"G5 is not SMOTE"** was an early conclusion that turned out to be wrong. The parent rows are not in the files, so tests that searched for them failed.
- **Rounding matters more than the model.** Real columns are rounded to a grid. A copy with too many decimals is trivially easy to spot, and every comparison is then misleading. `snap_to_grid` takes care of it.

## Checked against another solution

The host has not published what the generators are, so everything here is inferred from the data. After the competition the [second-place team](https://www.kaggle.com/code/nadeembinshajahan/dal-2nd-place-rebuild-the-final-file) published its solution. It names the same families for G1 to G8. For **G9** it names TabularARGN, a neural autoregressive model, and reports that getting G9 and G6 exactly right raised its score. The MST-type recipe here is then only an approximation. It fits because G9's rows look like values drawn evenly inside equal-count bins with weak links, but the real model probably keeps more of the links.

## The source rows are hidden

Most importantly, the host made its fakes from real rows that are **not** in the training files. You can't find a fake's parent by looking for it. Copies made for training have to respect that too, see [validation](05-validation-and-lessons.md).

Code: [`generators.py`](../src/tabturing/generators.py) for the six that run on NumPy and scikit-learn, [`deep.py`](../src/tabturing/deep.py) for the three neural ones.
