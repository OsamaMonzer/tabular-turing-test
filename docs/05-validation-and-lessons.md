# 5. Validation, and what went wrong

With 40 labelled pairs and five submissions a day, the hard part is knowing whether an idea really works.

## Leaks along the way

**The parent row in the reference set.** A copy of row 17 sits right next to row 17. If row 17 is also in the reference set, the model learns "has a very close neighbour = fake". The host's fakes have no visible parents, so the clue is worthless on the test. Fix: make copies from one half of the real rows and compare them with the other half.

**Counting yourself.** "How often does this value occur?" counts the row itself for known rows but not for test rows. Early validation scores of 0.957 to 0.967 were inflated by this.

**Number precision.** One set of rows was stored with 16-bit numbers, another with 32-bit. The model could tell them apart.

**Fitting and scoring a rule on the same rows.** That inflated AUC by 0.02 to 0.03. Rules have to be fitted in folds as well.

A good general test: train a classifier on *known real rows against unseen real rows*. It must score 0.5. [`test_all.py`](../tests/test_all.py) has a small version of it.

## What validation can and can't tell

- **Gains on our own copies are flattering.** A judge for G1 against G4 won on 9 of 9 practice tables and then failed on the host's rows.
- **Gains on labelled rows shrink too.** One step gained 0.006 on the labelled pairs and 0.002 on the leaderboard. A few easy pairs carried most of it.
- **The public board is noisy.** It uses 20% of the rows. In simulated splits, public and private scores stayed within about 0.002 of each other in 90% of cases. The final scores were 0.98157 public and 0.97906 private, a drop of 0.0025, a little more than that range.
- **Write the pass mark down before the test.** After a few days there are hundreds of ideas, and some will look good by luck.

## Where points were lost

![Loss by generator](../figures/loss_by_generator.png)

Naming cost about twice as much as detection. The toughest question was G1 against G4: both return real values and stay close to a real row. A check with one constant column put the public split of the final model at roughly 0.990 for detection and 0.972 for naming.

## Ideas that did not help

- Many more random seeds of the same model. New information helps, more of the same doesn't.
- Better and better copies. A light model already scored nearly the same on our copies as on the host's rows.
- Feeding the exact rules to the models as columns. Adding them afterwards worked better.
- Balancing the generator shares in each table, clustering the likely fakes, nearest-neighbour smoothing of the names.
- Several other pretrained table models, which mostly repeated what TabPFN already knew.
- A last-day blend that looked good on our own copies. It failed the one look at labelled rows and scored the same 0.981.

## What better solutions did differently

First place reached 0.99132 on the private board and second place 0.98738. The [second-place solution](https://www.kaggle.com/code/nadeembinshajahan/dal-2nd-place-rebuild-the-final-file) is public and follows the same plan: rebuild the generators, train on the copies, add exact arithmetic. As far as its write-up shows, three things went further:

- **The right G9.** It uses TabularARGN where this solution used an approximation, and it corrected its G6 late as well.
- **Hidden parts, many times over.** It drew many random parts of the real rows, fitted the generators on each, and compared the copies with the rows left out. That is closer to what the host did than two fixed halves.
- **More kinds of models**, trained on far more copies.

Its detection score on the private board is about the same as this solution's on the public one, near 0.99. So the gap is mostly in naming, which fits the figure above.
