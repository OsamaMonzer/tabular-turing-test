# 4. From clues to a submission

```mermaid
flowchart LR
    R[Known real rows<br/>of one table] --> S{Split in two}
    S --> A[Half A]
    S --> B[Half B]
    A -->|nine recipes| CA[Copies of A]
    CA --> F[Clues of A and its copies<br/>measured against B]
    A --> F
    B -.reference.-> F
    F --> M[Model for this table<br/>real, G1, ..., G9]
    T[Test rows] --> M
    M --> D[synthetic]
    M --> N[G1 ... G9]
```

The same is done with the halves swapped. Every table gets its own model.

## The compact version (this repository)

[`model.py`](../src/tabturing/model.py) trains extremely randomised trees and gradient boosting on ten classes and averages their log probabilities. Then:

- `synthetic` = log odds of "any generator" against "real"
- `G1` to `G9` = odds of that generator against the other eight, with the real class taken out

It runs on a normal CPU.

## The full solution

The submitted files had the same structure with more and stronger parts:

| Part | What it is |
|---|---|
| **TabPFN 3.5** | A transformer pretrained on tables, one fit per table. Used in two ways: each generator against real rows (best for detection) and all ten classes at once (best for naming). Also with weights tuned further on our own copies |
| **LimiX-2** | A second pretrained table model, for detection. It makes different mistakes, so it helps the average |
| **Tree models** | LightGBM and extra trees on the same clues, and on plain columns |
| **Learning from test rows** | Confident predictions on test rows go back into training as soft labels. The host allows this as long as it is automatic |
| **Generator list per table** | Each test table seems to hold only 4 to 8 of the nine generators. A step estimates which, and lowers the rest in naming |
| **Exact rules** | Evidence from the arithmetic, added as log odds after the models |
| **Linked tables** | Evidence from rows that also appear in another table |

The parts are averaged as log odds with weights set by hand. Learned weights were no better.

**Two final files.** Both final submissions share all of the above and scored 0.981 on the public board. They differ in one thing: one of them adds four extra row rules, for T13, T16, T38 and T05. This write-up describes the version without them.

## Pretrained models used

Both were public before the competition's cut-off date of 14 December 2026. No weights are in this repository.

- TabPFN 3.5 by Prior Labs, under the TABPFN-3.5 Non-Commercial License.
- LimiX-2 by StableAI, under its non-commercial licence.
