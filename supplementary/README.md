# SPO-DDI fold-level evaluation data

[S1_Data.csv](S1_Data.csv) contains 80 held-out test summaries for 16 configurations evaluated on five predefined DDInter splits. Each configuration covers 91,384 labeled interactions across folds 0–4. The same test records recur across configurations.

## Reproducing the reported summaries

Group by `model`. Compute the unweighted arithmetic mean and population standard deviation (ddof = 0) of the five values for each performance metric. Sum record counts and directional errors across the five folds. Use full precision before rounding.

- `accuracy`, `macro_F1`, and `macro_recall` are fractions. The macro metrics give each grade equal weight.
- `QWK` is quadratic weighted kappa. `ordinal_MAE` is mean absolute error in grades, with Minor, Moderate and Major encoded as 0, 1 and 2.
- `Minor_as_Major` and `Major_as_Minor` count errors spanning two grades. The first grade is the annotated grade.
- Each grade has a true count, number correctly classified, precision, recall and F1.

SPO-DDI is the full PairGate model. Global-PM is a separately trained parameter-matched control. O-A and O-C share a checkpoint with isolated ordinal gradients. O-B and O-D share a jointly trained checkpoint. O-A and O-B use classifier probabilities alone. O-C and O-D combine classifier and ordinal probabilities with ordinal weight 0.15.

The CSV contains aggregate metrics only. See [input specifications](../docs/DATA.md) for the separately required training inputs.
