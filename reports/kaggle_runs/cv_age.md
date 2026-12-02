# CV results: age plan (full, seeds [42], folds [0, 1, 2, 3, 4])

4163 out-of-fold predictions (train + val; test not loaded). F1 at threshold 0.5, **scored on all labels** (as the judges will). `antler_certain` excludes the uncertain antler labels, for reference. Δ = experiment − baseline; 95% CI from a paired grid-cell bootstrap.

## Overall (out-of-fold)

| experiment | mean F1 | age F1 | antler F1 (all) | antler F1 (certain) | age AP | antler AP (all) | best epoch: median (range) |
|---|---|---|---|---|---|---|---|
| crop384_all | 0.797 | 0.779 | 0.816 | 0.835 | 0.823 | 0.898 | (reused) |
| crop384_all_young4 | 0.794 | 0.778 | 0.810 | 0.826 | 0.830 | 0.900 | 12 (7–18) |

## Difference from `crop384_all` (✱ = CI excludes 0)

| experiment | Δ mean F1 | Δ age F1 | Δ antler F1 (all) |
|---|---|---|---|
| crop384_all_young4 | -0.003 [-0.017, +0.011] | -0.000 [-0.018, +0.019] | -0.006 [-0.024, +0.011] |

## Subgroups: age F1 / antler F1 (all) / antler recall

| subgroup | images | crop384_all | crop384_all_young4 |
|---|---|---|---|
| season=Jan-May | 1003 | 0.056 / 0.351 / 0.289 | 0.133 / 0.416 / 0.356 |
| season=Jun-Sep | 1775 | 0.865 / 0.813 / 0.759 | 0.863 / 0.794 / 0.747 |
| season=Oct-Dec | 1385 | 0.069 / 0.870 / 0.835 | 0.045 / 0.868 / 0.822 |
| uncertain antler label=False | 4073 | 0.779 / 0.835 / 0.804 | 0.779 / 0.826 / 0.791 |
| uncertain antler label=True | 90 | 0.000 / 0.448 / 0.289 | 0.000 / 0.525 / 0.356 |

## Age outside Jun-Sep (threshold 0.5 unless stated)

|  | crop384_all | crop384_all_young4 |
|---|---|---|
| young Oct-May found | 5 / 128 | 7 / 128 |
| adults Oct-May called young | 26 / 2260 | 28 / 2260 |
| median p(young), young Oct-May | 0.006 | 0.000 |
| age AP Oct-May | 0.091 | 0.100 |
| age F1 Jun-Sep | 0.865 | 0.863 |
| age F1 at best threshold | 0.779 (at 0.50) | 0.780 (at 0.65) |
