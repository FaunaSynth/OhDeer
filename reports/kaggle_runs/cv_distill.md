# CV results: distill plan (full, folds [0, 1, 2, 3, 4])

4163 out-of-fold predictions (train + val; test not loaded). F1 at threshold 0.5, **scored on all labels** (as the judges will). `antler_certain` excludes the uncertain antler labels, for reference. Δ = experiment − baseline; 95% CI from a paired grid-cell bootstrap.

## Overall (out-of-fold)

| experiment | mean F1 | age F1 | antler F1 (all) | antler F1 (certain) | age AP | antler AP (all) | best epoch: median (range) |
|---|---|---|---|---|---|---|---|
| crop384_all_seed42 | 0.797 | 0.779 | 0.816 | 0.835 | 0.823 | 0.898 | (reused) |
| teacher_ensemble | 0.812 | 0.790 | 0.835 | 0.856 | 0.852 | 0.913 | 10 (4–15) |
| student_distilled | 0.801 | 0.788 | 0.813 | 0.832 | 0.841 | 0.889 | 10 (6–16) |

## Difference from `crop384_all_seed42` (✱ = CI excludes 0)

| experiment | Δ mean F1 | Δ age F1 | Δ antler F1 (all) |
|---|---|---|---|
| teacher_ensemble | +0.015 [+0.007, +0.024] ✱ | +0.011 [-0.000, +0.024] | +0.019 [+0.008, +0.031] ✱ |
| student_distilled | +0.004 [-0.007, +0.014] | +0.009 [-0.007, +0.026] | -0.002 [-0.016, +0.012] |

## Subgroups: age F1 / antler F1 (all) / antler recall

| subgroup | images | crop384_all_seed42 | teacher_ensemble | student_distilled |
|---|---|---|---|---|
| season=Jan-May | 1003 | 0.056 / 0.351 / 0.289 | 0.030 / 0.366 / 0.267 | 0.058 / 0.347 / 0.278 |
| season=Jun-Sep | 1775 | 0.865 / 0.813 / 0.759 | 0.876 / 0.834 / 0.780 | 0.872 / 0.794 / 0.764 |
| season=Oct-Dec | 1385 | 0.069 / 0.870 / 0.835 | 0.025 / 0.883 / 0.840 | 0.112 / 0.877 / 0.850 |
| uncertain antler label=False | 4073 | 0.779 / 0.835 / 0.804 | 0.790 / 0.856 / 0.815 | 0.788 / 0.832 / 0.814 |
| uncertain antler label=True | 90 | 0.000 / 0.448 / 0.289 | 0.000 / 0.421 / 0.267 | 0.000 / 0.435 / 0.278 |

Reproducibility: retrained seed-42 teacher vs saved seed-42 run, max |probability difference| = 0.00e+00.

## Age outside Jun-Sep (threshold 0.5 unless stated)

|  | crop384_all_seed42 | teacher_ensemble | student_distilled |
|---|---|---|---|
| young Oct-May found | 5 / 128 | 2 / 128 | 7 / 128 |
| adults Oct-May called young | 26 / 2260 | 17 / 2260 | 23 / 2260 |
| median p(young), young Oct-May | 0.006 | 0.018 | 0.016 |
| age AP Oct-May | 0.091 | 0.114 | 0.112 |
| age F1 Jun-Sep | 0.865 | 0.876 | 0.872 |
| age F1 at best threshold | 0.779 (at 0.50) | 0.797 (at 0.46) | 0.790 (at 0.43) |
