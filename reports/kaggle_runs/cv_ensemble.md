# CV results: ensemble plan (full, folds [0, 1, 2, 3, 4])

4163 out-of-fold predictions (train + val; test not loaded). F1 at threshold 0.5, **scored on all labels** (as the judges will). `antler_certain` excludes the uncertain antler labels, for reference. Δ = experiment − baseline; 95% CI from a paired grid-cell bootstrap.

## Overall (out-of-fold)

| experiment | mean F1 | age F1 | antler F1 (all) | antler F1 (certain) | age AP | antler AP (all) | best epoch: median (range) |
|---|---|---|---|---|---|---|---|
| crop384_all_seed42 | 0.797 | 0.779 | 0.816 | 0.835 | 0.823 | 0.898 | (reused) |
| crop384_all_seed43 | 0.801 | 0.788 | 0.814 | 0.831 | 0.838 | 0.897 | 10 (7–11) |
| crop384_all_seed44 | 0.794 | 0.774 | 0.814 | 0.831 | 0.835 | 0.891 | 11 (4–14) |
| ensemble_3seeds | 0.812 | 0.790 | 0.835 | 0.856 | 0.852 | 0.913 | (ensemble) |

## Difference from `crop384_all_seed42` (✱ = CI excludes 0)

| experiment | Δ mean F1 | Δ age F1 | Δ antler F1 (all) |
|---|---|---|---|
| crop384_all_seed43 | +0.004 [-0.007, +0.016] | +0.010 [-0.007, +0.029] | -0.002 [-0.016, +0.012] |
| crop384_all_seed44 | -0.003 [-0.019, +0.012] | -0.005 [-0.029, +0.021] | -0.002 [-0.019, +0.015] |
| ensemble_3seeds | +0.015 [+0.007, +0.024] ✱ | +0.011 [-0.000, +0.024] | +0.019 [+0.008, +0.031] ✱ |

## Subgroups: age F1 / antler F1 (all) / antler recall

| subgroup | images | crop384_all_seed42 | crop384_all_seed43 | crop384_all_seed44 | ensemble_3seeds |
|---|---|---|---|---|---|
| season=Jan-May | 1003 | 0.056 / 0.351 / 0.289 | 0.163 / 0.397 / 0.322 | 0.103 / 0.406 / 0.322 | 0.030 / 0.366 / 0.267 |
| season=Jun-Sep | 1775 | 0.865 / 0.813 / 0.759 | 0.873 / 0.806 / 0.770 | 0.866 / 0.806 / 0.747 | 0.876 / 0.834 / 0.780 |
| season=Oct-Dec | 1385 | 0.069 / 0.870 / 0.835 | 0.136 / 0.865 / 0.841 | 0.043 / 0.864 / 0.815 | 0.025 / 0.883 / 0.840 |
| uncertain antler label=False | 4073 | 0.779 / 0.835 / 0.804 | 0.789 / 0.831 / 0.812 | 0.774 / 0.831 / 0.787 | 0.790 / 0.856 / 0.815 |
| uncertain antler label=True | 90 | 0.000 / 0.448 / 0.289 | 0.000 / 0.487 / 0.322 | 0.000 / 0.487 / 0.322 | 0.000 / 0.421 / 0.267 |

## Age outside Jun-Sep (threshold 0.5 unless stated)

|  | crop384_all_seed42 | crop384_all_seed43 | crop384_all_seed44 | ensemble_3seeds |
|---|---|---|---|---|
| young Oct-May found | 5 / 128 | 13 / 128 | 6 / 128 | 2 / 128 |
| adults Oct-May called young | 26 / 2260 | 33 / 2260 | 37 / 2260 | 17 / 2260 |
| median p(young), young Oct-May | 0.006 | 0.004 | 0.004 | 0.018 |
| age AP Oct-May | 0.091 | 0.139 | 0.096 | 0.114 |
| age F1 Jun-Sep | 0.865 | 0.873 | 0.866 | 0.876 |
| age F1 at best threshold | 0.779 (at 0.50) | 0.789 (at 0.52) | 0.774 (at 0.50) | 0.797 (at 0.46) |
