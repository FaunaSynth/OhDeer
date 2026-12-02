# CV results: labels plan (full, seeds [42], folds [0, 1, 2, 3, 4])

4163 out-of-fold predictions (train + val; test not loaded). F1 at threshold 0.5, **scored on all labels** (as the judges will). `antler_certain` excludes the uncertain antler labels, for reference. Δ = experiment − baseline; 95% CI from a paired grid-cell bootstrap.

## Overall (out-of-fold)

| experiment | mean F1 | age F1 | antler F1 (all) | antler F1 (certain) | age AP | antler AP (all) | best epoch: median (range) |
|---|---|---|---|---|---|---|---|
| crop384_masked | 0.796 | 0.782 | 0.809 | 0.827 | 0.837 | 0.896 | 9 (5–10) |
| crop384_all | 0.797 | 0.779 | 0.816 | 0.835 | 0.823 | 0.898 | 9 (5–15) |

## Difference from `crop384_masked` (✱ = CI excludes 0)

| experiment | Δ mean F1 | Δ age F1 | Δ antler F1 (all) |
|---|---|---|---|
| crop384_all | +0.002 [-0.014, +0.015] | -0.004 [-0.030, +0.019] | +0.007 [-0.010, +0.022] |

## Subgroups: age F1 / antler F1 (all) / antler recall

| subgroup | images | crop384_masked | crop384_all |
|---|---|---|---|
| season=Jan-May | 1003 | 0.100 / 0.366 / 0.289 | 0.056 / 0.351 / 0.289 |
| season=Jun-Sep | 1775 | 0.872 / 0.802 / 0.778 | 0.865 / 0.813 / 0.759 |
| season=Oct-Dec | 1385 | 0.045 / 0.862 / 0.834 | 0.069 / 0.870 / 0.835 |
| uncertain antler label=False | 4073 | 0.783 / 0.827 / 0.811 | 0.779 / 0.835 / 0.804 |
| uncertain antler label=True | 90 | 0.000 / 0.448 / 0.289 | 0.000 / 0.448 / 0.289 |
