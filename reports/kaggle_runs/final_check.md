# Final competition model: test check

Ensemble of seeds [42, 43, 44], trained on train + val (4163 photos) for 10 epochs; evaluated once on the test split (716 photos, given boxes). Thresholds age 0.5, antler 0.48. 95% CIs from a grid-cell bootstrap. The test split was also used once, for the frozen research model (8 Nov); no competition-track choice was made on it.

| | age F1 | antler F1 (all labels) | mean F1 | antler F1 (certain) | age AP | antler AP |
|---|---|---|---|---|---|---|
| one model (seed 42) | 0.722 | 0.840 | 0.781 | 0.849 | 0.832 | 0.927 |
| **ensemble** | **0.780** [0.642, 0.887] | **0.853** [0.814, 0.885] | **0.817** [0.736, 0.877] | 0.861 | 0.834 | 0.943 |

Frozen research model on the same test split (8 Nov): age 0.807, antler (all) 0.845, mean 0.826.

## By season (ensemble)

| season | photos | young | age F1 | antlered | antler F1 (all) |
|---|---|---|---|---|---|
| Jan-May | 214 | 19 | 0.000 | 29 | 0.644 |
| Jun-Sep | 269 | 104 | 0.937 | 80 | 0.852 |
| Oct-Dec | 233 | 13 | 0.000 | 107 | 0.912 |
