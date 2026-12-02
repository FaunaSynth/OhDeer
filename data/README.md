# Data

The competition photos and labels are not part of this repository. The `ohdeer`
tool and its tests need none of them; only the research code in `src/` and
`kaggle/` does.

To rerun the research code, download the competition data (Kaggle: Snapshot
Wisconsin "Oh Deer") and place it here:

```
data/raw/Snapshot_WI-Oh_Deer_data-v2.csv
data/raw/Snapshot_WI-Oh_Deer_Photos/Deer/*.jpg
```

Then build the derived files, in this order:

| Step | Command | Writes |
|---|---|---|
| 1 | `python src/build_manifest.py` | `data/processed/manifest.csv`: one row per photo, checked |
| 2 | `python src/make_splits.py` | `data/processed/splits.csv`: train / val / test, grouped by DNR grid cell |
| 3 | `python src/make_cv_folds.py` | `data/processed/cv_folds.csv`: 5 grouped CV folds over train + val, and the Kaggle upload folder `kaggle/oh-deer-support/` |
| 4 | `python src/prepare_crops.py`, `python src/image_conditions.py` | `data/crops/`: 224 px deer crops for the inspection scripts; colour / infrared per crop |

Training and cross-validation run on Kaggle (`kaggle/ohdeer_cv.ipynb`,
`kaggle/ohdeer_final.ipynb`); their outputs go to `outputs/kaggle/`.
