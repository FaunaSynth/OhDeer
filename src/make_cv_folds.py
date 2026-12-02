"""5-fold grouped cross-validation folds for the competition track (train + val only).

The test split stays locked: it is kept for one final check of the competition
model. Train + val (4,163 readable images) are split into 5 folds by grid cell
(the same leakage-safe unit as `make_splits.py`), stratified on class x study
area. Several seeds are tried and the most balanced assignment is kept.

Writes data/processed/cv_folds.csv (filename, cv_fold) and a copy into
kaggle/oh-deer-support/ for the Kaggle dataset, plus reports/competition/cv_folds.md.
"""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from make_splits import RELATED_GROUPS

PROJECT_DIR = Path(__file__).resolve().parent.parent
MANIFEST_CSV = PROJECT_DIR / "data" / "processed" / "manifest.csv"
OUT_CSV = PROJECT_DIR / "data" / "processed" / "cv_folds.csv"
KAGGLE_COPY = PROJECT_DIR / "kaggle" / "oh-deer-support" / "cv_folds.csv"
REPORT_MD = PROJECT_DIR / "reports" / "competition" / "cv_folds.md"

N_FOLDS = 5
GROUP = "grid_cell"
SEEDS = range(300)


def subgroup(rows):
    """Class, with the two hard subgroups split out so every fold gets its share of them:
    young deer outside Jun-Sep (no spots) and uncertain antler labels (likely shed bucks)."""
    label = rows["class_label"].copy()
    label[(rows["age_status"] == "YOUNG") & ~rows["month"].between(6, 9)] = "young_Oct_May"
    label[rows["antler_label_uncertain"]] = "antlered_uncertain"
    return label


def assign(rows, seed):
    strata = rows["subgroup"] + "|" + rows["study_area"]
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    folds = np.empty(len(rows), dtype=int)
    for fold, (_, idx) in enumerate(sgkf.split(rows, strata, rows[GROUP])):
        folds[idx] = fold
    return folds


def deviation(rows, folds):
    """Worst deviation from an even split, in percentage points (lower is better)."""
    size_dev = np.abs(np.bincount(folds) / len(folds) - 1 / N_FOLDS).max() * 100
    parts = {}
    for column in ["subgroup", "study_area"]:
        share = pd.crosstab(folds, rows[column], normalize="index")
        parts[column] = (share - rows[column].value_counts(normalize=True)).abs().max().max() * 100
    return size_dev + parts["subgroup"] + 0.5 * parts["study_area"], size_dev, parts


def main():
    manifest = pd.read_csv(MANIFEST_CSV)
    rows = manifest[manifest["split"].isin(["train", "val"]) & manifest["image_readable"]].reset_index(drop=True)
    rows["subgroup"] = subgroup(rows)

    best = None
    for seed in SEEDS:
        folds = assign(rows, seed)
        total, size_dev, parts = deviation(rows, folds)
        if best is None or total < best[0]:
            best = (total, seed, folds, size_dev, parts)
    _, seed, folds, size_dev, parts = best
    rows["cv_fold"] = folds

    leaks = {c: int((rows.groupby(c)["cv_fold"].nunique() > 1).sum()) for c in RELATED_GROUPS}
    assert not any(leaks.values()), leaks

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows[["filename", "cv_fold"]].to_csv(OUT_CSV, index=False)
    shutil.copy(OUT_CSV, KAGGLE_COPY)

    table = rows.groupby("cv_fold").agg(images=("filename", "size"), grid_cells=(GROUP, "nunique"))
    table = table.join(pd.crosstab(rows["cv_fold"], rows["subgroup"]))

    lines = ["# Competition CV folds", "",
             f"Built by `src/make_cv_folds.py`. {len(rows)} readable train + val images, {N_FOLDS} folds grouped by "
             f"`{GROUP}`, stratified on subgroup x study area. Subgroups: the three classes, with young deer "
             "outside Jun-Sep and uncertain antler labels split out. Test split not included (locked).", "",
             f"Seed {seed} of {len(SEEDS)} kept. Worst deviation: size {size_dev:.2f} pts, subgroup share "
             f"{parts['subgroup']:.2f} pts, study-area share {parts['study_area']:.2f} pts.", "",
             "Leakage (groups crossing folds): " + ", ".join(f"{k} {v}" for k, v in leaks.items()), "",
             "| fold | " + " | ".join(table.columns) + " |", "|---|" + "---|" * len(table.columns)]
    lines += [f"| {i} | " + " | ".join(str(v) for v in r) + " |" for i, r in table.iterrows()]
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
