"""Create leakage-free train/val/test splits, grouped by grid cell.

Every related-image group (burst trigger, capture event, duplicate group,
camera) lies inside a single grid cell, so splitting whole grid cells keeps all
of them on one side. Cameras in the same cell can't be told apart by location,
so the cell, not the camera, is the safe unit.

Method: StratifiedGroupKFold into N_FOLDS folds of ~5% each, stratified on
class x study area; folds then become train (14) / val (3) / test (3). Several
seeds are tried and the one closest to the target sizes and class mix is kept.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_DIR = Path(__file__).resolve().parent.parent
MANIFEST_CSV = PROJECT_DIR / "data" / "processed" / "manifest.csv"
SPLITS_CSV = PROJECT_DIR / "data" / "processed" / "splits.csv"
REPORT_MD = PROJECT_DIR / "reports" / "split_report.md"

GROUP = "grid_cell"
N_FOLDS = 20
SPLIT_FOLDS = {"train": 14, "val": 3, "test": 3}
TARGET = {name: n / N_FOLDS for name, n in SPLIT_FOLDS.items()}
SEEDS = range(300)
SPLITS = list(SPLIT_FOLDS)
CLASSES = ["antlered_adult", "antlerless_adult", "antlerless_young"]
# Groups that must never cross partitions.
RELATED_GROUPS = ["trigger_id", "capture_event_group", "duplicate_group",
                  "camera_location_seq_no", "grid_cell"]
# Grid centres closer than this count as neighbouring cells (covers diagonals).
NEIGHBOUR_KM = 2.5


def fold_to_split():
    names = []
    for name, n in SPLIT_FOLDS.items():
        names += [name] * n
    return np.array(names)


def assign(manifest, seed):
    strata = manifest["class_label"] + "|" + manifest["study_area"]
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    folds = np.empty(len(manifest), dtype=int)
    for fold, (_, test_idx) in enumerate(sgkf.split(manifest, strata, manifest[GROUP])):
        folds[test_idx] = fold
    return folds, fold_to_split()[folds]


def share_table(manifest, splits, column):
    return pd.crosstab(splits, manifest[column], normalize="index").reindex(SPLITS)


def score(manifest, splits):
    """Worst deviation from target, in percentage points (lower is better)."""
    sizes = pd.Series(splits).value_counts(normalize=True)
    size_dev = max(abs(sizes.get(name, 0) - TARGET[name]) for name in SPLITS) * 100
    overall_class = manifest["class_label"].value_counts(normalize=True)
    class_dev = (share_table(manifest, splits, "class_label") - overall_class).abs().max().max() * 100
    overall_area = manifest["study_area"].value_counts(normalize=True)
    area_dev = (share_table(manifest, splits, "study_area") - overall_area).abs().max().max() * 100
    return size_dev + class_dev + 0.5 * area_dev, size_dev, class_dev, area_dev


def search(manifest):
    best = None
    for seed in SEEDS:
        folds, splits = assign(manifest, seed)
        total, size_dev, class_dev, area_dev = score(manifest, splits)
        if best is None or total < best["score"]:
            best = {"seed": seed, "score": total, "folds": folds, "splits": splits,
                    "size_dev": size_dev, "class_dev": class_dev, "area_dev": area_dev}
    return best


def check_leakage(manifest):
    rows = []
    for column in RELATED_GROUPS:
        per_group = manifest.groupby(column)["split"].nunique()
        rows.append({"group": column, "groups": len(per_group),
                     "crossing partitions": int((per_group > 1).sum())})
    return pd.DataFrame(rows)


def neighbour_exposure(manifest):
    """Share of each split's images whose grid cell borders a cell in another split."""
    cells = manifest.drop_duplicates(GROUP).set_index(GROUP)
    lat = np.radians(cells["grid_lat"].to_numpy())
    lon = np.radians(cells["grid_lon"].to_numpy())
    a = (np.sin((lat[:, None] - lat) / 2) ** 2
         + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2)
    km = 6371 * 2 * np.arcsin(np.sqrt(a))
    np.fill_diagonal(km, np.inf)
    split = cells["split"].to_numpy()
    exposed = {}
    for name in SPLITS:
        other = (km <= NEIGHBOUR_KM) & (split[None, :] != name)
        border = pd.Series(other.any(axis=1), index=cells.index)
        in_split = manifest["split"] == name
        exposed[name] = float(manifest.loc[in_split, GROUP].map(border).mean() * 100)
    return exposed


def counts_and_shares(manifest, column, order=None):
    counts = pd.crosstab(manifest["split"], manifest[column]).reindex(SPLITS)
    if order is not None:
        counts = counts.reindex(columns=order, fill_value=0)
    shares = counts.div(counts.sum(axis=1), axis=0) * 100
    table = counts.astype(str) + " (" + shares.round(1).astype(str) + "%)"
    total = manifest[column].value_counts().reindex(counts.columns)
    table.loc["all"] = total.astype(str) + " (" + (total / total.sum() * 100).round(1).astype(str) + "%)"
    return counts, table


def markdown_table(df, index_name):
    df = df.reset_index().rename(columns={"index": index_name, "split": index_name})
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, rule, *rows])


def write_report(manifest, best, leakage, exposure):
    sizes = manifest.groupby("split").agg(
        images=("filename", "size"),
        grid_cells=(GROUP, "nunique"),
        cameras=("camera_location_seq_no", "nunique"),
        capture_events=("capture_event_group", "nunique"),
    ).reindex(SPLITS)
    sizes["share %"] = (sizes["images"] / len(manifest) * 100).round(1)
    sizes["target %"] = [round(TARGET[name] * 100) for name in SPLITS]

    class_counts, class_table = counts_and_shares(manifest, "class_label", CLASSES)
    _, age_table = counts_and_shares(manifest, "age_status")
    _, antler_table = counts_and_shares(manifest, "antler_status")
    _, area_table = counts_and_shares(manifest, "study_area")
    _, year_table = counts_and_shares(manifest, "year")
    month_table = (pd.crosstab(manifest["split"], manifest["month"], normalize="index")
                   .reindex(SPLITS) * 100).round(1)

    unreadable = manifest.loc[~manifest["image_readable"], ["filename", "split"]]

    lines = [
        "# Dataset splits",
        "",
        f"Built by `src/make_splits.py`. Assignments: `data/processed/splits.csv`.",
        "",
        "## Method",
        "",
        f"- **Split unit: grid cell** (`{GROUP}`), {manifest[GROUP].nunique()} groups. "
        "Every burst, capture event, duplicate group and camera lies inside one cell, "
        "and cameras sharing a cell can't be told apart by location, so whole cells are kept together.",
        f"- **StratifiedGroupKFold**, {N_FOLDS} folds (~5% each), stratified on class x study area. "
        f"Folds -> train {SPLIT_FOLDS['train']}, val {SPLIT_FOLDS['val']}, test {SPLIT_FOLDS['test']}.",
        f"- {len(SEEDS)} seeds tried; seed **{best['seed']}** kept. Worst deviation from target: "
        f"size {best['size_dev']:.2f} pts, class share {best['class_dev']:.2f} pts, "
        f"study-area share {best['area_dev']:.2f} pts.",
        "- The `fold` column is kept so the 14 training folds can be reused for grouped "
        "cross-validation.",
        "",
        "## Sizes",
        "",
        markdown_table(sizes, "split"),
        "",
        "## Leakage check",
        "",
        markdown_table(leakage.set_index("group"), "group"),
        "",
        "## Class distribution (count and share within split)",
        "",
        markdown_table(class_table, "split"),
        "",
        f"Smallest class count in any split: {int(class_counts.min().min())}.",
        "",
        "### Age",
        "",
        markdown_table(age_table, "split"),
        "",
        "### Antlers",
        "",
        markdown_table(antler_table, "split"),
        "",
        "## Study area",
        "",
        markdown_table(area_table, "split"),
        "",
        "## Year",
        "",
        markdown_table(year_table, "split"),
        "",
        "## Month (share of split's images, %)",
        "",
        markdown_table(month_table, "split"),
        "",
        "## Residual risk: neighbouring cells",
        "",
        f"Grid cells are ~1 square mile and a deer's home range can cover more than one, "
        f"so the same animal may appear in neighbouring cells. Share of each split's images "
        f"whose cell borders (centres <= {NEIGHBOUR_KM} km apart) a cell in another split:",
        "",
        *[f"- {name}: {value:.1f}%" for name, value in exposure.items()],
        "",
        "This split prevents photo-level and site-level leakage, not individual-deer leakage. "
        "For a strict check of generalisation to new animals, also evaluate leave-one-study-area-out.",
        "",
        "## Unreadable images",
        "",
        *[f"- `{r.filename}` ({r.split}): truncated file, filter out with `image_readable`"
          for r in unreadable.itertuples()],
        "",
    ]
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main():
    pd.set_option("display.width", 200)
    manifest = pd.read_csv(MANIFEST_CSV)

    best = search(manifest)
    manifest["fold"] = best["folds"]
    manifest["split"] = best["splits"]

    leakage = check_leakage(manifest)
    assert (leakage["crossing partitions"] == 0).all(), f"leakage found:\n{leakage}"
    exposure = neighbour_exposure(manifest)

    splits = manifest[["filename", "split", "fold", GROUP]].rename(columns={GROUP: "split_group"})
    splits.to_csv(SPLITS_CSV, index=False)
    manifest.drop(columns="fold").to_csv(MANIFEST_CSV, index=False)
    write_report(manifest, best, leakage, exposure)

    print(f"Seed {best['seed']}: size dev {best['size_dev']:.2f} pts, "
          f"class dev {best['class_dev']:.2f} pts, area dev {best['area_dev']:.2f} pts")
    print("\nLeakage check:")
    print(leakage.to_string(index=False))
    print("\nClass counts:")
    _, table = counts_and_shares(manifest, "class_label", CLASSES)
    print(table.to_string())
    print("\nImages whose cell borders another split's cell (%):",
          {k: round(v, 1) for k, v in exposure.items()})
    print(f"\nWrote {SPLITS_CSV.relative_to(PROJECT_DIR)}, updated "
          f"{MANIFEST_CSV.relative_to(PROJECT_DIR)} split column, wrote "
          f"{REPORT_MD.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
