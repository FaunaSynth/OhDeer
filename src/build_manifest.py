"""Build data/processed/manifest.csv: one row per image, the reference for all experiments.

Grouping columns:
- trigger_id: the number in the filename. Images sharing it are A/B/C shots of
  one camera trigger.
- capture_event_group: one visit. Images at the same camera whose trigger
  numbers are at most EVENT_MAX_GAP apart, chained. Chosen because larger gaps
  start to join images from different months.
- duplicate_group: near-identical images. Same camera, and both the whole image
  and the deer crop look nearly the same (difference hashes). The whole-image
  hash alone is not enough: a camera's static background makes different visits
  look alike, so the deer crop must match too.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
DATA_CSV = RAW_DIR / "Snapshot_WI-Oh_Deer_data-v2.csv"
LOCS_CSV = RAW_DIR / "Snapshot_WI-Oh_Deer_locs-v2.csv"
PHOTOS_DIR = RAW_DIR / "Snapshot_WI-Oh_Deer_Photos" / "Deer"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
MANIFEST_CSV = OUTPUT_DIR / "manifest.csv"
SPLITS_CSV = OUTPUT_DIR / "splits.csv"

KEY = "camera_location_seq_no"
FILENAME_PATTERN = r"^SSWI(?P<trigger>\d+)(?P<burst>[A-Z])\.jpg$"

EVENT_MAX_GAP = 3
HASH_SIZE = 16  # 16x16 = 256-bit difference hash
DUP_MAX_FULL_DISTANCE = 16
DUP_MAX_CROP_DISTANCE = 40
# Antlered-labelled deer in these months often show no antlers, even at full
# resolution (likely after shedding); how the label was assigned is undocumented.
UNCERTAIN_ANTLER_MONTHS = [1, 2, 3, 4, 5]

COLUMNS = [
    "filename", "image_path", "image_width", "image_height", "image_readable",
    "year", "month",
    "bbox_origin_x", "bbox_origin_y", "bbox_width", "bbox_height",
    "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "bbox_confidence",
    "age_status", "antler_status", "class_label", "antler_label_uncertain",
    KEY, "dnr_grid_id", "grid_cell", "study_area", "grid_lat", "grid_lon",
    "trigger_id", "burst_letter",
    "capture_event_group", "capture_event_size",
    "duplicate_group", "duplicate_group_size",
    "split",
]


def dhash(image):
    pixels = np.asarray(
        image.convert("L").resize((HASH_SIZE + 1, HASH_SIZE), Image.BILINEAR), dtype=np.int16
    )
    return (pixels[:, 1:] > pixels[:, :-1]).flatten()


def scan_images(data):
    """Read every image once: size, readability, and hashes of the image and the deer crop."""
    sizes, readable, full_hashes, crop_hashes = [], [], [], []
    empty = np.zeros(HASH_SIZE * HASH_SIZE, dtype=bool)
    for i, row in enumerate(data.itertuples(index=False), 1):
        image = Image.open(PHOTOS_DIR / row.filename)
        sizes.append(image.size)
        try:
            image.load()
        except OSError as error:
            print(f"  unreadable: {row.filename} ({error})")
            readable.append(False)
            full_hashes.append(empty)
            crop_hashes.append(empty)
            continue
        width, height = image.size
        box = (row.bbox_origin_x * width, row.bbox_origin_y * height,
               (row.bbox_origin_x + row.bbox_width) * width,
               (row.bbox_origin_y + row.bbox_height) * height)
        readable.append(True)
        full_hashes.append(dhash(image))
        crop_hashes.append(dhash(image.crop(tuple(round(v) for v in box))))
        if i % 500 == 0:
            print(f"  {i}/{len(data)} images scanned")
    data["image_width"] = [w for w, _ in sizes]
    data["image_height"] = [h for _, h in sizes]
    data["image_readable"] = readable
    return np.array(full_hashes), np.array(crop_hashes)


def label_groups(roots, prefix):
    """Turn per-row group roots into stable IDs (numbered by first appearance) and sizes."""
    codes, _ = pd.factorize(pd.Series(roots))
    ids = pd.Series([f"{prefix}{code + 1:05d}" for code in codes])
    return ids, ids.map(ids.value_counts())


def capture_events(data):
    ordered = data.sort_values([KEY, "trigger_id"])
    gap = ordered.groupby(KEY)["trigger_id"].diff()
    starts = gap.isna() | (gap > EVENT_MAX_GAP)
    roots = starts.cumsum().reindex(data.index)
    return label_groups(roots.to_numpy(), "ev")


def duplicate_groups(data, full_hashes, crop_hashes):
    parent = np.arange(len(data))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = 0
    readable = data["image_readable"].to_numpy()
    for _, group in data[readable].groupby(KEY):
        idx = group.index.to_numpy()
        if len(idx) < 2:
            continue
        full = (full_hashes[idx][:, None, :] != full_hashes[idx][None, :, :]).sum(axis=2)
        crop = (crop_hashes[idx][:, None, :] != crop_hashes[idx][None, :, :]).sum(axis=2)
        close = (full <= DUP_MAX_FULL_DISTANCE) & (crop <= DUP_MAX_CROP_DISTANCE)
        for a, b in zip(*np.nonzero(np.triu(close, k=1))):
            pairs += 1
            parent[find(idx[a])] = find(idx[b])

    roots = [find(i) for i in range(len(data))]
    ids, sizes = label_groups(roots, "dup")
    return ids, sizes, pairs


def main():
    pd.set_option("display.width", 200)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(DATA_CSV)
    locs = pd.read_csv(LOCS_CSV)
    data = data.merge(locs, on=KEY, how="left", validate="many_to_one")
    assert data["dnr_grid_id"].notna().all(), "some images have no location record"

    data["image_path"] = [
        (PHOTOS_DIR / name).relative_to(PROJECT_DIR).as_posix() for name in data["filename"]
    ]
    data["class_label"] = (data["antler_status"] + "_" + data["age_status"]).str.lower()
    data["antler_label_uncertain"] = (
        (data["antler_status"] == "ANTLERED") & data["month"].isin(UNCERTAIN_ANTLER_MONTHS)
    )
    # ELKBR062A shares its cell (and coordinates) with ELKBR062.
    data["grid_cell"] = data["dnr_grid_id"].str.extract(r"^([A-Z]{5}\d{3})")[0]
    data["study_area"] = data["dnr_grid_id"].str[:5]
    data = data.rename(columns={"ll_lat_dd_centroid_amt": "grid_lat",
                                "ll_long_dd_centroid_amt": "grid_lon"})

    parts = data["filename"].str.extract(FILENAME_PATTERN)
    assert parts.notna().all().all(), "unexpected filename format"
    data["trigger_id"] = parts["trigger"].astype(np.int64)
    data["burst_letter"] = parts["burst"]

    print("Scanning images...")
    full_hashes, crop_hashes = scan_images(data)

    width, height = data["image_width"], data["image_height"]
    data["bbox_x1"] = (data["bbox_origin_x"] * width).round().astype(int)
    data["bbox_y1"] = (data["bbox_origin_y"] * height).round().astype(int)
    data["bbox_x2"] = ((data["bbox_origin_x"] + data["bbox_width"]) * width).round().astype(int)
    data["bbox_y2"] = ((data["bbox_origin_y"] + data["bbox_height"]) * height).round().astype(int)

    data["capture_event_group"], data["capture_event_size"] = capture_events(data)
    data["duplicate_group"], data["duplicate_group_size"], dup_pairs = duplicate_groups(
        data, full_hashes, crop_hashes)
    # Keep existing split assignments (from make_splits.py) across rebuilds.
    if SPLITS_CSV.exists():
        splits = pd.read_csv(SPLITS_CSV).set_index("filename")["split"]
        data["split"] = data["filename"].map(splits).fillna("")
    else:
        data["split"] = ""

    manifest = data[COLUMNS].sort_values("filename").reset_index(drop=True)
    manifest.to_csv(MANIFEST_CSV, index=False)

    print(f"\nWrote {MANIFEST_CSV.relative_to(PROJECT_DIR)}: "
          f"{len(manifest)} rows, {len(manifest.columns)} columns")
    print(f"Unreadable images: {(~manifest['image_readable']).sum()}")
    print(f"Image sizes: {manifest.groupby(['image_width', 'image_height']).size().to_dict()}")
    print(f"Classes: {manifest['class_label'].value_counts().to_dict()}")
    print(f"Uncertain antler labels (antlered, months {UNCERTAIN_ANTLER_MONTHS}): "
          f"{manifest['antler_label_uncertain'].sum()}")

    events = manifest.drop_duplicates("capture_event_group")["capture_event_size"]
    print(f"Capture events: {len(events)} "
          f"({(events > 1).sum()} with 2+ images, largest {events.max()})")
    mixed = manifest.groupby("capture_event_group")["class_label"].nunique()
    print(f"  events containing more than one class: {(mixed > 1).sum()}")

    dups = manifest.drop_duplicates("duplicate_group")["duplicate_group_size"]
    print(f"Duplicate groups with 2+ images: {(dups > 1).sum()} "
          f"({dups[dups > 1].sum()} images, {dup_pairs} matching pairs)")
    mixed = manifest.groupby("duplicate_group")["class_label"].nunique()
    print(f"  duplicate groups with conflicting labels: {(mixed > 1).sum()}")


if __name__ == "__main__":
    main()
