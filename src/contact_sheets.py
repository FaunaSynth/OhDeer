"""Contact sheets of confident out-of-fold errors, for review by eye.

Source: the competition CV predictions of `crop384_all` (train + val, 4,163
images; test not used). An error is *confident* when the probability is at least
0.85 on the wrong side. Each category is sampled (fixed seed) and shown as pages
of 12 tiles: the full photo with the deer box (context: other deer, distance,
scene) next to the 384 px crop the model saw.

Writes reports/competition/contact_sheets/<category>_<page>.jpg (git-ignored,
regenerate with this script) and review.csv, one row per tile with empty
columns for the verdict.
"""

from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from views import render

PROJECT_DIR = Path(__file__).resolve().parent.parent
OOF_CSV = PROJECT_DIR / "outputs" / "kaggle" / "cv_labels" / "oof_crop384_all.csv"
MANIFEST_CSV = PROJECT_DIR / "data" / "processed" / "manifest.csv"
CONDITIONS_CSV = PROJECT_DIR / "data" / "processed" / "image_conditions.csv"
PHOTO_DIR = PROJECT_DIR / "data" / "raw" / "Snapshot_WI-Oh_Deer_Photos" / "Deer"
OUT_DIR = PROJECT_DIR / "reports" / "competition" / "contact_sheets"

CONFIDENT = 0.85
SEED = 0
PER_PAGE, COLUMNS = 12, 3
FULL_W, FULL_H, CROP = 480, 360, 360
CAPTION_H = 28
TILE_W, TILE_H = FULL_W + CROP, FULL_H + CAPTION_H

# name: (description, row filter, probability column, sample size)
CATEGORIES = {
    "A_missed_young_oct_may": ("labelled young, Oct-May, model: adult",
                               lambda d: d.young & d.off & (d.prob_young <= 1 - CONFIDENT), "prob_young", 36),
    "B_missed_young_jun_sep": ("labelled young, Jun-Sep, model: adult",
                               lambda d: d.young & ~d.off & (d.prob_young <= 1 - CONFIDENT), "prob_young", 24),
    "C_false_young": ("labelled adult, model: young",
                      lambda d: ~d.young & (d.prob_young >= CONFIDENT), "prob_young", 24),
    "D_missed_antlered": ("labelled antlered (certain label), model: antlerless",
                          lambda d: d.antlered & ~d.antler_label_uncertain & (d.prob_antlered <= 1 - CONFIDENT),
                          "prob_antlered", 36),
    "E_false_antlered": ("labelled antlerless, model: antlered",
                         lambda d: ~d.antlered & (d.prob_antlered >= CONFIDENT), "prob_antlered", 24),
}


def load():
    oof = pd.read_csv(OOF_CSV)
    manifest = pd.read_csv(MANIFEST_CSV)
    cols = ["filename", "bbox_origin_x", "bbox_origin_y", "bbox_width", "bbox_height", "camera_location_seq_no"]
    d = oof.merge(manifest[cols], on="filename").merge(pd.read_csv(CONDITIONS_CSV)[["filename", "light"]],
                                                       on="filename")
    d["photo_path"] = d["filename"].map(lambda name: str(PHOTO_DIR / name))
    d["young"] = d["age_status"] == "YOUNG"
    d["antlered"] = d["antler_status"] == "ANTLERED"
    d["off"] = ~d["month"].between(6, 9)
    return d


def full_with_box(row):
    image = Image.open(row.photo_path)
    image.draft("RGB", (FULL_W * 2, FULL_H * 2))
    image = image.convert("RGB").resize((FULL_W, FULL_H), Image.LANCZOS)
    x, y = row.bbox_origin_x * FULL_W, row.bbox_origin_y * FULL_H
    w, h = row.bbox_width * FULL_W, row.bbox_height * FULL_H
    ImageDraw.Draw(image).rectangle([x, y, x + w, y + h], outline=(255, 40, 40), width=3)
    return image


def tile(row, number, prob_column, font):
    canvas = Image.new("RGB", (TILE_W, TILE_H), (255, 255, 255))
    canvas.paste(full_with_box(row), (0, 0))
    canvas.paste(render(row, "crop", CROP, 0.15), (FULL_W, 0))
    caption = (f"#{number}  {row.filename[-14:-4]}  month {row.month}  {row.light}  "
               f"label {row.class_label}  {prob_column[5:]} {getattr(row, prob_column):.2f}")
    ImageDraw.Draw(canvas).text((6, FULL_H + 6), caption, fill=(0, 0, 0), font=font)
    return canvas


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load()
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    review = []
    for name, (description, keep, prob_column, n) in CATEGORIES.items():
        rows = data[keep(data)]
        sample = rows.sample(min(n, len(rows)), random_state=SEED)
        # Most confident errors first: lowest probability for missed positives, highest for false alarms.
        sample = sample.sort_values(prob_column, ascending=sample[prob_column].mean() < 0.5)
        for page_start in range(0, len(sample), PER_PAGE):
            page = sample.iloc[page_start:page_start + PER_PAGE]
            n_rows = -(-len(page) // COLUMNS)
            sheet = Image.new("RGB", (COLUMNS * TILE_W + (COLUMNS - 1) * 8, n_rows * TILE_H + (n_rows - 1) * 8 + 40),
                              (230, 230, 230))
            ImageDraw.Draw(sheet).text((8, 10), f"{name}: {description} ({len(rows)} in total, {len(sample)} shown)",
                                       fill=(0, 0, 0), font=font)
            for i, row in enumerate(page.itertuples(index=False)):
                number = page_start + i + 1
                sheet.paste(tile(row, number, prob_column, font),
                            ((i % COLUMNS) * (TILE_W + 8), 40 + (i // COLUMNS) * (TILE_H + 8)))
                review.append({"category": name, "tile": number, "filename": row.filename, "month": row.month,
                               "light": row.light, "label": row.class_label,
                               prob_column: round(getattr(row, prob_column), 3),
                               "verdict": "", "other_deer_in_frame": "", "note": ""})
            path = OUT_DIR / f"{name}_{page_start // PER_PAGE + 1}.jpg"
            sheet.save(path, quality=88)
            print(f"{path.name}: {len(page)} tiles")
        print(f"{name}: {len(rows)} confident errors, {len(sample)} shown")
    pd.DataFrame(review).to_csv(OUT_DIR / "review.csv", index=False)


if __name__ == "__main__":
    main()
