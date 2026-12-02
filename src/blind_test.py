"""Stage 0 of the winter-age question: can a person tell winter young deer from adults in the crop?

    python src/blind_test.py make     builds the sheets (answers hidden)
    python src/blind_test.py score    compares your answers with the labels and with the model

Photos: October-May, train + val only (the test split stays locked), 20 labelled
young and 20 labelled antlerless adult (antlered bucks would give the answer
away), at most one per visit and per camera, shuffled.
Each tile shows the 384 px crop the classifier sees, nothing else (no month, no
full photo). Writes to reports/competition/blind_test/:
    sheet_1.jpg, sheet_2.jpg          20 numbered crops each
    answers.csv                       fill in the "answer" column: Y (young) or A (adult)
    key_DO_NOT_OPEN.csv               labels and the model's probabilities, for scoring
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from views import render

PROJECT_DIR = Path(__file__).resolve().parent.parent
MANIFEST = PROJECT_DIR / "data" / "processed" / "manifest.csv"
CONDITIONS = PROJECT_DIR / "data" / "processed" / "image_conditions.csv"
MODEL_OOF = PROJECT_DIR / "outputs" / "kaggle" / "cv_ensemble" / "oof_ensemble_3seeds.csv"
PHOTOS = PROJECT_DIR / "data" / "raw" / "Snapshot_WI-Oh_Deer_Photos" / "Deer"
OUT = PROJECT_DIR / "reports" / "competition" / "blind_test"
PER_CLASS, SEED, TILE, COLUMNS = 20, 7, 384, 5


def pick(rows, n, rng):
    """n photos, at most one per capture event and per camera."""
    rows = rows.sample(frac=1, random_state=rng)
    rows = rows.drop_duplicates("capture_event_group").drop_duplicates("camera_location_seq_no")
    return rows.head(n)


def make():
    m = pd.read_csv(MANIFEST).merge(pd.read_csv(CONDITIONS)[["filename", "light"]], on="filename")
    winter = m[m["split"].isin(["train", "val"]) & m["image_readable"] & ~m["month"].between(6, 9)]
    young = pick(winter[winter["age_status"] == "YOUNG"], PER_CLASS, SEED)
    # Antlerless adults only: antlers give "adult" away, and the real confusion is yearling vs doe.
    adult = pick(winter[winter["class_label"] == "antlerless_adult"], PER_CLASS, SEED)
    chosen = pd.concat([young, adult]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    chosen["id"] = np.arange(1, len(chosen) + 1)
    chosen["photo_path"] = chosen["filename"].map(lambda n: str(PHOTOS / n))

    OUT.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("arialbd.ttf", 34)
    except OSError:
        font = ImageFont.load_default()
    for page, start in enumerate(range(0, len(chosen), 20), start=1):
        part = chosen.iloc[start:start + 20]
        rows = -(-len(part) // COLUMNS)
        sheet = Image.new("RGB", (COLUMNS * (TILE + 10), rows * (TILE + 10)), (255, 255, 255))
        for i, row in enumerate(part.itertuples(index=False)):
            tile = render(row, "crop", TILE, 0.15)
            draw = ImageDraw.Draw(tile)
            draw.rectangle([0, 0, 64, 44], fill=(255, 255, 255))
            draw.text((6, 4), str(row.id), fill=(200, 0, 0), font=font)
            sheet.paste(tile, ((i % COLUMNS) * (TILE + 10), (i // COLUMNS) * (TILE + 10)))
        sheet.save(OUT / f"sheet_{page}.jpg", quality=90)

    oof = pd.read_csv(MODEL_OOF)[["filename", "prob_young"]]
    key = chosen.merge(oof, on="filename", how="left")
    key[["id", "filename", "age_status", "month", "light", "prob_young"]].to_csv(OUT / "key_DO_NOT_OPEN.csv",
                                                                                index=False)
    pd.DataFrame({"id": chosen["id"], "answer": "", "confidence_1to3": "", "note": ""}).to_csv(
        OUT / "answers.csv", index=False)
    print(f"{len(chosen)} photos: {(chosen['age_status'] == 'YOUNG').sum()} young, "
          f"{(chosen['age_status'] == 'ADULT').sum()} adult; sheets and answers.csv in {OUT}")


def score():
    key = pd.read_csv(OUT / "key_DO_NOT_OPEN.csv")
    answers = pd.read_csv(OUT / "answers.csv", dtype={"answer": str, "confidence_1to3": str, "note": str}).fillna("")
    x = key.merge(answers, on="id")
    x["answer"] = x["answer"].str.strip().str.upper().str[:1]
    x = x[x["answer"].isin(["Y", "A"])]
    truth = x["age_status"].eq("YOUNG")
    human = x["answer"].eq("Y")
    model = x["prob_young"] >= 0.5
    print(f"answered: {len(x)} of {len(key)}")
    for name, guess in [("you", human), ("model (ensemble, threshold 0.5)", model)]:
        print(f"{name:32s} correct {int((guess == truth).sum())}/{len(x)} | young found {int((guess & truth).sum())}"
              f"/{int(truth.sum())} | adults called young {int((guess & ~truth).sum())}/{int((~truth).sum())}")
    # Chance: with 20/20, a coin flip gets ~20 right; 26+ of 40 happens by luck only ~4% of the time.
    from math import comb
    k = int((human == truth).sum())
    n = len(x)
    p = sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n
    print(f"probability of {k}+ correct by pure guessing: {p:.3f}")
    print(x[["id", "answer", "age_status", "month", "light", "prob_young"]].round(3).to_string(index=False))


if __name__ == "__main__":
    {"make": make, "score": score}[sys.argv[1] if len(sys.argv) > 1 else "make"]()
