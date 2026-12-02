"""Label-free image property: colour photo or infrared (night) photo.

Infrared trail-camera photos are greyscale. For each 224 px deer crop, measure
how far pixels are from grey (mean |channel - pixel mean|, 0-255) inside the
photo area only: the letterbox bars are coloured and would distort it. The
distribution is cleanly split: ~2,550 crops at <= 1, almost none between 1 and
2, the rest above. Uses pixels only, never labels, so it is safe on any split.

Writes data/processed/image_conditions.csv: filename, colourfulness, light.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
CROPS_DIR = PROJECT_DIR / "data" / "crops"
OUTPUT_CSV = PROJECT_DIR / "data" / "processed" / "image_conditions.csv"
INFRARED_MAX = 2.0


def colourfulness(path, box):
    x1, y1, x2, y2 = (int(v) for v in box)
    pixels = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)[y1:y2, x1:x2]
    return float(np.abs(pixels - pixels.mean(axis=2, keepdims=True)).mean())


def main():
    crops = pd.read_csv(CROPS_DIR / "crops.csv")
    crops = crops[crops["status"] == "ok"]
    values = [colourfulness(CROPS_DIR / r.filename, (r.content_x1, r.content_y1, r.content_x2, r.content_y2))
              for r in crops.itertuples()]
    out = pd.DataFrame({"filename": crops["filename"], "colourfulness": np.round(values, 3)})
    out["light"] = np.where(out["colourfulness"] <= INFRARED_MAX, "infrared", "colour")
    out.to_csv(OUTPUT_CSV, index=False)
    print(out["light"].value_counts().to_string())
    print(f"Wrote {OUTPUT_CSV.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
