"""Extract a 224x224 letterboxed crop of the labelled deer from every image.

Steps per image:
1. Load the image.
2. Read its bounding box from the manifest.
3. Convert the normalised box to pixels. Convention (verified with
   check_bbox_format.py): bbox_origin_x/y is the top-left corner,
   bbox_width/height the size, all as fractions of the image.
4. Pad each side by PADDING x the box's width/height.
5. Clip to the image.
6. Scale the longest side to CROP_SIZE, keeping the aspect ratio.
7. Centre on a CROP_SIZE x CROP_SIZE canvas (letterbox).

Writes data/crops/<filename> and data/crops/crops.csv, which records where
each crop came from and where the original box sits inside the 224x224 output.
"""

from pathlib import Path

import pandas as pd
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
MANIFEST_CSV = PROJECT_DIR / "data" / "processed" / "manifest.csv"
CROPS_DIR = PROJECT_DIR / "data" / "crops"
CROPS_CSV = CROPS_DIR / "crops.csv"

PADDING = 0.15
CROP_SIZE = 224
# ImageNet mean colour: becomes ~0 after the usual normalisation, so the bars
# carry no signal for a pretrained model.
LETTERBOX_COLOR = (124, 116, 104)
JPEG_QUALITY = 95
# Box values are rounded to 4 decimals in the raw CSV.
TOLERANCE = 1e-3


def load_image(path):
    image = Image.open(path)
    image.load()
    return image.convert("RGB")


def pixel_box(row, width, height):
    """Normalised top-left box -> pixel corners (x1, y1, x2, y2)."""
    x, y, w, h = row.bbox_origin_x, row.bbox_origin_y, row.bbox_width, row.bbox_height
    if not (-TOLERANCE <= x and -TOLERANCE <= y and w > 0 and h > 0
            and x + w <= 1 + TOLERANCE and y + h <= 1 + TOLERANCE):
        raise ValueError(f"box does not fit the top-left convention: {x, y, w, h}")
    box = (x * width, y * height, (x + w) * width, (y + h) * height)
    # Cross-check against the pixel box stored in the manifest.
    stored = (row.bbox_x1, row.bbox_y1, row.bbox_x2, row.bbox_y2)
    if max(abs(a - b) for a, b in zip(box, stored)) > 1:
        raise ValueError(f"pixel box {box} disagrees with manifest {stored}")
    return box


def pad_box(box, padding):
    x1, y1, x2, y2 = box
    pad_x, pad_y = (x2 - x1) * padding, (y2 - y1) * padding
    return x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y


def clip_box(box, width, height):
    x1, y1, x2, y2 = box
    clipped = (round(max(0, x1)), round(max(0, y1)), round(min(width, x2)), round(min(height, y2)))
    edges = {"left": x1 < 0, "top": y1 < 0, "right": x2 > width, "bottom": y2 > height}
    return clipped, edges


def letterbox(image, size, color):
    """Scale the longest side to `size`, keep aspect ratio, centre on a square canvas."""
    scale = size / max(image.width, image.height)
    new_w = max(1, round(image.width * scale))
    new_h = max(1, round(image.height * scale))
    resized = image.resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), color)
    offset = ((size - new_w) // 2, (size - new_h) // 2)
    canvas.paste(resized, offset)
    return canvas, scale, offset


def prepare_crop(row):
    image = load_image(PROJECT_DIR / row.image_path)
    width, height = image.size
    box = pixel_box(row, width, height)
    crop_box, clipped = clip_box(pad_box(box, PADDING), width, height)
    crop, scale, (off_x, off_y) = letterbox(image.crop(crop_box), CROP_SIZE, LETTERBOX_COLOR)
    crop.save(CROPS_DIR / row.filename, quality=JPEG_QUALITY)

    # Where the original (unpadded) box lands in the 224x224 output.
    def to_output(value, origin, offset):
        return round((value - origin) * scale + offset)

    return {
        "filename": row.filename,
        "crop_path": (CROPS_DIR / row.filename).relative_to(PROJECT_DIR).as_posix(),
        "status": "ok",
        "src_x1": crop_box[0], "src_y1": crop_box[1], "src_x2": crop_box[2], "src_y2": crop_box[3],
        **{f"clipped_{side}": hit for side, hit in clipped.items()},
        "scale": round(scale, 4),
        "box_x1": to_output(box[0], crop_box[0], off_x),
        "box_y1": to_output(box[1], crop_box[1], off_y),
        "box_x2": to_output(box[2], crop_box[0], off_x),
        "box_y2": to_output(box[3], crop_box[1], off_y),
        "content_x1": off_x, "content_y1": off_y,
        "content_x2": CROP_SIZE - off_x, "content_y2": CROP_SIZE - off_y,
    }


def main():
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST_CSV)

    records = []
    for i, row in enumerate(manifest.itertuples(index=False), 1):
        if not row.image_readable:
            records.append({"filename": row.filename, "crop_path": "", "status": "unreadable"})
            print(f"  skipped unreadable image: {row.filename}")
            continue
        records.append(prepare_crop(row))
        if i % 500 == 0:
            print(f"  {i}/{len(manifest)} crops")

    crops = pd.DataFrame(records)
    crops.to_csv(CROPS_CSV, index=False)

    ok = crops[crops["status"] == "ok"]
    any_clip = ok[[c for c in ok.columns if c.startswith("clipped_")]].any(axis=1)
    content = (ok["content_x2"] - ok["content_x1"]) * (ok["content_y2"] - ok["content_y1"])
    print(f"\nWrote {len(ok)} crops to {CROPS_DIR.relative_to(PROJECT_DIR)}, "
          f"{(crops['status'] != 'ok').sum()} skipped")
    print(f"Padding clipped by the image edge: {any_clip.sum()} ({any_clip.mean() * 100:.1f}%)")
    for side in ["left", "top", "right", "bottom"]:
        print(f"  {side}: {ok[f'clipped_{side}'].sum()}")
    print(f"Upscaled (scale > 1): {(ok['scale'] > 1).sum()}; "
          f"downscale factor median {1 / ok['scale'].median():.2f}x")
    print(f"Image content share of the 224x224 canvas: median "
          f"{(content / CROP_SIZE ** 2).median() * 100:.0f}%, "
          f"min {(content / CROP_SIZE ** 2).min() * 100:.0f}%")


if __name__ == "__main__":
    main()
