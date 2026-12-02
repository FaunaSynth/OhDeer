"""Image views exactly as the Kaggle training notebooks build them (kaggle/ohdeer_cv.py, kaggle/ohdeer_final.py).

The final model was trained and validated on these: crop the deer box with
padding from the full photo (JPEG draft decoding), letterbox to a square, then
save as JPEG quality 95 and reload. The JPEG step is part of the input
definition: skipping it changes some probabilities by up to 0.25 (checked
against the Kaggle predictions).
"""

import io
import math

from PIL import Image

LETTERBOX_COLOR = (124, 116, 104)  # ImageNet mean colour: ~0 after normalisation
JPEG_QUALITY = 95


def letterbox(image, size):
    scale = size / max(image.width, image.height)
    resized = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                           Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), LETTERBOX_COLOR)
    canvas.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2))
    return canvas


def render(row, view, size, padding):
    """row needs photo_path and the bbox_* columns of the manifest."""
    image = Image.open(row.photo_path)
    width, height = image.size
    if view == "full":
        image.draft("RGB", (size, size))  # decode at reduced scale when possible
        return letterbox(image.convert("RGB"), size)

    # Box convention (verified locally): origin = top-left corner, fractions of the image.
    x1, y1 = row.bbox_origin_x, row.bbox_origin_y
    x2, y2 = x1 + row.bbox_width, y1 + row.bbox_height
    pad_x, pad_y = row.bbox_width * padding, row.bbox_height * padding
    x1, y1 = max(0.0, x1 - pad_x), max(0.0, y1 - pad_y)
    x2, y2 = min(1.0, x2 + pad_x), min(1.0, y2 + pad_y)
    # Decode at the smallest JPEG scale that still leaves the crop >= size px.
    longest = max((x2 - x1) * width, (y2 - y1) * height)
    reduce = min(1.0, size / longest)
    image.draft("RGB", (math.ceil(width * reduce), math.ceil(height * reduce)))
    image = image.convert("RGB")
    w, h = image.size
    crop = image.crop((round(x1 * w), round(y1 * h), round(x2 * w), round(y2 * h)))
    return letterbox(crop, size)


def jpeg_roundtrip(image, quality=JPEG_QUALITY):
    """What the notebook's cache does: save as JPEG, load again."""
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")
