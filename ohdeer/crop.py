"""The model's input: a padded crop around the deer, letterboxed to a square.

Identical to the training pipeline (kaggle/ohdeer_cv.py, kaggle/ohdeer_final.py, src/views.py):
the crop is decoded at reduced JPEG scale where possible, letterboxed with the
ImageNet mean colour, then saved as JPEG and reloaded. The JPEG round-trip is
part of the input definition: the models were trained on JPEG-cached crops, and
skipping it shifts some probabilities by up to 0.25.
"""

import io
import math

from PIL import Image


def letterbox(image, size, color):
    scale = size / max(image.width, image.height)
    resized = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                           Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), tuple(color))
    canvas.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2))
    return canvas


def jpeg_roundtrip(image, quality):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def draft_scale(width, height, requested):
    """The JPEG scale (1, 2, 4 or 8) Pillow's draft() picks for a requested size: the largest that keeps
    both sides >= requested (same rule as PIL.JpegImagePlugin.draft)."""
    scale = min(width // requested[0], height // requested[1])
    return next((d for d in (8, 4, 2, 1) if scale >= d), 1)  # smaller than requested: full scale, as in Pillow


def deer_crop(photo_path, box, settings, decoded=None, with_region=False):
    """box = (x, y, width, height): top-left corner and size, as fractions of the photo.
    settings = config["crop"]. decoded: the photo already fully decoded (RGB), reused when the crop would
    be decoded at full scale anyway, so the result is identical and the JPEG is not decoded twice.
    with_region: also return where the deer box itself (without padding) lies in the crop, in pixels
    (left, top, right, bottom), for the image-quality checks."""
    size, padding = settings["size"], settings["padding"]
    image = Image.open(photo_path)
    width, height = image.size
    x, y, w, h = box
    x1, y1 = max(0.0, x - w * padding), max(0.0, y - h * padding)
    x2, y2 = min(1.0, x + w + w * padding), min(1.0, y + h + h * padding)
    # Decode at the smallest JPEG scale that still leaves the crop >= size px (fast, and as in training).
    reduce = min(1.0, size / max((x2 - x1) * width, (y2 - y1) * height))
    requested = (math.ceil(width * reduce), math.ceil(height * reduce))
    if decoded is not None and draft_scale(width, height, requested) == 1:
        image = decoded
    else:
        image.draft("RGB", requested)
        image = image.convert("RGB")
    w_px, h_px = image.size
    crop = image.crop((round(x1 * w_px), round(y1 * h_px), round(x2 * w_px), round(y2 * h_px)))
    result = jpeg_roundtrip(letterbox(crop, size, settings["letterbox_color"]), settings["jpeg_roundtrip_quality"])
    if not with_region:
        return result
    # The deer box inside the letterboxed crop (same geometry as letterbox()).
    scale = size / max(crop.width, crop.height)
    left, top = (size - round(crop.width * scale)) // 2, (size - round(crop.height * scale)) // 2
    sx, sy = crop.width * scale / (x2 - x1), crop.height * scale / (y2 - y1)
    region = (left + (x - x1) * sx, top + (y - y1) * sy, left + (x + w - x1) * sx, top + (y + h - y1) * sy)
    return result, tuple(int(round(v)) for v in region)
