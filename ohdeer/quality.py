"""Label-free photo properties: day or night, and whether the deer is hard to see.

Day / night: infrared (night) trail-camera photos are grey, colour photos are not.
Colourfulness = mean |channel - pixel mean| (0-255) over the photo: from the copy decoded for
the detector, or (with given boxes) decoded at 1/8 scale.

Image quality: measured on the deer itself, as the classifier sees it (the deer
box inside the 384 px crop). Overexposed = very bright deer (mostly the infrared
flash on a deer close to the camera, or sunlit snow); blurred = little detail (motion
blur, fog, or a small, distant deer enlarged to 384 px). On cross-validation photos
the model was wrong on 24.6% of flagged photos vs 14.9% of the others
(reports/competition/quality_flags.md). Dark deer and deer cut off at the photo
border were tested too: no more errors than average, so they are not flagged.
"""

import numpy as np
from PIL import Image

FIELDS = ["light", "quality", "brightness", "sharpness"]


def colourfulness_of(pixels):
    """pixels: H x W x 3 array (any scale) -> mean |channel - pixel mean|, in 0-255 units if pixels are."""
    return float(np.abs(pixels - pixels.mean(axis=2, keepdims=True)).mean())


def colourfulness(photo_path):
    image = Image.open(photo_path)
    image.draft("RGB", (max(1, image.width // 8), max(1, image.height // 8)))
    return colourfulness_of(np.asarray(image.convert("RGB"), dtype=np.float32))


def light(photo_path, config, detector_input=None):
    """"day" (colour photo) or "night" (infrared photo), for any readable photo. detector_input: the
    photo already decoded for the detector (CHW, 0-1), used instead of decoding it again."""
    if detector_input is None:
        value = colourfulness(photo_path)
    else:
        value = colourfulness_of(detector_input[:, ::4, ::4].transpose(1, 2, 0)) * 255  # 160 x 160 sample
    return "night" if value <= config["quality"]["night_max_colourfulness"] else "day"


def measure(crop, region):
    """Brightness (mean grey, 0-255) and sharpness (variance of the Laplacian) of the deer region
    (left, top, right, bottom, in crop pixels) of a classifier crop."""
    left, top, right, bottom = region
    grey = np.asarray(crop.convert("L"), dtype=np.float32)[max(0, top):bottom, max(0, left):right]
    if grey.shape[0] < 3 or grey.shape[1] < 3:
        return {"brightness": 0.0, "sharpness": 0.0}
    laplacian = 4 * grey[1:-1, 1:-1] - grey[:-2, 1:-1] - grey[2:, 1:-1] - grey[1:-1, :-2] - grey[1:-1, 2:]
    return {"brightness": round(float(grey.mean()), 1), "sharpness": round(float(laplacian.var()), 1)}


def verdict(measures, config):
    """"ok", "overexposed", "blurred" or "overexposed+blurred"."""
    q = config["quality"]
    reasons = [name for name, bad in (("overexposed", measures["brightness"] > q["overexposed_above"]),
                                      ("blurred", measures["sharpness"] < q["blurred_below"])) if bad]
    return "+".join(reasons) or "ok"
