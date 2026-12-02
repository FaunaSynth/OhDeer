"""Day / night and image-quality flags on synthetic photos."""

import numpy as np
from conftest import make_photo
from PIL import Image

from ohdeer import quality
from ohdeer.config import load_config
from ohdeer.crop import deer_crop

CONFIG = load_config()


def test_grey_photo_is_night_colour_photo_is_day(tmp_path):
    assert quality.light(make_photo(tmp_path / "ir.jpg", color=(120, 120, 120)), CONFIG) == "night"
    assert quality.light(make_photo(tmp_path / "day.jpg", color=(90, 110, 70)), CONFIG) == "day"


def test_verdicts():
    assert quality.verdict({"brightness": 120, "sharpness": 800}, CONFIG) == "ok"
    assert quality.verdict({"brightness": 230, "sharpness": 800}, CONFIG) == "overexposed"
    assert quality.verdict({"brightness": 120, "sharpness": 20}, CONFIG) == "blurred"
    assert quality.verdict({"brightness": 230, "sharpness": 20}, CONFIG) == "overexposed+blurred"


def test_measure_brightness_and_sharpness():
    flat = Image.new("RGB", (100, 100), (230, 230, 230))
    assert quality.measure(flat, (0, 0, 100, 100)) == {"brightness": 230.0, "sharpness": 0.0}
    checker = Image.fromarray((np.indices((100, 100)).sum(axis=0) % 2 * 255).astype(np.uint8)).convert("RGB")
    assert quality.measure(checker, (0, 0, 100, 100))["sharpness"] > 1000


def test_crop_with_region_is_the_same_crop_and_finds_the_deer(tmp_path):
    photo = make_photo(tmp_path / "p.jpg")
    box = (0.25, 0.25, 0.5, 0.25)  # 800 x 300 px deer in a 1600 x 1200 photo, 15% padding each side
    plain = deer_crop(photo, box, CONFIG["crop"])
    crop, (left, top, right, bottom) = deer_crop(photo, box, CONFIG["crop"], with_region=True)
    assert np.array_equal(np.asarray(plain), np.asarray(crop))
    # padded crop 1040 x 390 px -> 384 x 144; the deer is the middle 1/1.3 of it, centred vertically
    assert abs((right - left) - 384 / 1.3) <= 2 and abs((bottom - top) - 144 / 1.3) <= 2
    assert abs(left - (384 - (right - left)) / 2) <= 2 and abs((top + bottom) / 2 - 192) <= 2
