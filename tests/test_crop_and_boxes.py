import pytest

from ohdeer.boxes import read_boxes
from ohdeer.config import load_config
from ohdeer.crop import deer_crop

SETTINGS = load_config()["crop"]


def test_crop_is_a_384_square(photo):
    crop = deer_crop(photo, (0.25, 0.25, 0.3, 0.5), SETTINGS)
    assert crop.size == (384, 384) and crop.mode == "RGB"


def test_tall_box_is_letterboxed_with_the_mean_colour(photo):
    crop = deer_crop(photo, (0.45, 0.1, 0.05, 0.8), SETTINGS)
    corner = crop.getpixel((2, 192))  # left bar of the letterbox
    assert all(abs(a - b) <= 6 for a, b in zip(corner, SETTINGS["letterbox_color"]))  # JPEG round-trip blurs a little


def test_box_at_the_edge_is_clipped(photo):
    # Padding would reach outside the photo; the crop must be clipped, not fail.
    assert deer_crop(photo, (0.0, 0.0, 1.0, 1.0), SETTINGS).size == (384, 384)


def test_reusing_the_full_decode_gives_the_identical_crop(tmp_path):
    from PIL import Image

    from conftest import make_photo
    from ohdeer.crop import draft_scale

    for size in [(1600, 1200), (800, 600)]:  # both photo sizes of the dataset
        path = make_photo(tmp_path / f"p{size[0]}.jpg", size=size)
        full = Image.open(path).convert("RGB")
        for box in [(0.3, 0.3, 0.2, 0.3), (0.0, 0.0, 0.9, 0.9)]:
            a = deer_crop(path, box, SETTINGS)
            b = deer_crop(path, box, SETTINGS, decoded=full)
            assert a.tobytes() == b.tobytes()
    assert draft_scale(800, 600, (640, 640)) == 1  # smaller than requested: full scale, no error
    assert draft_scale(1600, 1200, (400, 300)) == 4


def test_read_boxes(tmp_path):
    path = tmp_path / "boxes.csv"
    # Byte-order mark and extra columns, as spreadsheet exports often have.
    path.write_text("﻿filename,bbox_origin_x,bbox_origin_y,bbox_width,bbox_height,age_status\n"
                    "a.jpg,0.1,0.2,0.3,0.4,ADULT\n", encoding="utf-8")
    assert read_boxes(path) == {"a.jpg": (0.1, 0.2, 0.3, 0.4)}


def test_read_boxes_names_missing_columns(tmp_path):
    path = tmp_path / "boxes.csv"
    path.write_text("filename,x,y\na.jpg,1,2\n")
    with pytest.raises(ValueError, match="bbox_origin_x"):
        read_boxes(path)
