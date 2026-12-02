"""Shared test helpers: synthetic trail-camera photos (no competition images, no model weights)."""

import pytest
from PIL import Image

MAKE = "CAMERA ID(190300009), Temp(65524), picture type(1), and picture # sequence (2/3)"


def make_photo(path, size=(1600, 1200), make=MAKE, taken="2021:01:05 08:54:20", color=(90, 110, 70)):
    """A JPEG with the EXIF layout of the Snapshot Wisconsin cameras (or without EXIF if make/taken are None)."""
    image = Image.new("RGB", size, color)
    exif = Image.Exif()
    if make is not None:
        exif[271] = make  # Make
    if taken is not None:
        exif.get_ifd(0x8769)[36867] = taken  # Exif IFD -> DateTimeOriginal
    image.save(path, "JPEG", quality=90, exif=exif)
    return path


@pytest.fixture
def photo(tmp_path):
    return make_photo(tmp_path / "SSWI000000000000001A.jpg")
