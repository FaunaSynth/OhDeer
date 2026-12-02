from conftest import make_photo

from ohdeer.exif import FIELDS, read_metadata


def test_camera_metadata(photo):
    meta = read_metadata(photo)
    assert meta["datetime"] == "2021-01-05 08:54:20"
    assert (meta["month"], meta["hour"], meta["season"]) == (1, 8, "winter")
    assert meta["temperature_f"] == -12  # 65524 is -12 stored as unsigned 16-bit
    assert meta["temperature_c"] == -24.4
    assert meta["camera_serial"] == "190300009"  # "CAMERA ID(...)" reduced to the number
    assert (meta["burst_position"], meta["burst_size"]) == (2, 3)


def test_plain_serial_and_positive_temperature(tmp_path):
    path = make_photo(tmp_path / "a.jpg", make="160308716, Temp(37), picture type(1), and picture # sequence (3/3)")
    meta = read_metadata(path)
    assert (meta["camera_serial"], meta["temperature_f"], meta["burst_position"]) == ("160308716", 37, 3)


def test_photo_without_exif_gives_empty_fields(tmp_path):
    meta = read_metadata(make_photo(tmp_path / "plain.jpg", make=None, taken=None))
    assert set(meta) == set(FIELDS)
    assert all(value == "" for value in meta.values())


def test_other_camera_brand_keeps_the_date(tmp_path):
    meta = read_metadata(make_photo(tmp_path / "other.jpg", make="Bushnell"))
    assert meta["datetime"] == "2021-01-05 08:54:20"
    assert meta["camera_serial"] == "" and meta["temperature_f"] == ""


def test_not_an_image(tmp_path):
    path = tmp_path / "notes.jpg"
    path.write_text("not a photo")
    assert all(value == "" for value in read_metadata(path).values())
