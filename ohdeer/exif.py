"""Metadata the camera stores in each photo (EXIF).

Snapshot Wisconsin cameras write the date and time to DateTimeOriginal, and
pack the rest into the Make field:

    "190300009, Temp(33), picture type(1), and picture # sequence (1/3)"
     camera serial  temperature (deg F)      position in the 3-photo burst

Checked on all 4,879 readable labelled photos: the date matches the dataset's
year and month in 100%; temperature medians run from 24 (January) to 68 (July),
so the unit is deg F; below 0 the camera stores the value as an unsigned 16-bit
number (65524 = -12). The serial identifies the physical camera, which can move
between sites. Photos from other cameras simply leave these fields empty.
The camera's flash tag is 0 on every photo, night ones included, so it is not used.
"""

import re
from datetime import datetime

from PIL import Image

FIELDS = ["datetime", "month", "hour", "season", "temperature_f", "temperature_c",
          "camera_serial", "burst_position", "burst_size"]

MAKE_PATTERN = re.compile(r"\s*([^,]+),\s*Temp\((\d+)\).*sequence \((\d+)/(\d+)\)")
EXIF_IFD, DATETIME_ORIGINAL, DATETIME, MAKE = 0x8769, 36867, 306, 271
SEASONS = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
           6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}


def _text(value):
    return str(value).replace("\x00", "").strip() if value is not None else ""


def read_metadata(photo_path):
    """Dict with FIELDS; a field is "" when the photo doesn't carry it."""
    out = dict.fromkeys(FIELDS, "")
    try:
        exif = Image.open(photo_path).getexif()
    except Exception:  # unreadable file: the pipeline reports it; metadata stays empty
        return out
    stamp = _text(exif.get_ifd(EXIF_IFD).get(DATETIME_ORIGINAL) or exif.get(DATETIME))
    try:
        taken = datetime.strptime(stamp, "%Y:%m:%d %H:%M:%S")
        out.update(datetime=taken.isoformat(sep=" "), month=taken.month, hour=taken.hour,
                   season=SEASONS[taken.month])
    except ValueError:
        pass
    match = MAKE_PATTERN.match(_text(exif.get(MAKE)))
    if match:
        serial, temp, position, size = match.groups()
        temp = int(temp)
        if temp > 32767:  # negative values are stored as unsigned 16-bit
            temp -= 65536
        # Serials appear as "190300009" or "CAMERA ID(190300009)" (12% of photos); keep the number.
        digits = re.search(r"\d+", serial)
        out.update(temperature_f=temp, temperature_c=round((temp - 32) * 5 / 9, 1),
                   camera_serial=digits.group() if digits else "",
                   burst_position=int(position), burst_size=int(size))
    return out
