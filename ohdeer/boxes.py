"""Reading existing deer boxes (the --boxes option).

Expected columns, as in the Snapshot Wisconsin CSV: filename, bbox_origin_x,
bbox_origin_y, bbox_width, bbox_height. The origin is the box's top-left corner;
all four values are fractions of the photo's width or height. The competition's
data CSV can be passed as it is.
"""

import csv

COLUMNS = ("bbox_origin_x", "bbox_origin_y", "bbox_width", "bbox_height")


def read_boxes(path):
    """{filename: (x, y, width, height)}. One box per photo; a repeated filename keeps the first."""
    boxes = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = {"filename", *COLUMNS} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} lacks the column(s): {', '.join(sorted(missing))}")
        for row in reader:
            boxes.setdefault(row["filename"], tuple(float(row[c]) for c in COLUMNS))
    return boxes
