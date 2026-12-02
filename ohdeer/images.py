"""Finding the photos to process."""

from pathlib import Path

PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png"}


def find_images(folder, recursive=False):
    """Photos in `folder` (and its subfolders if recursive), sorted by path for a stable output order."""
    folder = Path(folder)
    candidates = folder.rglob("*") if recursive else folder.iterdir()
    return sorted(p for p in candidates if p.is_file() and p.suffix.lower() in PHOTO_SUFFIXES)
