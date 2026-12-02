"""Locating, downloading and verifying the model weights.

The weights (three classifier checkpoints of ~111 MB and the 77 MB detector)
live in a weights folder: $OHDEER_WEIGHTS_DIR if set, otherwise
~/.cache/ohdeer/weights. A missing file is downloaded from the base URL in
config.json ("weights_url", or $OHDEER_WEIGHTS_URL), and every file is checked
against its SHA-256 before use, so a corrupted or different file is never used.
"""

import hashlib
import os
import shutil
import sys
import urllib.request
from pathlib import Path


def weights_dir(folder=None):
    if folder:
        return Path(folder)
    return Path(os.environ.get("OHDEER_WEIGHTS_DIR", Path.home() / ".cache" / "ohdeer" / "weights"))


def base_url(config):
    url = os.environ.get("OHDEER_WEIGHTS_URL") or config.get("weights_url")
    return url.rstrip("/") + "/" if url else None


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def all_entries(config):
    """Every weights file the tool may need: the classifier ensemble and the detector."""
    return [*config["weights"], config["detector"]]


def download(url, target):
    """Download to target via a temporary .part file, with a simple progress line."""
    part = target.with_name(target.name + ".part")
    with urllib.request.urlopen(url) as response, open(part, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while chunk := response.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {target.name}: {done / 2**20:.0f} / {total / 2**20:.0f} MB", end="", file=sys.stderr)
    print(file=sys.stderr)
    shutil.move(part, target)


def verified(entry, config, folder=None, allow_download=True):
    """Path of one weights file ({"file": ..., "sha256": ...}), downloaded if missing and checked.
    Raises with a clear message if it can't be found or isn't the expected file."""
    folder = weights_dir(folder)
    path = folder / entry["file"]
    if not path.exists():
        url = base_url(config)
        if not (allow_download and url):
            raise FileNotFoundError(
                f"model weights not found: {path}\nRun `ohdeer weights --download`, or put the files in "
                f"{folder} (or set OHDEER_WEIGHTS_DIR).")
        folder.mkdir(parents=True, exist_ok=True)
        print(f"downloading {entry['file']} from {url}", file=sys.stderr)
        download(url + entry["file"], path)
    if sha256(path) != entry["sha256"]:
        raise ValueError(f"{path} does not match the expected SHA-256 in config.json; "
                         "the file is corrupted or a different model. Delete it and download again.")
    return path


def checkpoint_paths(config, folder=None, fast=False):
    """Paths of the classifier checkpoints, verified. fast=True: only the first (one model instead of three)."""
    members = config["weights"][:1] if fast else config["weights"]
    return [verified(member, config, folder) for member in members]


def status(config, folder=None):
    """[(file, "ok" | "missing" | "wrong file")] for every weights file, without downloading."""
    folder = weights_dir(folder)
    rows = []
    for entry in all_entries(config):
        path = folder / entry["file"]
        state = "missing" if not path.exists() else ("ok" if sha256(path) == entry["sha256"] else "wrong file")
        rows.append((entry["file"], state))
    return rows
