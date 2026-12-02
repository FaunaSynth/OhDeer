"""Settings: the packaged config.json, optionally overridden by a user's own file."""

import json
from importlib import resources
from pathlib import Path


def load_config(path=None):
    """The default settings, or the file at `path` if given (same keys as ohdeer/config.json)."""
    if path is None:
        text = resources.files("ohdeer").joinpath("config.json").read_text(encoding="utf-8")
    else:
        text = Path(path).read_text(encoding="utf-8")
    return json.loads(text)
