"""Convert a notebook source (cells marked with '# %%') into a Kaggle notebook.

The .py file is the source of truth: it can be tested locally and diffs cleanly.
Run this after editing it:

    python kaggle/build_notebook.py kaggle/ohdeer_cv.py # competition CV
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = Path(sys.argv[1]).resolve()
TARGET = SOURCE.with_suffix(".ipynb")


def cells(text):
    current, kind = [], None
    for line in text.splitlines():
        if line.startswith("# %%"):
            if kind is not None:
                yield kind, current
            kind = "markdown" if "[markdown]" in line else "code"
            current = []
        else:
            current.append(line)
    if kind is not None:
        yield kind, current


def to_cell(kind, lines):
    while lines and not lines[-1].strip():
        lines.pop()
    while lines and not lines[0].strip():
        lines.pop(0)
    if kind == "markdown":
        lines = [line[2:] if line.startswith("# ") else line.lstrip("#") for line in lines]
    source = [line + "\n" for line in lines]
    if source:
        source[-1] = source[-1].rstrip("\n")
    cell = {"cell_type": kind, "metadata": {}, "source": source}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    return cell


def main():
    notebook = {
        "cells": [to_cell(kind, lines) for kind, lines in cells(SOURCE.read_text(encoding="utf-8"))],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": False},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    TARGET.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {TARGET.name}: {len(notebook['cells'])} cells")


if __name__ == "__main__":
    main()
