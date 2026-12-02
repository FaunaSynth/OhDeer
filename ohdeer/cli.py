"""Command line interface.

    ohdeer predict <folder> --out results.csv     one CSV row per photo
    ohdeer weights [--download]                   check (and fetch) the model weights
"""

import argparse
import csv
import sys
import time
from pathlib import Path

from . import __version__
from .boxes import read_boxes
from .config import load_config
from .images import find_images


def build_parser():
    parser = argparse.ArgumentParser(
        prog="ohdeer", description="Deer age and antler predictions for trail-camera photos.")
    parser.add_argument("--version", action="version", version=f"ohdeer {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--config", type=Path, help="settings file to use instead of the defaults")
    shared.add_argument("--weights-dir", type=Path,
                        help="folder with the model weights (default: $OHDEER_WEIGHTS_DIR or ~/.cache/ohdeer/weights)")

    predict = commands.add_parser("predict", parents=[shared], help="predict every photo in a folder")
    predict.add_argument("folder", type=Path, help="folder with trail-camera photos")
    predict.add_argument("--out", type=Path, default=Path("results.csv"), help="output CSV (default: results.csv)")
    predict.add_argument("--boxes", type=Path,
                         help="CSV with existing deer boxes (filename, bbox_origin_x/y, bbox_width/height); "
                              "skips deer detection")
    predict.add_argument("--fast", action="store_true",
                         help="one classifier instead of the ensemble of three: ~1.7x faster, "
                              "about 0.015 lower F1")
    predict.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                         help="where to run the models (default: GPU if available)")
    predict.add_argument("--recursive", action="store_true", help="also process photos in subfolders")
    predict.add_argument("--batch-size", type=int, default=16, help="photos per model call (default: 16)")

    weights = commands.add_parser("weights", parents=[shared], help="show the model weights' status")
    weights.add_argument("--download", action="store_true", help="download missing weights files")
    return parser


def run_predict(args):
    # Heavy imports here, so --help and --version stay instant.
    from .classify import Ensemble, resolve_device
    from .detect import Detector
    from .pipeline import FIELDS, predict
    from .weights import checkpoint_paths, verified

    if not args.folder.is_dir():
        print(f"error: {args.folder} is not a folder", file=sys.stderr)
        return 2
    config = load_config(args.config)
    if args.fast:
        config["model_version"] += "-single"
    photos = find_images(args.folder, recursive=args.recursive)
    device = resolve_device(args.device)
    boxes = detector = None
    if args.boxes:
        boxes = read_boxes(args.boxes)
        where = f"{sum(p.name in boxes for p in photos)} with a given box"
    else:
        detector = Detector(verified(config["detector"], config, args.weights_dir), device)
        where = "deer found by the detector"
    print(f"ohdeer {__version__} ({config['model_version']}): {len(photos)} photos in {args.folder}, "
          f"{where} | device {device}")

    ensemble = Ensemble(checkpoint_paths(config, args.weights_dir, fast=args.fast), config, device)
    start = time.perf_counter()
    counts, rows = {}, []
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        results = predict(photos, ensemble, config, boxes=boxes, detector=detector, batch_size=args.batch_size)
        for n, row in enumerate(results, start=1):
            writer.writerow(row)
            rows.append(row)
            status = row["status"] if row["status"] in ("ok", "no_box", "no_deer") else "unreadable"
            counts[status] = counts.get(status, 0) + 1
            if n % 500 == 0:
                print(f"  {n}/{len(photos)}")
    seconds = time.perf_counter() - start
    print(f"wrote {args.out}: " + ", ".join(f"{v} {k}" for k, v in counts.items())
          + f" | {seconds:.1f} s, {len(photos) / max(seconds, 1e-9):.1f} photos/s")
    write_summaries(rows, config, args.out)
    return 0


def write_summaries(rows, config, out):
    """Visit and camera summaries next to the per-photo results: <name>_events.csv, <name>_cameras.csv."""
    from .summaries import EVENT_FIELDS, cameras, events

    event_rows = events(rows, config)
    camera_rows = cameras(event_rows, config)
    for suffix, table, fields in [("events", event_rows, EVENT_FIELDS),
                                  ("cameras", camera_rows, list(camera_rows[0]) if camera_rows else [])]:
        path = out.with_name(f"{out.stem}_{suffix}.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(table)
        print(f"wrote {path} ({len(table)} rows)")


def run_weights(args):
    from .weights import all_entries, base_url, status, verified, weights_dir

    config = load_config(args.config)
    if args.download:
        for entry in all_entries(config):
            verified(entry, config, args.weights_dir)
    print(f"weights folder: {weights_dir(args.weights_dir)}")
    print(f"download URL:   {base_url(config) or '(not set)'}")
    rows = status(config, args.weights_dir)
    for name, state in rows:
        print(f"  {state:<10} {name}")
    return 0 if all(state == "ok" for _, state in rows) else 1


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "predict":
            return run_predict(args)
        if args.command == "weights":
            return run_weights(args)
    except (FileNotFoundError, ValueError, RuntimeError, ImportError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
