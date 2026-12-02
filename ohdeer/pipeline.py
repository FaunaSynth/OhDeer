"""Photos in, one result row per photo out: find the deer -> crop -> ensemble -> decisions.

Every deer the detector finds is classified. The main columns (box, probabilities,
age, antlers, class) describe the most confident deer; n_young / n_antlered_adult /
n_antlerless_adult count all of them.
"""

import os
from concurrent.futures import ThreadPoolExecutor

from . import detect, exif, quality
from .crop import deer_crop

FIELDS = (["filename", "status", "n_deer", "deer_score", "box_source", "bbox_x", "bbox_y", "bbox_width",
           "bbox_height", "prob_young", "age", "prob_antlered", "antlers", "class", "needs_review", "age_reliable",
           "quality", "brightness", "sharpness", "n_young", "n_antlered_adult", "n_antlerless_adult",
           "young_present"] + exif.FIELDS + ["light", "model_version"])
CLASSES = {"young": "n_young", "antlered_adult": "n_antlered_adult", "antlerless_adult": "n_antlerless_adult"}


def decide(prob_young, prob_antlered, config, month=None):
    """Labels and the review flag from the two probabilities. For antlerless deer photographed outside
    the months in which young deer still look young (month known), YOUNG needs the stricter
    age_threshold_out_of_season: there the model's young calls are mostly wrong."""
    th, margin = config["thresholds"], config["review_margin"]
    antlered = prob_antlered >= th["antler"]
    out_of_season = month not in (None, "") and month not in config["age_reliable_months"]
    age_threshold = config["age_threshold_out_of_season"] if out_of_season and not antlered else th["age"]
    young = prob_young >= age_threshold
    return {
        "prob_young": round(float(prob_young), 4),
        "age": "YOUNG" if young else "ADULT",
        "prob_antlered": round(float(prob_antlered), 4),
        "antlers": "ANTLERED" if antlered else "ANTLERLESS",
        # The volunteers' classes: young deer are never labelled antlered.
        "class": "young" if young else ("antlered_adult" if antlered else "antlerless_adult"),
        # Close to a threshold on either task: worth a human look.
        "needs_review": abs(prob_young - age_threshold) < margin or abs(prob_antlered - th["antler"]) < margin,
    }


def age_reliable(decision, month, config):
    """Can this age answer be trusted? Antlered deer are adults in any month. For antlerless deer the model
    recognises young deer only while they look young (CV recall 0.81 in June-September, about 0.01-0.02
    from October to May, when a yearling looks like a doe); unknown month = not reliable."""
    if decision["antlers"] == "ANTLERED":
        return True
    return month in config["age_reliable_months"]


def safely(function, *args):
    """(result, None), or (None, "unreadable: ...") for a broken photo, so one bad file never stops a run."""
    try:
        return function(*args), None
    except Exception as error:
        return None, f"unreadable: {error}"


def find_deer(loaded, rows, detector, config):
    """Detector boxes for one batch: {index in batch: [boxes, most confident first]} and the photos'
    full decodes for the crops to reuse; fills status/n_deer/deer_score in rows."""
    threshold = config["detector"]["deer_threshold"]
    readable = [i for i, (_, error) in enumerate(loaded) if error is None]
    for i, (_, error) in enumerate(loaded):
        if error:
            rows[i]["status"] = error
    boxes, decoded = {}, {}
    if readable:
        for i, detections in zip(readable, detector.detect([loaded[i][0][0] for i in readable])):
            animals = [d for d in detections if d["label"] == "animal"]
            deer = [d for d in animals if d["score"] >= threshold]
            rows[i].update(n_deer=len(deer), deer_score=round(animals[0]["score"], 4) if animals else 0.0)
            if deer:
                boxes[i] = [d["box"] for d in deer]
                decoded[i] = loaded[i][0][1]
            else:
                rows[i]["status"] = "no_deer"
    return boxes, decoded


def describe(photo_path, config, loaded=None):
    """Per-photo columns that need no deer: camera metadata, and day / night (empty if unreadable).
    loaded: detect.load()'s result for this photo, if the detector runs (no second decode)."""
    meta = exif.read_metadata(photo_path)
    if loaded is not None:
        lit = quality.light(photo_path, config, loaded[0][0][0]) if loaded[1] is None else None
    else:
        lit, _ = safely(quality.light, photo_path, config)
    return {**meta, "light": lit or ""}


def crop_and_measure(photo_path, box, config, decoded, rank):
    """The classifier crop; for the main deer (rank 0) also its image quality."""
    if rank:
        return deer_crop(photo_path, box, config["crop"], decoded), {}
    crop, region = deer_crop(photo_path, box, config["crop"], decoded, with_region=True)
    measures = quality.measure(crop, region)
    return crop, {"quality": quality.verdict(measures, config), **measures}


def read_batch(batch, pool, use_detector, config):
    """The CPU work that doesn't wait for the GPU: each photo decoded once for the detector, metadata,
    day / night."""
    loaded = list(pool.map(lambda p: safely(detect.load, p), batch)) if use_detector else None
    metas = list(pool.map(lambda i: describe(batch[i], config, loaded[i] if loaded else None), range(len(batch))))
    return metas, loaded


def predict(photos, ensemble, config, boxes=None, detector=None, batch_size=16, workers=None):
    """Yields one dict per photo, in the order of `photos`.
    boxes: {filename: (x, y, width, height)} given by the user; photos missing from it get "no_box".
    Without boxes, `detector` finds the deer.

    Speed: the next batch is read and decoded on CPU threads while the GPU works on the current one,
    and each photo is decoded once for both the detector and the crops (identical results)."""
    workers = workers or min(8, os.cpu_count() or 4)
    batches = [photos[s:s + batch_size] for s in range(0, len(photos), batch_size)]
    with ThreadPoolExecutor(max_workers=workers) as pool, ThreadPoolExecutor(max_workers=1) as prefetch:
        upcoming = prefetch.submit(read_batch, batches[0], pool, detector is not None, config) if batches else None
        for b, batch in enumerate(batches):
            metas, loaded = upcoming.result()
            if b + 1 < len(batches):
                upcoming = prefetch.submit(read_batch, batches[b + 1], pool, detector is not None, config)
            # Metadata for every photo, with or without a deer.
            rows = [{"filename": p.name, **meta, "model_version": config["model_version"]}
                    for p, meta in zip(batch, metas)]
            if boxes is not None:
                found = {i: [boxes[p.name]] for i, p in enumerate(batch) if p.name in boxes}
                decoded = {}
                for i in set(range(len(batch))) - set(found):
                    rows[i]["status"] = "no_box"
                source = "given"
            else:
                found, decoded = find_deer(loaded, rows, detector, config)
                source = "detector"
            del loaded

            # Every deer of every photo: (photo index, deer rank). Rank 0 = most confident.
            jobs = [(i, k) for i in sorted(found) for k in range(len(found[i]))]
            crops = list(pool.map(lambda job: safely(crop_and_measure, batch[job[0]], found[job[0]][job[1]],
                                                     config, decoded.get(job[0]), job[1]), jobs))
            del decoded
            ok = []
            for (i, k), (result, error) in zip(jobs, crops):
                if k == 0:
                    x, y, w, h = found[i][0]
                    rows[i].update(box_source=source, bbox_x=round(x, 5), bbox_y=round(y, 5),
                                   bbox_width=round(w, 5), bbox_height=round(h, 5))
                if error:
                    rows[i]["status"] = error
                else:
                    crop, measures = result
                    rows[i].update(measures)
                    ok.append((i, k, crop))
            if ok:
                probs = ensemble.predict([crop for _, _, crop in ok])
                for n, (i, k, _) in enumerate(ok):
                    if rows[i].get("status", "").startswith("unreadable"):
                        continue
                    decision = decide(probs["age"][n], probs["antler"][n], config, rows[i]["month"])
                    if k == 0:
                        rows[i].update(status="ok", **decision,
                                       age_reliable=age_reliable(decision, rows[i]["month"], config),
                                       **dict.fromkeys(CLASSES.values(), 0))
                    rows[i][CLASSES[decision["class"]]] += 1
                for i in {i for i, _, _ in ok}:
                    if rows[i].get("status") == "ok":
                        rows[i]["young_present"] = rows[i]["n_young"] > 0
            yield from rows
