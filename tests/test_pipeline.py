"""The pipeline with stand-in models: checks the bookkeeping, not the networks."""

import numpy as np
from conftest import make_photo

from ohdeer.config import load_config
from ohdeer.pipeline import FIELDS, decide, predict

CONFIG = load_config()


class FakeEnsemble:
    """Every deer: 70% young, 10% antlered."""

    def predict(self, crops):
        return {"age": np.full(len(crops), 0.7), "antler": np.full(len(crops), 0.1)}


class FakeDetector:
    """A deer in photos whose name contains 'deer', nothing elsewhere."""

    def __init__(self):
        self.names = []

    def detect(self, prepared):
        results = []
        for _ in prepared:
            name = self.names.pop(0)
            deer = [{"label": "animal", "score": 0.97, "box": (0.2, 0.3, 0.4, 0.5)}] if "deer" in name else []
            results.append(deer + [{"label": "animal", "score": 0.2, "box": (0.0, 0.0, 0.1, 0.1)}])
        return results


def folder(tmp_path):
    photos = [make_photo(tmp_path / "1_deer.jpg"), make_photo(tmp_path / "2_empty.jpg")]
    broken = tmp_path / "3_broken_deer.jpg"
    broken.write_bytes(make_photo(tmp_path / "x.jpg").read_bytes()[:2000])  # truncated JPEG
    return photos + [broken]


def test_detector_mode(tmp_path):
    photos = folder(tmp_path)
    detector = FakeDetector()
    detector.names = [p.name for p in photos if p.name != "3_broken_deer.jpg"]  # the broken one never reaches it
    rows = list(predict(photos, FakeEnsemble(), CONFIG, detector=detector, batch_size=2))

    assert [r["filename"] for r in rows] == [p.name for p in photos]  # input order kept across batches
    deer, empty, broken = rows
    assert deer["status"] == "ok" and deer["box_source"] == "detector" and deer["n_deer"] == 1
    # p(young) 0.7 in January (the synthetic photos' date): below the out-of-season threshold of 0.90
    assert deer["age"] == "ADULT" and deer["class"] == "antlerless_adult" and deer["antlers"] == "ANTLERLESS"
    assert empty["status"] == "no_deer" and empty["n_deer"] == 0 and empty["deer_score"] == 0.2
    assert broken["status"].startswith("unreadable")
    assert all(r["datetime"] == "2021-01-05 08:54:20" for r in (deer, empty))  # metadata for every photo
    assert deer["light"] == empty["light"] == "day" and broken["light"] == ""  # day / night for every photo
    assert deer["quality"] == "blurred" and deer["sharpness"] == 0.0  # a flat synthetic photo has no detail
    assert "quality" not in empty
    assert all(set(r) <= set(FIELDS) for r in rows)


class TwoDeerDetector:
    """Every photo: two deer above the threshold."""

    def detect(self, prepared):
        return [[{"label": "animal", "score": 0.95, "box": (0.1, 0.3, 0.3, 0.5)},
                 {"label": "animal", "score": 0.80, "box": (0.6, 0.4, 0.2, 0.3)}] for _ in prepared]


class FirstYoungEnsemble:
    """Within each call: the first crop is young, the others adult does."""

    def predict(self, crops):
        age = np.array([0.9] + [0.1] * (len(crops) - 1))
        return {"age": age, "antler": np.zeros(len(crops))}


def test_every_deer_is_classified_and_counted(tmp_path):
    photo = make_photo(tmp_path / "doe_and_fawn.jpg")  # January photo
    [row] = predict([photo], FirstYoungEnsemble(), CONFIG, detector=TwoDeerDetector())
    assert row["n_deer"] == 2
    assert (row["n_young"], row["n_antlerless_adult"], row["young_present"]) == (1, 1, True)
    assert row["class"] == "young"  # main columns: the most confident deer
    assert row["age_reliable"] is False  # antlerless deer in January


def test_given_boxes_mode(tmp_path):
    photos = folder(tmp_path)[:2]
    rows = list(predict(photos, FakeEnsemble(), CONFIG, boxes={"1_deer.jpg": (0.2, 0.3, 0.4, 0.5)}))
    assert rows[0]["status"] == "ok" and rows[0]["box_source"] == "given"
    assert rows[1]["status"] == "no_box"


def test_decisions_and_review_flag():
    th = CONFIG["thresholds"]
    clear = decide(0.02, 0.97, CONFIG)
    assert (clear["age"], clear["antlers"], clear["class"], clear["needs_review"]) == \
        ("ADULT", "ANTLERED", "antlered_adult", False)
    assert decide(th["age"] + 0.05, 0.0, CONFIG)["needs_review"]  # close to the age threshold
    assert decide(0.0, th["antler"] - 0.05, CONFIG)["needs_review"]  # close to the antler threshold
    assert decide(0.9, 0.9, CONFIG)["class"] == "young"  # young deer are never "antlered" in the volunteer classes


def test_stricter_age_threshold_out_of_season():
    assert decide(0.7, 0.0, CONFIG, month=8)["age"] == "YOUNG"     # summer: 0.50
    assert decide(0.7, 0.0, CONFIG, month=11)["age"] == "ADULT"    # antlerless in November: needs 0.90
    assert decide(0.95, 0.0, CONFIG, month=11)["age"] == "YOUNG"   # a very clear fawn is still called young
    assert decide(0.7, 0.0, CONFIG)["age"] == "YOUNG"              # unknown month: 0.50
    assert decide(0.85, 0.0, CONFIG, month=11)["needs_review"]     # review margin around the 0.90 threshold
