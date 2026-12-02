"""Visits and camera summaries, on hand-made photo rows."""

from ohdeer.config import load_config
from ohdeer.pipeline import age_reliable
from ohdeer.summaries import cameras, events

CONFIG = load_config()


def photo(name, when, camera="111", status="ok", young=0, bucks=0, does=0, reliable=True):
    return {"filename": name, "datetime": when, "camera_serial": camera, "status": status,
            "n_deer": young + bucks + does, "n_young": young, "n_antlered_adult": bucks,
            "n_antlerless_adult": does, "age_reliable": reliable}


def test_photos_seconds_apart_form_one_visit():
    rows = [photo("a", "2021-08-01 10:00:00", does=1),
            photo("b", "2021-08-01 10:00:02", does=1, young=1),  # doe and fawn together
            photo("c", "2021-08-01 10:00:04", young=1),
            photo("d", "2021-08-01 11:30:00", bucks=1),           # much later: a new visit
            photo("e", "2021-08-01 10:00:03", camera="222", does=2)]  # other camera
    evs = sorted(events(rows, CONFIG), key=lambda e: (e["camera_serial"], e["start"]))
    assert [e["n_photos"] for e in evs] == [3, 1, 1]
    first = evs[0]
    assert (first["n_young"], first["n_antlerless_adult"], first["young_present"]) == (1, 1, True)
    assert evs[2]["n_antlerless_adult"] == 2  # max per photo, not the sum


def test_photos_without_time_stay_separate():
    rows = [photo("a", "", does=1), photo("b", "", does=1)]
    assert len(events(rows, CONFIG)) == 2


def test_camera_summary_reports_winter_ratio_as_not_estimable():
    rows = [photo("s1", "2021-08-01 10:00:00", does=1, young=1),
            photo("s2", "2021-08-02 10:00:00", does=1),
            photo("w1", "2021-11-01 10:00:00", does=2, reliable=False)]
    cams = {c["camera_serial"]: c for c in cameras(events(rows, CONFIG), CONFIG)}
    cam = cams["111"]
    assert (cam["young_jun_sep"], cam["does_jun_sep"], cam["fawn_doe_jun_sep"]) == (1, 2, 0.5)
    assert cam["fawn_doe_oct_dec"] == "not estimable"
    assert cam["fawn_doe_jan_may"] == ""  # no deer in that season
    assert cams["ALL"]["deer_events"] == 3


def test_age_reliable():
    doe = {"antlers": "ANTLERLESS"}
    assert age_reliable(doe, 7, CONFIG) and not age_reliable(doe, 11, CONFIG) and not age_reliable(doe, "", CONFIG)
    assert age_reliable({"antlers": "ANTLERED"}, 11, CONFIG)  # antlers: adult in any month
