"""Visit (event) and per-camera summaries from the per-photo results.

Events: a camera takes bursts, and a deer often stays for several of them.
Photos from the same camera taken at most `event_gap_seconds` apart form one
visit. Counts per visit are the largest number of each class seen in any one
photo of the visit (the deer in different photos are usually the same animals).
Volunteers classify Snapshot Wisconsin photos per event in the same way.

Cameras: totals per camera, deer visits per day, buck:doe ratio, and the
fawn:doe ratio per season, as the model sees it. In June-September (the months
in age_reliable_months) the model finds most young deer: 80-92% on held-out
photos, depending on the photos and on how much data the models were trained on,
so the ratio is likely somewhat low. From October to May it finds 1-2% of young
deer (they look like does): the ratio is reported as not estimable.

A correction for the missed young deer (Rogan-Gladen, with the CV error rates)
was tested and not shipped: on the held-out test split it moved the ratio from
1.09 to 1.70, further from the true 1.22, because the recall it assumes (0.81)
did not hold for models trained on more data (0.92).
"""

from datetime import datetime

EVENT_FIELDS = ["event_id", "camera_serial", "start", "end", "month", "n_photos", "n_photos_with_deer", "max_deer",
                "n_young", "n_antlered_adult", "n_antlerless_adult", "young_present", "age_reliable"]
COUNTS = ["n_young", "n_antlered_adult", "n_antlerless_adult"]


def _time(row):
    try:
        return datetime.fromisoformat(str(row.get("datetime", "")))
    except ValueError:
        return None


def events(rows, config):
    """Group photo rows into visits; returns a list of event dicts (EVENT_FIELDS)."""
    gap = config["event_gap_seconds"]
    timed = sorted(((str(r.get("camera_serial") or "unknown"), _time(r), r) for r in rows),
                   key=lambda t: (t[0], t[1] or datetime.min))
    groups, current, last = [], [], None
    for camera, taken, row in timed:
        joins = (current and taken is not None and last is not None and camera == last[0]
                 and (taken - last[1]).total_seconds() <= gap)
        if current and not joins:
            groups.append(current)
            current = []
        current.append((camera, taken, row))
        last = (camera, taken) if taken is not None else None
    if current:
        groups.append(current)

    out = []
    for group in groups:
        camera = group[0][0]
        times = [t for _, t, _ in group if t is not None]
        deer_rows = [r for _, _, r in group if r.get("status") == "ok"]
        event = {"camera_serial": camera, "n_photos": len(group), "n_photos_with_deer": len(deer_rows),
                 "start": min(times).isoformat(sep=" ") if times else "",
                 "end": max(times).isoformat(sep=" ") if times else "",
                 "month": min(times).month if times else "",
                 "max_deer": max([int(r.get("n_deer") or 1) for r in deer_rows], default=0)}
        for column in COUNTS:
            event[column] = max([int(r[column]) for r in deer_rows], default=0)
        event["young_present"] = event["n_young"] > 0
        event["age_reliable"] = bool(deer_rows) and all(r.get("age_reliable") for r in deer_rows)
        event["event_id"] = f"{camera}_{event['start'] or group[0][2]['filename']}"
        out.append(event)
    return out


def season_of(month, config):
    for name, months in config["fawn_doe_seasons"].items():
        if not name.startswith("_") and month in months:
            return name
    return None


def ratio(numerator, denominator):
    return round(numerator / denominator, 3) if denominator else ""


def cameras(event_rows, config):
    """One summary row per camera, plus an 'ALL' row."""
    seasons = [s for s in config["fawn_doe_seasons"] if not s.startswith("_")]
    by_camera = {}
    for e in event_rows:
        by_camera.setdefault(e["camera_serial"], []).append(e)
    by_camera["ALL"] = list(event_rows)

    out = []
    for camera, evs in by_camera.items():
        deer_events = [e for e in evs if e["n_photos_with_deer"]]
        dates = sorted(datetime.fromisoformat(e["start"]).date() for e in evs if e["start"])
        days = (dates[-1] - dates[0]).days + 1 if dates else ""
        row = {"camera_serial": camera, "events": len(evs), "deer_events": len(deer_events),
               "first_date": dates[0].isoformat() if dates else "", "last_date": dates[-1].isoformat() if dates else "",
               "days_span": days, "deer_events_per_day": ratio(len(deer_events), days) if days else ""}
        for column in COUNTS:
            row[column] = sum(e[column] for e in deer_events)
        row["buck_doe_ratio"] = ratio(row["n_antlered_adult"], row["n_antlerless_adult"])
        for season in seasons:
            sub = [e for e in deer_events if season_of(e["month"], config) == season]
            young = sum(e["n_young"] for e in sub)
            does = sum(e["n_antlerless_adult"] for e in sub)
            key = season.replace("-", "_").lower()
            row[f"young_{key}"], row[f"does_{key}"] = young, does
            reliable = set(config["fawn_doe_seasons"][season]) <= set(config["age_reliable_months"])
            row[f"fawn_doe_{key}"] = ratio(young, does) if reliable else ("not estimable" if young + does else "")
        out.append(row)
    return out
