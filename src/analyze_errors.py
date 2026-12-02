"""Where does the frozen ensemble lose F1, and which fixes could win it back?

Reads the saved predictions of the frozen model (no training, no new inference):
    reports/final/val_check/predictions.csv   validation (715 images)
    reports/final/test/predictions.csv        test (716 images, already used once)
and writes reports/competition/error_analysis.md plus confident_errors.csv.

Antler labels are scored *as given* (the 119 uncertain ones included), because
the leaderboard scores the labels as they are. Each analysis is shown on val and
test separately: a cause that shows up on both is real, not chance.

Analyses
    1. F1 definitions     how much the (unknown) leaderboard definition matters
    2. Error budget       which subgroups hold the false negatives / positives,
                          and the F1 if that group's errors were fixed (upper bound)
    3. Threshold          F1 at our threshold vs the best possible threshold
    4. Out-of-season age  can the model *rank* young deer Oct-May at all?
    5. Label noise        confident errors, and labels that disagree inside one burst
    6. Burst averaging    F1 when probabilities are averaged over a camera trigger
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

PROJECT_DIR = Path(__file__).resolve().parent.parent
FINAL_DIR = PROJECT_DIR / "reports" / "final"
MANIFEST = PROJECT_DIR / "data" / "processed" / "manifest.csv"
OUT_DIR = PROJECT_DIR / "reports" / "competition"

SPLITS = {"val": FINAL_DIR / "val_check" / "predictions.csv", "test": FINAL_DIR / "test" / "predictions.csv"}
THRESHOLDS = {"age": 0.50, "antler": 0.48}  # frozen, chosen on validation
TASKS = {"age": ("prob_young", "YOUNG"), "antler": ("prob_antlered", "ANTLERED")}
GROUPS = ["season", "light", "deer_size", "antler_label_uncertain"]
CONFIDENT = 0.85  # an error is "confident" if the probability is this far on the wrong side


def load(split):
    df = pd.read_csv(SPLITS[split])
    manifest = pd.read_csv(MANIFEST, usecols=["filename", "trigger_id", "capture_event_group"])
    df = df.merge(manifest, on="filename", how="left")
    df["y_age"] = (df["age_status"] == "YOUNG").astype(int)
    df["y_antler"] = (df["antler_status"] == "ANTLERED").astype(int)
    for task, (prob, _) in TASKS.items():
        df[f"pred_{task}"] = (df[prob] >= THRESHOLDS[task]).astype(int)
    return df


def f1(y, p):
    return f1_score(y, p, zero_division=0)


def fmt(v, digits=3, signed=False):
    return f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def three_class(age, antler):
    """Combine the two binary answers into the volunteer classes (young wins, as no antlered young exist)."""
    return np.where(age == 1, "young", np.where(antler == 1, "antlered_adult", "antlerless_adult"))


# 1. F1 definitions --------------------------------------------------------------------------------

def definitions(df):
    out = {}
    for task in TASKS:
        y, p = df[f"y_{task}"], df[f"pred_{task}"]
        out[f"{task} positive-class F1"] = f1(y, p)
        out[f"{task} macro F1"] = f1_score(y, p, average="macro", zero_division=0)
    out["mean of the two positive-class F1"] = (out["age positive-class F1"] + out["antler positive-class F1"]) / 2
    out["mean of the two macro F1"] = (out["age macro F1"] + out["antler macro F1"]) / 2
    truth = three_class(df["y_age"], df["y_antler"])
    pred = three_class(df["pred_age"], df["pred_antler"])
    out["3-class macro F1"] = f1_score(truth, pred, average="macro", zero_division=0)
    out["3-class micro F1 (= accuracy)"] = float((truth == pred).mean())
    return out


# 2. Error budget ----------------------------------------------------------------------------------

def error_budget(df, task):
    """Per subgroup: FN, FP, and F1 of the whole split if that group's errors were all fixed."""
    y, p = df[f"y_{task}"].to_numpy(), df[f"pred_{task}"].to_numpy()
    base = f1(y, p)
    rows = []
    for group in GROUPS:
        for value, idx in df.groupby(group).groups.items():
            mask = df.index.isin(idx)
            fn = int(((y == 1) & (p == 0) & mask).sum())
            fp = int(((y == 0) & (p == 1) & mask).sum())
            fixed = np.where(mask, y, p)
            rows.append((group, value, int(mask.sum()), int((y[mask] == 1).sum()), fn, fp, f1(y, fixed) - base))
    return base, rows


# 3. Threshold ---------------------------------------------------------------------------------------

def best_threshold(y, prob):
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    scores = [f1(y, (prob >= t).astype(int)) for t in grid]
    i = int(np.argmax(scores))
    return grid[i], scores[i]


# 4. Out-of-season age -----------------------------------------------------------------------------

def out_of_season(df):
    off = df[df["season"] != "Jun-Sep"]
    young, adult = off[off["y_age"] == 1], off[off["y_age"] == 0]
    ap = average_precision_score(off["y_age"], off["prob_young"]) if len(young) else float("nan")
    t, best = best_threshold(off["y_age"].to_numpy(), off["prob_young"].to_numpy())
    return {
        "images Oct-May": len(off), "young Oct-May": len(young),
        "median prob_young, young": young["prob_young"].median(),
        "median prob_young, adult": adult["prob_young"].median(),
        "young with prob_young >= 0.5": int((young["prob_young"] >= 0.5).sum()),
        "young with prob_young >= 0.2": int((young["prob_young"] >= 0.2).sum()),
        "AP Oct-May (random = share of young)": ap,
        "share of young Oct-May": len(young) / len(off),
        "best threshold Oct-May (oracle)": t, "F1 Oct-May at that threshold": best,
    }


# 5. Label noise -----------------------------------------------------------------------------------

def confident_errors(df, split):
    rows = []
    for task, (prob, positive) in TASKS.items():
        y = df[f"y_{task}"]
        wrong_side = np.where(y == 1, 1 - df[prob], df[prob])
        bad = df[wrong_side >= CONFIDENT]
        for _, r in bad.iterrows():
            rows.append({"split": split, "task": task, "filename": r["filename"], "label": r["class_label"],
                         "prob": round(float(r[prob]), 3), "month": r["month"], "light": r["light"],
                         "deer_size": r["deer_size"], "antler_label_uncertain": r["antler_label_uncertain"]})
    return pd.DataFrame(rows)


def burst_label_disagreement():
    """Across the whole labelled dataset: triggers (A/B/C of one shot) whose images carry different labels."""
    m = pd.read_csv(MANIFEST, usecols=["trigger_id", "class_label", "age_status", "antler_status"])
    multi = m.groupby("trigger_id").filter(lambda g: len(g) > 1)
    n_triggers = multi["trigger_id"].nunique()
    out = {"triggers with 2+ images": n_triggers}
    for col in ["age_status", "antler_status", "class_label"]:
        out[f"of which {col} differs"] = int((multi.groupby("trigger_id")[col].nunique() > 1).sum())
    return out


# 6. Burst averaging -------------------------------------------------------------------------------

def burst_average(df, key):
    out = {}
    for task, (prob, _) in TASKS.items():
        y = df[f"y_{task}"]
        avg = df.groupby(key)[prob].transform("mean")
        out[task] = (f1(y, df[f"pred_{task}"]), f1(y, (avg >= THRESHOLDS[task]).astype(int)))
    return out


# Report -------------------------------------------------------------------------------------------

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = {s: load(s) for s in SPLITS}
    lines = ["# Competition track: where the frozen model loses F1",
             "",
             "Generated by `src/analyze_errors.py` from the frozen ensemble's saved predictions "
             f"(thresholds age {THRESHOLDS['age']}, antler {THRESHOLDS['antler']}). Antler labels are scored "
             "**as given** (uncertain ones included), as the leaderboard will. Val chose the epochs and "
             "thresholds, so val numbers are slightly optimistic; test was used once already.",
             ""]

    lines += ["## 1. How much the F1 definition matters", ""]
    defs = {s: definitions(d) for s, d in data.items()}
    lines.append(md_table(["definition", "val", "test"],
                          [(k, fmt(defs["val"][k]), fmt(defs["test"][k])) for k in defs["val"]]))
    lines.append("")

    for task in TASKS:
        lines += [f"## 2. Error budget: {task}", "",
                  "FN = missed positives, FP = false alarms. *Gain* = F1 increase of the whole split if every "
                  "error in that group were fixed (an upper bound on what fixing that group can win).", ""]
        for split, df in data.items():
            base, rows = error_budget(df, task)
            lines += [f"**{split}** (F1 {fmt(base)})", ""]
            lines.append(md_table(["group", "value", "images", "positives", "FN", "FP", "gain if fixed"],
                                  [(g, v, n, pos, fn, fp, fmt(gain, signed=True))
                                   for g, v, n, pos, fn, fp, gain in rows]))
            lines.append("")

    lines += ["## 3. Threshold: ours vs the best possible", ""]
    rows = []
    for split, df in data.items():
        for task, (prob, _) in TASKS.items():
            y = df[f"y_{task}"].to_numpy()
            t, best = best_threshold(y, df[prob].to_numpy())
            ours = f1(y, df[f"pred_{task}"])
            ap = average_precision_score(y, df[prob])
            rows.append((split, task, THRESHOLDS[task], fmt(ours), t, fmt(best), fmt(best - ours, signed=True), fmt(ap)))
    lines.append(md_table(["split", "task", "our threshold", "F1", "best threshold", "best F1", "gap", "AP"], rows))
    lines.append("")

    lines += ["## 4. Young deer outside summer (Oct-May)", ""]
    oos = {s: out_of_season(d) for s, d in data.items()}
    lines.append(md_table(["", "val", "test"],
                          [(k, *(fmt(oos[s][k]) if isinstance(oos[s][k], float) else oos[s][k] for s in SPLITS))
                           for k in oos["val"]]))
    lines.append("")

    lines += ["## 5. Label noise", ""]
    conf = pd.concat([confident_errors(d, s) for s, d in data.items()], ignore_index=True)
    conf.to_csv(OUT_DIR / "confident_errors.csv", index=False)
    rows = []
    for split, df in data.items():
        for task in TASKS:
            y, p = df[f"y_{task}"], df[f"pred_{task}"]
            errors = int((y != p).sum())
            n_conf = int(((conf["split"] == split) & (conf["task"] == task)).sum())
            rows.append((split, task, errors, n_conf, f"{n_conf / max(errors, 1):.0%}"))
    lines += [f"Confident errors: the probability is >= {CONFIDENT} on the wrong side. Many of these are label "
              "errors rather than model errors (to be checked by eye; list in `confident_errors.csv`).", ""]
    lines.append(md_table(["split", "task", "errors", "confident errors", "share"], rows))
    lines.append("")
    by_kind = conf.groupby(["task", "label", "antler_label_uncertain"]).size().reset_index(name="n")
    lines.append(md_table(["task", "label", "uncertain antler label", "confident errors"], by_kind.values.tolist()))
    lines.append("")
    dis = burst_label_disagreement()
    lines += ["Labels inside one camera trigger (A/B/C shots a second apart), whole labelled dataset:", ""]
    lines.append(md_table(["", "count"], list(dis.items())))
    lines.append("")

    lines += ["## 6. Averaging probabilities over a burst / visit", ""]
    rows = []
    for split, df in data.items():
        for key in ["trigger_id", "capture_event_group"]:
            res = burst_average(df, key)
            for task, (before, after) in res.items():
                rows.append((split, key, task, fmt(before), fmt(after), fmt(after - before, signed=True)))
    lines.append(md_table(["split", "averaged over", "task", "F1 per image", "F1 averaged", "change"], rows))
    lines.append("")

    (OUT_DIR / "error_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
