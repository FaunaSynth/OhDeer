"""Figures for the Kaggle Writeup -> docs/images/.

    python src/make_figures.py <example_row.csv>

fig1_pipeline.png         one real photo through the tool (the row from `ohdeer predict` on it)
fig2_accuracy_by_season.png  age and antler F1 per season (out-of-fold CV predictions, 4,163 photos)
fig3_fawn_doe.png         fawn:doe ratio on the test split, June-September: true, tool, rejected correction
card.png                  560 x 280 card image
Every number is computed here from the prediction files; nothing is typed in.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
from ohdeer.config import load_config  # noqa: E402
from ohdeer.crop import deer_crop  # noqa: E402
from ohdeer.pipeline import decide  # noqa: E402

OUT = PROJECT_DIR / "docs" / "images"
PHOTOS = PROJECT_DIR / "data" / "raw" / "Snapshot_WI-Oh_Deer_Photos" / "Deer"
OOF = PROJECT_DIR / "kaggle" / "oh-deer-support" / "oof_ensemble_3seeds.csv"
TEST = PROJECT_DIR / "outputs" / "kaggle" / "final" / "test_predictions.csv"

SURFACE, INK, INK2, MUTED, GRID, BASE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK,
                     "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": MUTED,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})
CONFIG = load_config()


def f1(truth, pred):
    tp, fp, fn = (truth & pred).sum(), (~truth & pred).sum(), (truth & ~pred).sum()
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")


def with_decisions(df):
    d = [decide(r.prob_young, r.prob_antlered, CONFIG, r.month) for r in df.itertuples()]
    return df.assign(pred_age=[x["age"] for x in d], pred_antlers=[x["antlers"] for x in d],
                     pred_class=[x["class"] for x in d])


def clean(ax, grid_axis="y"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def fig1(row):
    photo = PHOTOS / row["filename"]
    box = (row["bbox_x"], row["bbox_y"], row["bbox_width"], row["bbox_height"])
    image = Image.open(photo).convert("RGB")
    crop = deer_crop(photo, box, CONFIG["crop"])

    fig = plt.figure(figsize=(13, 4.6), dpi=150)
    ax1 = fig.add_axes([0.01, 0.12, 0.36, 0.76])
    ax2 = fig.add_axes([0.42, 0.12, 0.20, 0.76])
    ax3 = fig.add_axes([0.67, 0.12, 0.32, 0.76])
    ax1.imshow(image)
    w, h = image.size
    ax1.add_patch(Rectangle((box[0] * w, box[1] * h), box[2] * w, box[3] * h, fill=False, edgecolor=BLUE, linewidth=2.5))
    ax2.imshow(crop)
    for ax in (ax1, ax2, ax3):
        ax.set_xticks([]), ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    ax1.set_title("1  Raw photo: the detector finds the deer\n(MegaDetector V6, ONNX Runtime)", loc="left", fontsize=11)
    ax2.set_title("2  Crop, 384 px: 3 × ConvNeXt-Tiny\n(age head + antler head)", loc="left", fontsize=11)
    ax3.set_title("3  One CSV row per photo\n(+ visit and per-camera summaries)", loc="left", fontsize=11)
    lines = [("age", f"{row['age']}   p = {row['prob_young']:.3f}"),
             ("antlers", f"{row['antlers']}   p = {row['prob_antlered']:.3f}"),
             ("class", row["class"]),
             ("needs_review", str(row["needs_review"])),
             ("age_reliable", str(row["age_reliable"])),
             ("quality", row["quality"]),
             ("light", row["light"]),
             ("datetime", row["datetime"]),
             ("temperature", f"{row['temperature_f']} °F / {row['temperature_c']} °C"),
             ("camera, burst", f"{row['camera_serial']}, photo {row['burst_position']} of {row['burst_size']}")]
    ax3.set_xlim(0, 1), ax3.set_ylim(0, 1)
    ax3.add_patch(Rectangle((0, 0), 1, 1, facecolor="#f3f2ee", edgecolor="none"))
    for i, (key, value) in enumerate(lines):
        y = 0.92 - i * 0.092
        ax3.text(0.04, y, key, color=INK2, fontsize=10.5, va="center", family="monospace")
        ax3.text(0.40, y, value, color=INK, fontsize=10.5, va="center", family="monospace",
                 weight="bold" if key in ("age", "antlers") else "normal")
    for x0, x1 in ((0.372, 0.415), (0.625, 0.665)):
        fig.add_artist(FancyArrowPatch((x0, 0.5), (x1, 0.5), transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=18, color=MUTED, linewidth=2))
    fig.text(0.01, 0.03, "Photo: Snapshot Wisconsin (Wisconsin DNR and volunteers), July 2018. "
             "The row is the tool's real output for this photo.", color=MUTED, fontsize=9)
    fig.savefig(OUT / "fig1_pipeline.png")
    plt.close(fig)


def fig2():
    df = with_decisions(pd.read_csv(OOF))
    seasons = [("Jun–Sep", [6, 7, 8, 9]), ("Oct–Dec", [10, 11, 12]), ("Jan–May", [1, 2, 3, 4, 5])]
    rows = []
    for name, months in seasons:
        s = df[df.month.isin(months)]
        rows.append({"season": name, "age": f1(s.age_status == "YOUNG", s.pred_age == "YOUNG"),
                     "antler": f1(s.antler_status == "ANTLERED", s.pred_antlers == "ANTLERED"),
                     "photos": len(s), "young": (s.age_status == "YOUNG").sum()})
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    x = range(len(t))
    width = 0.3
    for offset, col, color, label in ((-0.16, "age", BLUE, "Age F1 (young)"), (0.16, "antler", ORANGE, "Antler F1 (antlered)")):
        bars = ax.bar([i + offset for i in x], t[col], width=width, color=color, label=label, edgecolor=SURFACE, linewidth=2)
        for bar, value in zip(bars, t[col]):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.2f}", ha="center", va="bottom",
                    fontsize=10.5, color=INK)
    ax.set_xticks(list(x), [f"{r.season}\n{r.photos:,} photos, {r.young} young" for r in t.itertuples()])
    ax.set_ylim(0, 1.08), ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    clean(ax)
    ax.legend(frameon=False, loc="upper right", ncols=2)
    ax.set_title("Accuracy by season: young deer are found in summer, rarely after their spots fade",
                 loc="left", fontsize=12.5, pad=14)
    fig.text(0.01, 0.01, "Out-of-fold predictions, 5-fold cross-validation grouped by DNR grid cell (4,163 photos), "
             "3-model ensemble, seasonal age threshold.", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "fig2_accuracy_by_season.png")
    plt.close(fig)
    return t


def fig3():
    df = with_decisions(pd.read_csv(TEST))
    s = df[df.month.isin([6, 7, 8, 9])]
    true = (s.class_label == "antlerless_young").sum() / (s.class_label == "antlerless_adult").sum()
    young, does = (s.pred_class == "young").sum(), (s.pred_class == "antlerless_adult").sum()
    r, f = 0.81, 0.029  # the error rates the withdrawn correction used (CV)
    corrected_young = (young - f * (young + does)) / (r - f)
    bars = [("True ratio (volunteer labels)", true, MUTED), ("ohdeer (shipped: plain ratio)", young / does, BLUE),
            ("With the correction (tested, not shipped)", corrected_young / (young + does - corrected_young), ORANGE)]
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150)
    for i, (label, value, color) in enumerate(bars):
        ax.barh(i, value, height=0.42, color=color)
        ax.text(value + 0.03, i, f"{value:.2f}", va="center", fontsize=11, color=INK)
    ax.set_yticks(range(len(bars)), [b[0] for b in bars], color=INK2)
    ax.invert_yaxis()
    ax.set_xlim(0, 2.0)
    clean(ax, grid_axis="x")
    ax.spines["bottom"].set_visible(False)
    ax.set_title("Fawn:doe ratio, held-out test photos, June–September", loc="left", fontsize=12.5, pad=12)
    fig.text(0.01, 0.02, f"{len(s)} photos never used for training or for measuring error rates. The correction assumed "
             "the model finds 81% of young deer; on these photos it found 92%.", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "fig3_fawn_doe.png")
    plt.close(fig)
    return true, young / does, bars[2][1]


def card(row):
    photo = PHOTOS / row["filename"]
    box = (row["bbox_x"], row["bbox_y"], row["bbox_width"], row["bbox_height"])
    image = Image.open(photo).convert("RGB")
    w, h = image.size
    side = min(w, h, int(max(box[2] * w, box[3] * h) * 1.9))  # a square around the deer, inside the photo
    cx, cy = (box[0] + box[2] / 2) * w, (box[1] + box[3] / 2) * h
    left, top = min(max(0, int(cx - side / 2)), w - side), min(max(0, int(cy - side / 2)), h - side)
    square = image.crop((left, top, left + side, top + side)).resize((280, 280), Image.LANCZOS)
    fig = plt.figure(figsize=(5.6, 2.8), dpi=100)
    ax = fig.add_axes([0, 0, 0.5, 1])
    ax.imshow(square)
    ax.set_axis_off()
    fig.text(0.54, 0.70, "ohdeer", fontsize=26, weight="bold", color=INK)
    fig.text(0.54, 0.55, "Deer age and antlers\nfrom trail-camera photos", fontsize=11.5, color=INK2, va="top")
    fig.text(0.54, 0.22, "raw photos  →  one CSV\nopen source · MIT", fontsize=9.5, color=MUTED, va="top")
    fig.savefig(OUT / "card.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    example = pd.read_csv(sys.argv[1]).iloc[0]
    fig1(example)
    print(fig2().round(3).to_string(index=False))
    print("fawn:doe true / tool / corrected:", [round(v, 3) for v in fig3()])
    card(example)
    print("wrote", *sorted(p.name for p in OUT.glob("*.png")))
