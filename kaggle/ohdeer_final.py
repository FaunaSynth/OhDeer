# %% [markdown]
# # Oh Deer · competition track: the final models
#
# The recipe was chosen with grouped cross-validation (`ohdeer_cv`): crop around
# the deer with 15% padding, 384 px, all antler labels used as given, default
# augmentation, an ensemble of three seeds (42, 43, 44). Without a held-out fold
# there is nothing to early-stop on, so every model trains for a fixed
# **10 epochs** (3 with the encoder frozen + 7 fine-tuning): the median best
# epoch of the 15 CV ensemble runs.
#
# **Stage `check`:** train the ensemble on train + val (4,163 photos) and
# evaluate it **once** on the test split (716 photos), which no competition-track
# decision has used. This is the honest number for the Writeup.
#
# **Stage `submit`:** train the same ensemble on **all** labelled photos
# (4,879). These are the weights `ohdeer` ships with. They have no test number
# of their own; the `check` stage stands in for them.
#
# ## Setup on Kaggle
# 1. **Add data → Competition:** `snapshot-wi-oh-deer`.
# 2. **Add data → your dataset** `oh-deer-support` (`manifest.csv`, `convnext_tiny-983f1562.pth`).
# 3. **Settings → Accelerator:** GPU T4 x2 (one is used). Internet can stay off.
# 4. **Save Version → Save & Run All** (both stages: about 1 hour).
#
# Results: `/kaggle/working/final/` → `ohdeer_final_results.zip` (reports and
# predictions) and `ohdeer_final_weights.zip` (the three submission checkpoints).

# %%
# ---- Settings ------------------------------------------------------------------
import os

RUN_MODE = os.environ.get("OH_DEER_RUN_MODE", "full")      # "smoke" or "full"
STAGES = os.environ.get("OH_DEER_STAGES", "check,submit").split(",")
SEEDS = [42, 43, 44]
TRAIN = {
    "batch_size": 16,
    "frozen_epochs": 3,
    "epochs": 10,              # fixed: median best epoch of the CV ensemble runs
    "head_lr_frozen": 1e-3,
    "encoder_lr": 1e-4,
    "head_lr": 3e-4,
    "weight_decay": 0.05,
}
CROP = {"size": 384, "padding": 0.15}
# Decision thresholds of the frozen research model; the final ones are set in ohdeer's config.
THRESHOLDS = {"age": 0.50, "antler": 0.48}

if RUN_MODE == "smoke":
    TRAIN.update(batch_size=8, frozen_epochs=1, epochs=2)
    SEEDS = [42]
    SMOKE_ROWS = {"train": 96, "test": 64}

# %%
# ---- Imports and environment ---------------------------------------------------
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import hashlib
import json
import math
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
ON_KAGGLE = Path("/kaggle/input").exists()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEVICE == "cuda" and torch.cuda.get_device_capability()[0] >= 7
NUM_WORKERS = 4 if ON_KAGGLE else 0
print(f"torch {torch.__version__} | device {DEVICE} | mixed precision {AMP} | run mode {RUN_MODE} | stages {STAGES}")

# %%
# ---- Inputs ----------------------------------------------------------------------
WEIGHTS_NAME = "convnext_tiny-983f1562.pth"
if ON_KAGGLE:
    INPUT_DIR, WORK_DIR = Path("/kaggle/input"), Path("/kaggle/working")
    MANIFEST_CSV = next(INPUT_DIR.rglob("manifest.csv"))
    WEIGHTS_FILE = next(INPUT_DIR.rglob(WEIGHTS_NAME), None)
    PHOTOS = {p.name: p for p in INPUT_DIR.rglob("SSWI*.jpg")}
else:
    PROJECT_DIR = next(p for p in [Path.cwd(), *Path.cwd().parents]
                       if (p / "data" / "processed" / "manifest.csv").exists())
    WORK_DIR = PROJECT_DIR / "outputs" / "kaggle_local"
    MANIFEST_CSV = PROJECT_DIR / "data" / "processed" / "manifest.csv"
    WEIGHTS_FILE = None
    PHOTOS = {p.name: p for p in (PROJECT_DIR / "data" / "raw" / "Snapshot_WI-Oh_Deer_Photos" / "Deer").glob("SSWI*.jpg")}
if WEIGHTS_FILE is not None:
    hub = Path(torch.hub.get_dir()) / "checkpoints"
    hub.mkdir(parents=True, exist_ok=True)
    if not (hub / WEIGHTS_NAME).exists():
        shutil.copy(WEIGHTS_FILE, hub / WEIGHTS_NAME)

OUT_DIR = WORK_DIR / ("final_smoke" if RUN_MODE == "smoke" else "final")
CACHE_DIR = WORK_DIR / "cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)

manifest = pd.read_csv(MANIFEST_CSV)
ALL = manifest[manifest["image_readable"]].reset_index(drop=True)
ALL["photo_path"] = ALL["filename"].map(lambda n: str(PHOTOS[n]))
ALL["season"] = pd.cut(ALL["month"], [0, 5, 9, 12], labels=["Jan-May", "Jun-Sep", "Oct-Dec"]).astype(str)
TRAINVAL = ALL[ALL["split"].isin(["train", "val"])].reset_index(drop=True)
TEST = ALL[ALL["split"] == "test"].reset_index(drop=True)
if RUN_MODE == "smoke":
    TRAINVAL = TRAINVAL.sample(SMOKE_ROWS["train"], random_state=0).reset_index(drop=True)
    TEST = TEST.sample(SMOKE_ROWS["test"], random_state=0).reset_index(drop=True)
    ALL = pd.concat([TRAINVAL, TEST], ignore_index=True)
print(f"train+val {len(TRAINVAL)} | test {len(TEST)} | all {len(ALL)}")

TASKS = {"age": ("age_status", "YOUNG", "ADULT"), "antler": ("antler_status", "ANTLERED", "ANTLERLESS")}


def targets(rows, task):
    column, positive, negative = TASKS[task]
    return np.where(rows[column] == positive, 1.0, np.where(rows[column] == negative, 0.0, np.nan))

# %%
# ---- Crops (cached as JPEG q95, exactly as in training and in ohdeer) ---------------
LETTERBOX_COLOR = (124, 116, 104)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def letterbox(image, size):
    scale = size / max(image.width, image.height)
    resized = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), LETTERBOX_COLOR)
    canvas.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2))
    return canvas


def render_crop(row, size, padding):
    image = Image.open(row.photo_path)
    width, height = image.size
    x1, y1 = row.bbox_origin_x, row.bbox_origin_y
    x2, y2 = x1 + row.bbox_width, y1 + row.bbox_height
    pad_x, pad_y = row.bbox_width * padding, row.bbox_height * padding
    x1, y1 = max(0.0, x1 - pad_x), max(0.0, y1 - pad_y)
    x2, y2 = min(1.0, x2 + pad_x), min(1.0, y2 + pad_y)
    reduce = min(1.0, size / max((x2 - x1) * width, (y2 - y1) * height))
    image.draft("RGB", (math.ceil(width * reduce), math.ceil(height * reduce)))
    image = image.convert("RGB")
    w, h = image.size
    return letterbox(image.crop((round(x1 * w), round(y1 * h), round(x2 * w), round(y2 * h))), size)


def build_cache(rows):
    folder = CACHE_DIR / f"crop_{CROP['size']}_pad{round(CROP['padding'] * 100):02d}"
    folder.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows.itertuples(index=False) if not (folder / r.filename).exists()]
    if todo:
        with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
            list(pool.map(lambda r: render_crop(r, CROP["size"], CROP["padding"]).save(folder / r.filename, quality=95),
                          todo))
        print(f"cached {len(todo)} crops")
    return folder


CACHE = build_cache(ALL)

# %%
# ---- Dataset, model, training (same recipe as ohdeer_cv) ------------------------
class DeerDataset(Dataset):
    def __init__(self, rows, transform):
        self.paths = [CACHE / n for n in rows["filename"]]
        self.targets = np.stack([targets(rows, t) for t in TASKS], axis=1).astype(np.float32)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(Image.open(self.paths[i]).convert("RGB")), torch.from_numpy(self.targets[i])


NORMALIZE = [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
TRAIN_TF = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1), fill=LETTERBOX_COLOR),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
    transforms.RandomGrayscale(p=0.1),
    *NORMALIZE,
])
EVAL_TF = transforms.Compose(NORMALIZE)


class DeerNet(nn.Module):
    """Same parameter names as ohdeer/classify.py, so the checkpoints load in the tool."""

    def __init__(self, positive_rates):
        super().__init__()
        backbone = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        self.encoder = nn.Sequential(backbone.features, backbone.avgpool, backbone.classifier[0], backbone.classifier[1])
        self.heads = nn.ModuleDict({task: nn.Linear(768, 1) for task in TASKS})
        for task, rate in positive_rates.items():
            nn.init.constant_(self.heads[task].bias, math.log(rate / (1 - rate)))

    def forward(self, images):
        features = self.encoder(images)
        return {task: head(features).squeeze(1) for task, head in self.heads.items()}


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s); random.seed(s)


def make_loader(dataset, shuffle, seed):
    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(dataset, batch_size=TRAIN["batch_size"], shuffle=shuffle, num_workers=NUM_WORKERS,
                      pin_memory=DEVICE == "cuda", persistent_workers=NUM_WORKERS > 0,
                      worker_init_fn=seed_worker, generator=g)


def loss_fn(logits, batch_targets):
    total = 0.0
    for j, task in enumerate(TASKS):
        t = batch_targets[:, j]
        keep = ~torch.isnan(t)
        if keep.any():
            total = total + F.binary_cross_entropy_with_logits(logits[task][keep].float(), t[keep])
    return total


def train_model(rows, seed, out_path):
    """Fixed number of epochs; saves the final weights."""
    if out_path.exists():
        print(f"{out_path.name}: already trained, skipping")
        return
    seed_everything(seed)
    loader = make_loader(DeerDataset(rows, TRAIN_TF), shuffle=True, seed=seed)
    model = DeerNet({t: float(np.nanmean(targets(rows, t))) for t in TASKS}).to(DEVICE)
    model = model.to(memory_format=torch.channels_last)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=AMP)
    start = time.perf_counter()
    for epoch in range(1, TRAIN["epochs"] + 1):
        frozen = epoch <= TRAIN["frozen_epochs"]
        if epoch == 1 or epoch == TRAIN["frozen_epochs"] + 1:
            for p in model.encoder.parameters():
                p.requires_grad = not frozen
            heads = list(model.heads.parameters())
            groups = ([{"params": heads, "lr": TRAIN["head_lr_frozen"]}] if frozen else
                      [{"params": list(model.encoder.parameters()), "lr": TRAIN["encoder_lr"]},
                       {"params": heads, "lr": TRAIN["head_lr"]}])
            optimizer = torch.optim.AdamW(groups, weight_decay=TRAIN["weight_decay"])
        model.train()
        total, n = 0.0, 0
        for images, batch_targets in loader:
            images = images.to(DEVICE, non_blocking=True).to(memory_format=torch.channels_last)
            batch_targets = batch_targets.to(DEVICE, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=AMP):
                logits = model(images)
            loss = loss_fn(logits, batch_targets)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(images); n += len(images)
        print(f"  {out_path.stem} epoch {epoch:2d} {'frozen' if frozen else 'finetune'} train loss {total / n:.3f}")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out_path)
    print(f"  saved {out_path.name} ({(time.perf_counter() - start) / 60:.1f} min)")


@torch.no_grad()
def predict(rows, checkpoint):
    model = DeerNet({t: 0.5 for t in TASKS}).to(DEVICE).to(memory_format=torch.channels_last).eval()
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))
    out = {t: [] for t in TASKS}
    for images, _ in make_loader(DeerDataset(rows, EVAL_TF), shuffle=False, seed=0):
        images = images.to(DEVICE).to(memory_format=torch.channels_last)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=AMP):
            logits = model(images)
        for t in TASKS:
            out[t].append(torch.sigmoid(logits[t].float()).cpu())
    return {t: torch.cat(v).numpy() for t, v in out.items()}

# %%
# ---- Scoring (test stage) ------------------------------------------------------------
def f1(y, p, th):
    keep = ~np.isnan(y)
    y, pred = y[keep] == 1, p[keep] >= th
    tp, fp, fn = (pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum()
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0


def scores(rows, probs):
    y_age, y_ant = targets(rows, "age"), targets(rows, "antler")
    certain = ~rows["antler_label_uncertain"].to_numpy()
    s = {"age": f1(y_age, probs["age"], THRESHOLDS["age"]),
         "antler_all": f1(y_ant, probs["antler"], THRESHOLDS["antler"]),
         "antler_certain": f1(y_ant[certain], probs["antler"][certain], THRESHOLDS["antler"]),
         "age_ap": float(average_precision_score(y_age, probs["age"])),
         "antler_ap": float(average_precision_score(y_ant, probs["antler"]))}
    s["mean_f1"] = (s["age"] + s["antler_all"]) / 2
    return s


def bootstrap(rows, probs, n_boot=2000, seed=0):
    """95% CIs, resampling whole grid cells (photos from one site move together)."""
    cells = rows["grid_cell"].to_numpy()
    groups = [np.flatnonzero(cells == c) for c in np.unique(cells)]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        sub = rows.iloc[idx].reset_index(drop=True)
        s = scores(sub, {t: probs[t][idx] for t in TASKS})
        draws.append([s["age"], s["antler_all"], s["mean_f1"]])
    lo, hi = np.percentile(np.array(draws), [2.5, 97.5], axis=0)
    return {k: (lo[i], hi[i]) for i, k in enumerate(["age", "antler_all", "mean_f1"])}

# %%
# ---- Stage "check": train on train + val, evaluate once on test -----------------------
if "check" in STAGES:
    print(f"\n=== check: train on {len(TRAINVAL)} photos, evaluate once on {len(TEST)} test photos ===")
    members = []
    for seed in SEEDS:
        path = OUT_DIR / f"check_s{seed}.pt"
        train_model(TRAINVAL, seed, path)
        members.append(predict(TEST, path))
    ensemble = {t: np.mean([m[t] for m in members], axis=0) for t in TASKS}
    single = scores(TEST, members[0])
    full = scores(TEST, ensemble)
    ci = bootstrap(TEST, ensemble)
    TEST[["filename", "grid_cell", "month", "season", "class_label", "age_status", "antler_status",
          "antler_label_uncertain"]].assign(
        **{f"prob_young_s{s}": m["age"] for s, m in zip(SEEDS, members)},
        **{f"prob_antlered_s{s}": m["antler"] for s, m in zip(SEEDS, members)},
        prob_young=ensemble["age"], prob_antlered=ensemble["antler"]).to_csv(OUT_DIR / "test_predictions.csv",
                                                                           index=False)
    by_season = []
    for season, idx in TEST.groupby("season").groups.items():
        sub = TEST.loc[idx].reset_index(drop=True)
        s = scores(sub, {t: ensemble[t][idx] for t in TASKS})
        by_season.append(f"| {season} | {len(sub)} | {int((sub['age_status'] == 'YOUNG').sum())} | {s['age']:.3f} | "
                         f"{int((sub['antler_status'] == 'ANTLERED').sum())} | {s['antler_all']:.3f} |")
    report = [
        "# Final competition model: test check", "",
        f"Ensemble of seeds {SEEDS}, trained on train + val ({len(TRAINVAL)} photos) for {TRAIN['epochs']} epochs; "
        f"evaluated once on the test split ({len(TEST)} photos, given boxes). Thresholds age {THRESHOLDS['age']}, "
        f"antler {THRESHOLDS['antler']}. 95% CIs from a grid-cell bootstrap. The test split was also used once, "
        "for the frozen research model (8 Nov); no competition-track choice was made on it.", "",
        "| | age F1 | antler F1 (all labels) | mean F1 | antler F1 (certain) | age AP | antler AP |",
        "|---|---|---|---|---|---|---|",
        f"| one model (seed {SEEDS[0]}) | {single['age']:.3f} | {single['antler_all']:.3f} | {single['mean_f1']:.3f} | "
        f"{single['antler_certain']:.3f} | {single['age_ap']:.3f} | {single['antler_ap']:.3f} |",
        f"| **ensemble** | **{full['age']:.3f}** [{ci['age'][0]:.3f}, {ci['age'][1]:.3f}] | "
        f"**{full['antler_all']:.3f}** [{ci['antler_all'][0]:.3f}, {ci['antler_all'][1]:.3f}] | "
        f"**{full['mean_f1']:.3f}** [{ci['mean_f1'][0]:.3f}, {ci['mean_f1'][1]:.3f}] | {full['antler_certain']:.3f} | "
        f"{full['age_ap']:.3f} | {full['antler_ap']:.3f} |", "",
        "Frozen research model on the same test split (8 Nov): age 0.807, antler (all) 0.845, mean 0.826.", "",
        "## By season (ensemble)", "",
        "| season | photos | young | age F1 | antlered | antler F1 (all) |", "|---|---|---|---|---|---|",
        *by_season, ""]
    (OUT_DIR / "test_report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))

# %%
# ---- Stage "submit": train on every labelled photo -----------------------------------
if "submit" in STAGES:
    print(f"\n=== submit: train on all {len(ALL)} labelled photos ===")
    weights = []
    for seed in SEEDS:
        path = OUT_DIR / f"crop384_all_full_s{seed}.pt"
        train_model(ALL, seed, path)
        weights.append({"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "seed": seed, "train_photos": len(ALL), "epochs": TRAIN["epochs"]})
    (OUT_DIR / "weights.json").write_text(json.dumps(weights, indent=2))
    print(json.dumps(weights, indent=2))

# %%
# ---- Package for download ----------------------------------------------------------------
results = WORK_DIR / "ohdeer_final_results"
if results.exists():
    shutil.rmtree(results)
shutil.copytree(OUT_DIR, results, ignore=shutil.ignore_patterns("*.pt"))
print("Download:", shutil.make_archive(str(results), "zip", results))
shutil.rmtree(results)
submit = sorted(OUT_DIR.glob("crop384_all_full_s*.pt"))
if submit:
    weights_dir = WORK_DIR / "ohdeer_final_weights"
    weights_dir.mkdir(exist_ok=True)
    for p in submit + [OUT_DIR / "weights.json"]:
        shutil.copy(p, weights_dir / p.name)
    print("Download:", shutil.make_archive(str(weights_dir), "zip", weights_dir))
    shutil.rmtree(weights_dir)
