# %% [markdown]
# # Oh Deer · competition track: grouped cross-validation
#
# Every competition experiment is judged here, on **5-fold grouped CV over
# train + val** (4,163 images). Each fold's model is trained on the other four
# folds and predicts its own fold, so every image gets one **out-of-fold (OOF)**
# prediction from a model that never saw its grid cell. 4,163 scored images
# instead of 715 makes differences of 1–2 F1 points visible.
#
# **Scoring = labels as given** (the uncertain antler labels included), because
# the judges will score them that way. The test split is never loaded: it stays
# locked for one final check of the competition model.
#
# **`PLAN = "distill"`** (current): the 3-seed ensemble beat one model by
# +0.015 mean F1, at 3× the inference cost. Can one model learn most of that
# gain? A *student* learns from the ensemble (the *teacher*): its targets are
# 0.5 × label + 0.5 × the teachers' probability. For each fold the three
# teachers are retrained and kept, so the student's targets come only from
# models that never saw that fold (no leakage into the score).
#
# | Experiment | What it is |
# |---|---|
# | `crop384_all_seed42` | one model (baseline, read from the input) |
# | `teacher_ensemble` | seeds 42, 43, 44 retrained with checkpoints; its OOF = the ensemble |
# | `student_distilled` | one model (seed 42) trained on the teachers' soft targets |
#
# Also a reproducibility check: the retrained seed-42 teacher must match the
# saved seed-42 predictions. About 3–3.5 hours on a T4.
#
# **`PLAN = "ensemble"`** (done 20 Nov 2026, +0.015 mean F1): the frozen research model averages 3
# models (seeds 42, 43, 44); on test that gave about +0.03 age F1 over one model,
# at 3× the inference cost. Is that gain real on 4,163 images, and how much do
# single models differ just by training luck? This decides ensemble vs single
# model vs distillation (F1 points against speed and efficiency points).
#
# | Experiment | What it is |
# |---|---|
# | `crop384_all_seed42` | baseline: the `labels` winner, seed 42 (read from the input, not retrained) |
# | `crop384_all_seed43`, `crop384_all_seed44` | the same recipe, other seeds (trained here) |
# | `ensemble_3seeds` | mean probability of the three (no training) |
#
# **`PLAN = "age"`** (done 20 Nov 2026, no gain): every young deer from
# Oct–May shown 4× per epoch (`crop384_all_young4`) vs `crop384_all`.
#
# **`PLAN = "labels"`** (done 20 Nov 2026, no difference): uncertain antler
# labels masked in training (`crop384_masked`) vs used as given (`crop384_all`).
#
# All experiments use the frozen model's recipe (crop, 15% padding, 384 px,
# default augmentation, same learning rates) and choose the best epoch on the
# mean of age F1 and all-label antler F1 of the held-out fold.
#
# ## Setup on Kaggle
# 1. **Add data → Competition:** `snapshot-wi-oh-deer`.
# 2. **Add data → your dataset** `oh-deer-support` (new version) with
#    `manifest.csv`, `cv_folds.csv`, `convnext_tiny-983f1562.pth` and the
#    saved baseline predictions `oof_crop384_all.csv` (local folder
#    `kaggle/oh-deer-support/`).
# 3. **Settings → Accelerator:** GPU T4 x2 (one is used). Internet can stay off.
# 4. Check with `RUN_MODE = "smoke"` first (a few minutes), then set `"full"`
#    and **Save Version → Save & Run All** (ensemble plan: about 2 hours; age: 1 hour; labels: 2 hours).
#
# Results go to `/kaggle/working/cv_<plan>/` and are zipped into
# `ohdeer_cv_<plan>.zip`. Finished runs are skipped on a re-run.

# %%
# ---- Settings you may change -------------------------------------------------
import os

RUN_MODE = os.environ.get("OH_DEER_RUN_MODE", "full")  # "smoke" or "full"
PLAN = os.environ.get("OH_DEER_PLAN", "distill")  # "distill", "ensemble", "age" or "labels"
# One seed first: 5 folds already average over 5 models. Add seeds if a difference is close.
SEEDS = [int(s) for s in os.environ.get("OH_DEER_SEEDS", "42").split(",")]
FOLDS = [0, 1, 2, 3, 4]
SAVE_CHECKPOINTS = False   # fold models are for comparison only (~110 MB each)

TRAIN = {
    "batch_size": 16,
    "frozen_epochs": 3,
    "max_epochs": 30,          # total, frozen + fine-tuning
    "patience": 5,             # early stopping, in epochs
    "head_lr_frozen": 1e-3,
    "encoder_lr": 1e-4,
    "head_lr": 3e-4,
    "weight_decay": 0.05,
    "threshold": 0.5,
}

# Each experiment: a name plus the settings that differ. Add keys here (and use
# them in the code below) for new experiments. The first experiment of a plan is
# its baseline. Optional keys:
#   "seeds":      seeds for this experiment (default SEEDS; OOF = mean over them)
#   "from_input": reuse saved OOF predictions instead of retraining: True means
#                 oof_<name>.csv, a string names the file. Training is
#                 deterministic, so a rerun would give the same predictions.
#   "combine":    no training; the mean probability of the listed experiments
_MASKED = {"name": "crop384_masked", "size": 384, "padding": 0.15, "mask_uncertain_antler": True,
           "oversample_young_oct_may": 1}
_ALL = {**_MASKED, "name": "crop384_all", "mask_uncertain_antler": False}
PLANS = {
    "labels": [_MASKED, _ALL],
    "age": [
        {**_ALL, "from_input": True},
        {**_ALL, "name": "crop384_all_young4", "oversample_young_oct_may": 4},
    ],
    "ensemble": [
        {**_ALL, "name": "crop384_all_seed42", "from_input": "oof_crop384_all.csv"},
        {**_ALL, "name": "crop384_all_seed43", "seeds": [43]},
        {**_ALL, "name": "crop384_all_seed44", "seeds": [44]},
        {"name": "ensemble_3seeds", "combine": ["crop384_all_seed42", "crop384_all_seed43", "crop384_all_seed44"]},
    ],
    "distill": [
        {**_ALL, "name": "crop384_all_seed42", "from_input": "oof_crop384_all.csv"},
        # Retrained with the same seeds (deterministic: seed 42 must reproduce the saved predictions),
        # this time keeping each fold's models; their OOF mean is the 3-seed ensemble.
        {**_ALL, "name": "teacher_ensemble", "seeds": [42, 43, 44], "save_checkpoints": True},
        # One model learning 0.5 x label + 0.5 x the fold's teacher-ensemble probability.
        {**_ALL, "name": "student_distilled", "seeds": [42], "teacher": "teacher_ensemble", "distill_alpha": 0.5},
    ],
}
EXPERIMENTS = PLANS[PLAN]
BASELINE = EXPERIMENTS[0]["name"]  # what every experiment in the plan is compared with

if RUN_MODE == "smoke":
    # Tiny subset, 2 folds, 2 epochs: checks every code path, results are meaningless.
    TRAIN.update(batch_size=8, frozen_epochs=1, max_epochs=2, patience=1)
    FOLDS = [0, 1]
    SMOKE_ROWS_PER_FOLD = 40

# %%
# ---- Imports and environment ---------------------------------------------------
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS

import copy
import json
import math
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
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
    sys.stdout.reconfigure(encoding="utf-8")  # the report prints "Δ"; Windows consoles default to cp1252
ON_KAGGLE = Path("/kaggle/input").exists()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEVICE == "cuda" and torch.cuda.get_device_capability()[0] >= 7  # fp16 only where it is fast
NUM_WORKERS = 4 if ON_KAGGLE else 0  # Windows can't fork workers

print(f"torch {torch.__version__} | device {DEVICE}"
      + (f" ({torch.cuda.get_device_name(0)})" if DEVICE == "cuda" else "")
      + f" | mixed precision {AMP} | run mode {RUN_MODE} | plan {PLAN} | seeds {SEEDS}")

# %%
# ---- Locate inputs -------------------------------------------------------------
WEIGHTS_NAME = "convnext_tiny-983f1562.pth"


def first(paths, what):
    paths = list(paths)
    if not paths:
        raise FileNotFoundError(f"{what} not found. See 'Setup on Kaggle' at the top.")
    return paths[0]


if ON_KAGGLE:
    INPUT_DIR, WORK_DIR = Path("/kaggle/input"), Path("/kaggle/working")
    MANIFEST_CSV = first(INPUT_DIR.rglob("manifest.csv"), "manifest.csv")
    FOLDS_CSV = first(INPUT_DIR.rglob("cv_folds.csv"), "cv_folds.csv")
    WEIGHTS_FILE = next(INPUT_DIR.rglob(WEIGHTS_NAME), None)
    PHOTOS = {p.name: p for p in INPUT_DIR.rglob("SSWI*.jpg")}
    SAVED_OOF = {p.name: p for p in INPUT_DIR.rglob("oof_*.csv")}
else:
    PROJECT_DIR = first((p for p in [Path.cwd(), *Path.cwd().parents]
                         if (p / "data" / "processed" / "manifest.csv").exists()), "project folder")
    WORK_DIR = PROJECT_DIR / "outputs" / "kaggle_local"
    MANIFEST_CSV = PROJECT_DIR / "data" / "processed" / "manifest.csv"
    FOLDS_CSV = PROJECT_DIR / "data" / "processed" / "cv_folds.csv"
    WEIGHTS_FILE = None  # torchvision's own cache is used
    photo_dir = PROJECT_DIR / "data" / "raw" / "Snapshot_WI-Oh_Deer_Photos" / "Deer"
    PHOTOS = {p.name: p for p in photo_dir.glob("SSWI*.jpg")}
    SAVED_OOF = {p.name: p for p in (PROJECT_DIR / "outputs" / "kaggle").glob("cv_*/oof_*.csv")}

def saved_file(exp):
    """File name of an experiment's saved OOF predictions (see "from_input")."""
    source = exp["from_input"]
    return source if isinstance(source, str) else f"oof_{exp['name']}.csv"


def is_trained(exp):
    return not exp.get("from_input") and "combine" not in exp


for exp in EXPERIMENTS:
    if exp.get("from_input"):
        assert saved_file(exp) in SAVED_OOF, f"{saved_file(exp)} not found in the input"

if WEIGHTS_FILE is not None:  # put the uploaded weights where torchvision looks
    hub_checkpoints = Path(torch.hub.get_dir()) / "checkpoints"
    hub_checkpoints.mkdir(parents=True, exist_ok=True)
    if not (hub_checkpoints / WEIGHTS_NAME).exists():
        shutil.copy(WEIGHTS_FILE, hub_checkpoints / WEIGHTS_NAME)

RESULTS_DIR = WORK_DIR / (f"cv_smoke_{PLAN}" if RUN_MODE == "smoke" else f"cv_{PLAN}")
CACHE_DIR = WORK_DIR / "cache"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
print(f"manifest: {MANIFEST_CSV}\nfolds: {FOLDS_CSV}\nphotos found: {len(PHOTOS)}\nresults: {RESULTS_DIR}")

# %%
# ---- Data: train + val with their CV fold (test stays locked) ------------------
manifest = pd.read_csv(MANIFEST_CSV)
cv_folds = pd.read_csv(FOLDS_CSV)
DATA = manifest.merge(cv_folds, on="filename", how="inner")
assert set(DATA["split"]) <= {"train", "val"}, "cv_folds.csv must not contain test images"
assert DATA["image_readable"].all()
missing = sorted(set(DATA["filename"]) - set(PHOTOS))
assert not missing, f"{len(missing)} photos missing, e.g. {missing[:3]}"
DATA["photo_path"] = DATA["filename"].map(lambda name: str(PHOTOS[name]))
DATA["season"] = pd.cut(DATA["month"], [0, 5, 9, 12], labels=["Jan-May", "Jun-Sep", "Oct-Dec"]).astype(str)
if RUN_MODE == "smoke":
    DATA = DATA.groupby("cv_fold").sample(n=SMOKE_ROWS_PER_FOLD, random_state=0)
DATA = DATA.reset_index(drop=True)
print(f"{len(DATA)} images in {DATA['cv_fold'].nunique()} folds | test: not loaded")

TASKS = {
    "age": {"column": "age_status", "positive": "YOUNG", "negative": "ADULT"},
    "antler": {"column": "antler_status", "positive": "ANTLERED", "negative": "ANTLERLESS"},
}


def targets(rows, task, mask_uncertain_antler):
    """1 = positive, 0 = negative, NaN = masked (not learned from, not scored)."""
    spec = TASKS[task]
    values = rows[spec["column"]]
    y = np.where(values == spec["positive"], 1.0, np.where(values == spec["negative"], 0.0, np.nan))
    if task == "antler" and mask_uncertain_antler:
        y[rows["antler_label_uncertain"].to_numpy()] = np.nan
    return y


def f1_score(y, p, threshold):
    pred = p >= threshold
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0


def task_scores(y, p, threshold):
    keep = ~np.isnan(y)
    y, p = y[keep], np.asarray(p)[keep]
    pred = p >= threshold
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    return {"n": int(keep.sum()), "positives": int(y.sum()), "f1": f1_score(y, p, threshold),
            "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0,
            "ap": float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
            "confusion": [[tn, fp], [fn, tp]]}


def all_scores(rows, probs, threshold):
    """Competition scoring: age and antlers with all labels; certain-only antlers for reference."""
    s = {"age": task_scores(targets(rows, "age", False), probs["age"], threshold),
         "antler_all": task_scores(targets(rows, "antler", False), probs["antler"], threshold),
         "antler_certain": task_scores(targets(rows, "antler", True), probs["antler"], threshold)}
    s["mean_f1"] = (s["age"]["f1"] + s["antler_all"]["f1"]) / 2
    return s

# %%
# ---- Crops: rendered once, cached as JPEG q95 (exactly as the frozen model saw them)
LETTERBOX_COLOR = (124, 116, 104)  # ImageNet mean colour: ~0 after normalisation
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def letterbox(image, size):
    scale = size / max(image.width, image.height)
    resized = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                           Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), LETTERBOX_COLOR)
    canvas.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2))
    return canvas


def render_crop(row, size, padding):
    """Box origin = top-left corner, fractions of the image (verified locally)."""
    image = Image.open(row.photo_path)
    width, height = image.size
    x1, y1 = row.bbox_origin_x, row.bbox_origin_y
    x2, y2 = x1 + row.bbox_width, y1 + row.bbox_height
    pad_x, pad_y = row.bbox_width * padding, row.bbox_height * padding
    x1, y1 = max(0.0, x1 - pad_x), max(0.0, y1 - pad_y)
    x2, y2 = min(1.0, x2 + pad_x), min(1.0, y2 + pad_y)
    longest = max((x2 - x1) * width, (y2 - y1) * height)  # decode at the smallest scale that keeps >= size px
    reduce = min(1.0, size / longest)
    image.draft("RGB", (math.ceil(width * reduce), math.ceil(height * reduce)))
    image = image.convert("RGB")
    w, h = image.size
    return letterbox(image.crop((round(x1 * w), round(y1 * h), round(x2 * w), round(y2 * h))), size)


def build_cache(exp, rows):
    folder = CACHE_DIR / f"crop_{exp['size']}_pad{round(exp['padding'] * 100):02d}"
    folder.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows.itertuples(index=False) if not (folder / r.filename).exists()]
    if todo:
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
            list(pool.map(lambda r: render_crop(r, exp["size"], exp["padding"]).save(folder / r.filename,
                                                                                     quality=95), todo))
        print(f"  cached {len(todo)} crops in {folder.name} ({time.perf_counter() - start:.0f}s)")
    return folder

# %%
# ---- Dataset, augmentation, model (the frozen model's recipe) ------------------
class DeerDataset(Dataset):
    def __init__(self, rows, folder, transform, mask_uncertain_antler, soft_targets=None):
        """soft_targets: optional (n, 2) array of probabilities to learn instead of the 0/1 labels (distillation)."""
        self.paths = [folder / name for name in rows["filename"]]
        hard = np.stack([targets(rows, t, mask_uncertain_antler) for t in TASKS], axis=1)
        self.targets = (hard if soft_targets is None else soft_targets).astype(np.float32)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(Image.open(self.paths[i]).convert("RGB")), torch.from_numpy(self.targets[i])


def build_transforms():
    normalize = [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    train = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1), fill=LETTERBOX_COLOR),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
        transforms.RandomGrayscale(p=0.1),
        *normalize,
    ])
    return train, transforms.Compose(normalize)


class DeerNet(nn.Module):
    """ConvNeXt-Tiny encoder + one logit per task (same keys as src/model.py's DeerClassifier)."""

    def __init__(self, positive_rates):
        super().__init__()
        backbone = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        self.encoder = nn.Sequential(backbone.features, backbone.avgpool,
                                     backbone.classifier[0], backbone.classifier[1])
        self.heads = nn.ModuleDict({task: nn.Linear(768, 1) for task in TASKS})
        for task, rate in positive_rates.items():  # start at the class prior
            nn.init.constant_(self.heads[task].bias, math.log(rate / (1 - rate)))

    def forward(self, images):
        features = self.encoder(images)
        return {task: head(features).squeeze(1) for task, head in self.heads.items()}

    def freeze_encoder(self, frozen):
        for p in self.encoder.parameters():
            p.requires_grad = not frozen

    def optimizer(self, stage):
        heads = list(self.heads.parameters())
        if stage == "frozen":
            groups = [{"params": heads, "lr": TRAIN["head_lr_frozen"]}]
        else:
            groups = [{"params": list(self.encoder.parameters()), "lr": TRAIN["encoder_lr"]},
                      {"params": heads, "lr": TRAIN["head_lr"]}]
        return torch.optim.AdamW(groups, weight_decay=TRAIN["weight_decay"])

# %%
# ---- Training one fold ---------------------------------------------------------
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


def masked_bce(logits, batch_targets):
    """Mean BCE per task over its unmasked labels, summed over tasks."""
    total, parts = 0.0, {}
    for j, task in enumerate(TASKS):
        t = batch_targets[:, j]
        keep = ~torch.isnan(t)
        if keep.any():
            losses = F.binary_cross_entropy_with_logits(logits[task][keep].float(), t[keep], reduction="none")
            total = total + losses.mean()
            parts[task] = (losses.sum().item(), int(keep.sum()))
        else:
            parts[task] = (0.0, 0)
    return total, parts


def make_scaler():
    try:
        return torch.amp.GradScaler("cuda", enabled=AMP)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=AMP)


def run_epoch(model, loader, optimizer=None, scaler=None):
    """Train (with an optimizer) or evaluate and return probabilities."""
    training = optimizer is not None
    model.train(training)
    sums = {t: [0.0, 0] for t in TASKS}
    probs = {t: [] for t in TASKS}
    with torch.set_grad_enabled(training):
        for images, batch_targets in loader:
            images = images.to(DEVICE, non_blocking=True).to(memory_format=torch.channels_last)
            batch_targets = batch_targets.to(DEVICE, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=AMP):
                logits = model(images)
            loss, parts = masked_bce(logits, batch_targets)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                for t in TASKS:
                    probs[t].append(torch.sigmoid(logits[t].float()).cpu())
            for t, (s, n) in parts.items():
                sums[t][0] += s; sums[t][1] += n
    losses = {t: s / max(n, 1) for t, (s, n) in sums.items()}
    return losses, (None if training else {t: torch.cat(p).numpy() for t, p in probs.items()})


def teacher_probs(teacher_name, fold, rows, folder, eval_tf, mask):
    """Mean probability of a teacher experiment's models for this fold (one per seed) on `rows`,
    as an (n, 2) array [age, antler]. The models must have been saved (save_checkpoints)."""
    teacher = next(e for e in EXPERIMENTS if e["name"] == teacher_name)
    loader = make_loader(DeerDataset(rows, folder, eval_tf, mask), shuffle=False, seed=0)
    members = []
    for seed in teacher.get("seeds", SEEDS):
        model = DeerNet({t: 0.5 for t in TASKS}).to(DEVICE).to(memory_format=torch.channels_last)
        path = RESULTS_DIR / f"{teacher_name}_s{seed}_f{fold}" / "best.pt"
        model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
        _, probs = run_epoch(model, loader)
        members.append(np.stack([probs[t] for t in TASKS], axis=1))
        del model
    return np.mean(members, axis=0)


def train_fold(exp, seed, fold):
    out = RESULTS_DIR / f"{exp['name']}_s{seed}_f{fold}"
    if (out / "metrics.json").exists():
        print(f"{out.name}: already done, skipping")
        return
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {out.name} ===")
    seed_everything(seed)

    train_rows = DATA[DATA["cv_fold"] != fold].reset_index(drop=True)
    held_rows = DATA[DATA["cv_fold"] == fold].reset_index(drop=True)
    copies = exp["oversample_young_oct_may"]
    if copies > 1:
        # Repeat the rare hard cases (young deer without spots) so the model sees them more
        # often; each repeat gets its own random augmentation. Held-out rows are untouched.
        hard = train_rows[(train_rows["age_status"] == "YOUNG") & ~train_rows["month"].between(6, 9)]
        train_rows = pd.concat([train_rows] + [hard] * (copies - 1), ignore_index=True)
        print(f"  oversampling: {len(hard)} young Oct-May x{copies} -> {len(train_rows)} training rows")
    folder = build_cache(exp, DATA)
    mask = exp["mask_uncertain_antler"]
    train_tf, eval_tf = build_transforms()
    soft = None
    if exp.get("teacher"):
        # Distillation: learn a mix of the label and the teacher ensemble's probability.
        # The teachers of this fold never saw the held-out fold, so nothing leaks into the score.
        teacher = teacher_probs(exp["teacher"], fold, train_rows, folder, eval_tf, mask)
        hard = np.stack([targets(train_rows, t, mask) for t in TASKS], axis=1)
        alpha = exp["distill_alpha"]
        soft = alpha * hard + (1 - alpha) * teacher
        print(f"  distillation: alpha {alpha}, mean |target - label| {np.nanmean(np.abs(soft - hard)):.3f}")
    train_loader = make_loader(DeerDataset(train_rows, folder, train_tf, mask, soft), shuffle=True, seed=seed)
    # Held-out losses are computed on all labels (competition scoring).
    held_loader = make_loader(DeerDataset(held_rows, folder, eval_tf, False), shuffle=False, seed=seed)

    rates = {t: float(np.nanmean(targets(train_rows, t, mask))) for t in TASKS}
    model = DeerNet(rates).to(DEVICE).to(memory_format=torch.channels_last)
    scaler = make_scaler()
    (out / "config.json").write_text(json.dumps({
        "experiment": exp, "seed": seed, "fold": fold, "train": TRAIN, "amp": AMP, "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
        "train_images": len(train_rows), "held_out_images": len(held_rows),
        "started": datetime.now().isoformat(timespec="seconds"),
    }, indent=2))

    history, best, best_state, since_best, stage = [], None, None, 0, None
    start = time.perf_counter()
    for epoch in range(1, TRAIN["max_epochs"] + 1):
        new_stage = "frozen" if epoch <= TRAIN["frozen_epochs"] else "finetune"
        if new_stage != stage:
            stage = new_stage
            model.freeze_encoder(stage == "frozen")
            optimizer = model.optimizer(stage)
        t0 = time.perf_counter()
        train_losses, _ = run_epoch(model, train_loader, optimizer, scaler)
        held_losses, probs = run_epoch(model, held_loader)
        s = all_scores(held_rows, probs, TRAIN["threshold"])
        row = {"epoch": epoch, "stage": stage, "train_loss": sum(train_losses.values()),
               "held_loss": sum(held_losses.values()), "age_f1": s["age"]["f1"],
               "antler_all_f1": s["antler_all"]["f1"], "mean_f1": s["mean_f1"],
               "epoch_seconds": round(time.perf_counter() - t0, 1)}
        history.append(row)
        improved = best is None or row["mean_f1"] > best[0]
        if improved:
            best, since_best = (row["mean_f1"], epoch), 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            best_probs = probs
        else:
            since_best += 1
        print(f"  epoch {epoch:2d} {stage:<8} train {row['train_loss']:.3f} held {row['held_loss']:.3f} "
              f"F1 age {row['age_f1']:.3f} antler {row['antler_all_f1']:.3f}{' *' if improved else ''} "
              f"{row['epoch_seconds']:.0f}s")
        if stage == "finetune" and since_best >= TRAIN["patience"]:
            break

    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    held_rows[["filename", "cv_fold", "grid_cell", "month", "season", "class_label", "age_status",
               "antler_status", "antler_label_uncertain"]].assign(
        prob_young=best_probs["age"], prob_antlered=best_probs["antler"]).to_csv(out / "oof.csv", index=False)
    if exp.get("save_checkpoints", SAVE_CHECKPOINTS):
        torch.save(best_state, out / "best.pt")
    final = all_scores(held_rows, best_probs, TRAIN["threshold"])
    (out / "metrics.json").write_text(json.dumps({
        "experiment": exp["name"], "seed": seed, "fold": fold, "best_epoch": best[1],
        "epochs_run": len(history), "train_minutes": round((time.perf_counter() - start) / 60, 2),
        "held_out": final,
    }, indent=2))
    print(f"  best epoch {best[1]}: F1 age {final['age']['f1']:.3f}, antler (all) {final['antler_all']['f1']:.3f}"
          f" | {(time.perf_counter() - start) / 60:.1f} min")
    del model, optimizer, train_loader, held_loader
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

# %%
# ---- Run: every experiment, seed and fold --------------------------------------
run_start = time.perf_counter()
for exp in EXPERIMENTS:
    if exp.get("from_input"):
        print(f"{exp['name']}: saved predictions reused ({SAVED_OOF[saved_file(exp)]})")
        continue
    if "combine" in exp:
        continue  # computed from the other experiments' predictions below
    for seed in exp.get("seeds", SEEDS):
        for fold in FOLDS:
            train_fold(exp, seed, fold)
print(f"\nAll runs done in {(time.perf_counter() - run_start) / 60:.1f} min")

# %%
# ---- Out-of-fold results and comparison with the baseline -----------------------
# The images that got an out-of-fold prediction (all of DATA when every fold is run).
SCORED = DATA[DATA["cv_fold"].isin(FOLDS)].reset_index(drop=True)


def mean_probs(frames):
    oof = frames[0].copy()
    for column in ["prob_young", "prob_antlered"]:
        oof[column] = np.mean([f[column].to_numpy() for f in frames], axis=0)
    return oof


def load_oof(exp, loaded):
    """OOF predictions of one experiment in SCORED's row order. `loaded`: those already loaded (for "combine")."""
    if exp.get("from_input"):
        saved = pd.read_csv(SAVED_OOF[saved_file(exp)]).set_index("filename")
        return saved.reindex(SCORED["filename"]).reset_index()  # NaN where a smoke subset differs
    if "combine" in exp:
        return mean_probs([loaded[name] for name in exp["combine"]])
    frames = []
    for seed in exp.get("seeds", SEEDS):
        parts = [pd.read_csv(RESULTS_DIR / f"{exp['name']}_s{seed}_f{fold}" / "oof.csv") for fold in FOLDS]
        frames.append(pd.concat(parts).set_index("filename").loc[SCORED["filename"]].reset_index())
    return mean_probs(frames)


def best_epochs(exp):
    if not is_trained(exp):
        return "(ensemble)" if "combine" in exp else "(reused)"
    paths = [RESULTS_DIR / f"{exp['name']}_s{sd}_f{f}" / "metrics.json"
             for sd in exp.get("seeds", SEEDS) for f in FOLDS]
    epochs = [json.loads(p.read_text())["best_epoch"] for p in paths]
    return f"{np.median(epochs):.0f} ({min(epochs)}–{max(epochs)})"


def age_detail(rows, oof):
    """What the age experiments target: young deer found outside Jun-Sep, and the false alarms it costs."""
    th = TRAIN["threshold"]
    y, p = targets(rows, "age", False), oof["prob_young"].to_numpy()
    off = ~rows["month"].between(6, 9).to_numpy()
    young_off, adult_off = off & (y == 1), off & (y == 0)
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    scores = [f1_score(y, p, t) for t in grid]  # optimistic (chosen on the same data), but equal for all
    return {"young Oct-May found": f"{int((p[young_off] >= th).sum())} / {int(young_off.sum())}",
            "adults Oct-May called young": f"{int((p[adult_off] >= th).sum())} / {int(adult_off.sum())}",
            "median p(young), young Oct-May": fmt(float(np.median(p[young_off]))),
            "age AP Oct-May": fmt(float(average_precision_score(y[off], p[off]))) if young_off.any() else "–",
            "age F1 Jun-Sep": fmt(f1_score(y[~off], p[~off], th)),
            "age F1 at best threshold": f"{fmt(max(scores))} (at {grid[int(np.argmax(scores))]:.2f})"}


def paired_bootstrap(rows, a, b, n_boot=2000, seed=0):
    """F1(a) - F1(b) per task and for the mean, 95% CI resampling whole grid cells."""
    th = TRAIN["threshold"]
    y_age, y_ant = targets(rows, "age", False), targets(rows, "antler", False)
    cells = rows["grid_cell"].to_numpy()
    groups = [np.flatnonzero(cells == c) for c in np.unique(cells)]
    rng = np.random.default_rng(seed)

    def deltas(idx):
        age = f1_score(y_age[idx], a["prob_young"].to_numpy()[idx], th) - \
            f1_score(y_age[idx], b["prob_young"].to_numpy()[idx], th)
        ant = f1_score(y_ant[idx], a["prob_antlered"].to_numpy()[idx], th) - \
            f1_score(y_ant[idx], b["prob_antlered"].to_numpy()[idx], th)
        return age, ant, (age + ant) / 2

    point = deltas(np.arange(len(rows)))
    draws = np.array([deltas(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
                      for _ in range(n_boot)])
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return {k: (point[i], lo[i], hi[i]) for i, k in enumerate(["age", "antler_all", "mean"])}


def subgroup_f1(rows, oof):
    """F1 per subgroup that each experiment targets (exploratory)."""
    th = TRAIN["threshold"]
    out = {}
    groups = {"season": rows["season"], "uncertain antler label": rows["antler_label_uncertain"].astype(str)}
    for gname, values in groups.items():
        for v in sorted(values.unique()):
            m = (values == v).to_numpy()
            out[f"{gname}={v}"] = {
                "images": int(m.sum()),
                "age_f1": f1_score(targets(rows, "age", False)[m], oof["prob_young"].to_numpy()[m], th),
                "antler_all_f1": f1_score(targets(rows, "antler", False)[m], oof["prob_antlered"].to_numpy()[m], th),
                "antler_recall": float((oof["prob_antlered"].to_numpy()[m] >= th)[
                    targets(rows, "antler", False)[m] == 1].mean()) if (targets(rows, "antler", False)[m] == 1).any()
                else float("nan"),
            }
    return out


def md(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def fmt(v, signed=False):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:+.3f}" if signed else f"{v:.3f}")


th = TRAIN["threshold"]
oofs = {}
for exp in EXPERIMENTS:  # in plan order, so "combine" finds its parts
    oofs[exp["name"]] = load_oof(exp, oofs)
report = [f"# CV results: {PLAN} plan ({RUN_MODE}, folds {FOLDS})", "",
          f"{len(SCORED)} out-of-fold predictions (train + val; test not loaded). F1 at threshold {th}, "
          "**scored on all labels** (as the judges will). `antler_certain` excludes the uncertain antler "
          "labels, for reference. Δ = experiment − baseline; 95% CI from a paired grid-cell bootstrap.", ""]

rows = []
for exp in EXPERIMENTS:
    name, oof = exp["name"], oofs[exp["name"]]
    s = all_scores(SCORED, {"age": oof["prob_young"].to_numpy(), "antler": oof["prob_antlered"].to_numpy()}, th)
    rows.append([name, fmt(s["mean_f1"]), fmt(s["age"]["f1"]), fmt(s["antler_all"]["f1"]),
                 fmt(s["antler_certain"]["f1"]), fmt(s["age"]["ap"]), fmt(s["antler_all"]["ap"]), best_epochs(exp)])
    oof.to_csv(RESULTS_DIR / f"oof_{name}.csv", index=False)
report += ["## Overall (out-of-fold)", "",
           md(["experiment", "mean F1", "age F1", "antler F1 (all)", "antler F1 (certain)", "age AP",
               "antler AP (all)", "best epoch: median (range)"], rows), ""]

if BASELINE in oofs and len(oofs) > 1:
    rows = []
    for name, oof in oofs.items():
        if name == BASELINE:
            continue
        d = paired_bootstrap(SCORED, oof, oofs[BASELINE])
        cells = []
        for k in ["mean", "age", "antler_all"]:
            point, lo, hi = d[k]
            cells.append(f"{point:+.3f} [{lo:+.3f}, {hi:+.3f}]{' ✱' if lo > 0 or hi < 0 else ''}")
        rows.append([name, *cells])
    report += [f"## Difference from `{BASELINE}` (✱ = CI excludes 0)", "",
               md(["experiment", "Δ mean F1", "Δ age F1", "Δ antler F1 (all)"], rows), ""]

sub = {name: subgroup_f1(SCORED, oof) for name, oof in oofs.items()}
keys = list(next(iter(sub.values())))
rows = [[k, sub[EXPERIMENTS[0]["name"]][k]["images"],
         *[f"{fmt(sub[n][k]['age_f1'])} / {fmt(sub[n][k]['antler_all_f1'])} / {fmt(sub[n][k]['antler_recall'])}"
           for n in oofs]] for k in keys]
report += ["## Subgroups: age F1 / antler F1 (all) / antler recall", "",
           md(["subgroup", "images", *oofs], rows), ""]

if PLAN == "distill" and RUN_MODE == "full":
    # Training is deterministic: the retrained seed-42 teacher must reproduce the saved seed-42 run.
    parts = [pd.read_csv(RESULTS_DIR / f"teacher_ensemble_s42_f{fold}" / "oof.csv") for fold in FOLDS]
    retrained = pd.concat(parts).set_index("filename").loc[SCORED["filename"]]
    saved = oofs["crop384_all_seed42"].set_index("filename")
    diff = max(np.abs(retrained[c].to_numpy() - saved[c].to_numpy()).max() for c in ["prob_young", "prob_antlered"])
    report += [f"Reproducibility: retrained seed-42 teacher vs saved seed-42 run, max |probability difference| "
               f"= {diff:.2e}.", ""]

detail = {name: age_detail(SCORED, oof) for name, oof in oofs.items()}
report += ["## Age outside Jun-Sep (threshold 0.5 unless stated)", "",
           md(["", *oofs], [[k, *(detail[n][k] for n in oofs)] for k in next(iter(detail.values()))]), ""]

(RESULTS_DIR / "summary.md").write_text("\n".join(report), encoding="utf-8")
print("\n".join(report))

# %%
# ---- Package results for download (checkpoints excluded) -----------------------
package = WORK_DIR / f"ohdeer_{RESULTS_DIR.name}"
if package.exists():
    shutil.rmtree(package)
shutil.copytree(RESULTS_DIR, package, ignore=shutil.ignore_patterns("*.pt"))
archive = shutil.make_archive(str(package), "zip", package)
shutil.rmtree(package)
print(f"Download: {archive}")
