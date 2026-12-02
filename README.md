# ohdeer

**Deer age and antler predictions for trail-camera photos.** Point it at a
folder of photos and get one CSV row per photo: whether a deer is in it, its
age class (adult / young) and antlers (antlered / antlerless) with
probabilities, a "needs review" flag, and the camera's metadata (date, time,
season, temperature, camera serial, burst position).

```
ohdeer predict D:\cameras\october --out results.csv
```

Built for the Snapshot Wisconsin "Oh Deer" challenge (UW–Madison ML+X, 2026)
on 4,880 volunteer-labelled photos from the Wisconsin DNR's
[Snapshot Wisconsin](https://dnr.wisconsin.gov/topic/research/projects/snapshot) project.

---

## Install

Python 3.10 or newer.

```
pip install "ohdeer[gpu] @ git+https://github.com/FaunaSynth/OhDeer.git"    # NVIDIA GPU
pip install "ohdeer[cpu] @ git+https://github.com/FaunaSynth/OhDeer.git"    # no GPU
ohdeer weights --download                           # ~240 MB, once
```

- **GPU:** the standard current stack: PyTorch with CUDA 13 (the default
  `pip install torch torchvision` on Linux) and `onnxruntime-gpu` 1.23 or newer, which
  uses the same CUDA libraries. GPUs older than CUDA 13 supports (GTX 10-series and
  earlier) need the CUDA 12 builds instead: `pip install torch torchvision --index-url
  https://download.pytorch.org/whl/cu126` and `pip install "onnxruntime-gpu<1.23"`.
- **Weights** go to `~/.cache/ohdeer/weights` (or `$OHDEER_WEIGHTS_DIR`). Every
  file is checked against its SHA-256 before use; `ohdeer weights` shows their status.
- From a clone of this repository: `pip install -e ".[gpu,dev]"`.

## Use

| Task | Command |
|---|---|
| Raw photos (the tool finds the deer) | `ohdeer predict photos/ --out results.csv` |
| Photos with known deer boxes (e.g. MegaDetector output) | `ohdeer predict photos/ --boxes boxes.csv` |
| Faster: one classifier instead of three | `ohdeer predict photos/ --fast` |
| No GPU | `ohdeer predict photos/ --device cpu` |
| Include subfolders | `ohdeer predict photos/ --recursive` |
| Own thresholds or settings | `ohdeer predict photos/ --config my_config.json` (copy of `ohdeer/config.json`) |

A boxes CSV needs the columns `filename, bbox_origin_x, bbox_origin_y,
bbox_width, bbox_height` (top-left corner and size, as fractions of the photo);
the competition's data CSV works as it is. One broken or unreadable photo is
reported in its row and never stops a run.

## Output columns

| Column | Meaning |
|---|---|
| `filename` | photo name |
| `status` | `ok`; `no_deer` (no deer found); `no_box` (`--boxes` has no row for it); `unreadable: …` (broken file) |
| `n_deer` | number of deer found (detection score ≥ 0.5) |
| `deer_score` | detector confidence for the most confident deer |
| `box_source`, `bbox_x`, `bbox_y`, `bbox_width`, `bbox_height` | the classified deer's box (`detector` or `given`), fractions of the photo |
| `prob_young`, `age` | probability of a young deer (offspring of the year), and `YOUNG` / `ADULT` (threshold 0.50) |
| `prob_antlered`, `antlers` | probability of antlers, and `ANTLERED` / `ANTLERLESS` (threshold 0.48) |
| `class` | `young`, `antlered_adult` or `antlerless_adult` (the volunteers' classes) |
| `needs_review` | `True` if either probability is within 0.15 of its threshold: worth a human look |
| `age_reliable` | `False` for antlerless deer from October to May (or without a date): young deer have lost their spots and look like does, so `ADULT` may be a yearling. On validation photos, 23 of the 25 young deer among the `False` photos were missed (vs 15 of 111 among the `True` photos); antlered deer are always `True` |
| `quality` | `ok`, `overexposed` (very bright deer: mostly the infrared flash on a deer close to the camera, or sunlit snow), `blurred` (little detail: motion, fog, or a small, distant deer), or both. On held-out test photos the model was wrong on 26.8% of flagged photos vs 13.5% of the others; 10% of photos are flagged. Worth a look, or leaving out of counts |
| `brightness`, `sharpness` | the measures behind `quality`, for the classified deer (0–255 mean grey; variance of the Laplacian) |
| `n_young`, `n_antlered_adult`, `n_antlerless_adult`, `young_present` | every detected deer classified and counted (the main columns describe the most confident deer) |
| `datetime`, `month`, `hour`, `season` | when the photo was taken (camera clock) |
| `temperature_f`, `temperature_c` | temperature recorded by the camera |
| `camera_serial`, `burst_position`, `burst_size` | camera ID and position in its burst (e.g. 2 of 3) |
| `light` | `day` (colour photo) or `night` (infrared photo, grey), for every readable photo: activity patterns without trusting the camera clock. Agrees with the camera hour: 11 of 964 photos taken 10–15 h are `night`, 3 of 1,134 taken 22–3 h are `day` |
| `model_version` | which models produced the row |

Metadata is filled for every readable photo, with or without a deer; fields a
camera doesn't record stay empty.

## Visit and camera summaries

Next to `results.csv`, every run writes two summaries:

**`results_events.csv`: one row per visit.** Photos from the same camera taken
at most 60 seconds apart form one visit (cameras take bursts, and a deer often
stays for several). Per visit: start and end time, number of photos, the largest
number of deer, young, bucks and does seen in any one photo, `young_present`.
This is how Snapshot Wisconsin volunteers count: per event, all deer together.

**`results_cameras.csv`: one row per camera, plus `ALL`.** Visits, deer visits per
day, totals of young, bucks and does, the buck:doe ratio, and the **fawn:doe
ratio per season**:

- **June–September:** the model finds 80–92% of young deer on held-out photos
  and sometimes calls a fawn a doe, so the ratio is **likely somewhat low**. On the
  held-out test split's June–September photos: true 1.22, tool 1.09.
- **October–May: "not estimable".** The model finds only 1–2% of young deer then
  (they look like does). Compute fawn:doe ratios from June–September photos.
- **No correction is applied, on purpose.** We tested a statistical correction for
  the missed fawns (Rogan–Gladen, using the error rates measured in
  cross-validation). On the test split it made the ratio worse (1.70 vs the true
  1.22): it assumed the model finds 81% of young deer, but models trained on
  more data found 92%. Such a correction needs error rates measured for the exact
  model and photo set, which a user does not have.

## How accurate is it?

Measured with 5-fold cross-validation grouped by DNR grid cell (no camera site
appears in both training and evaluation), on 4,163 labelled photos, scored on
the labels as given:

| | Age F1 (young) | Antler F1 (antlered) |
|---|---|---|
| ensemble of 3 (default) | 0.799 | 0.835 |
| one model (`--fast`) | 0.779* | 0.816 |

*before the seasonal age threshold below.

**Seasonal age threshold.** From October to May, young deer have lost their spots
and the model's "young" answers for antlerless deer were mostly wrong (15 of 18
in cross-validation). There, `YOUNG` needs a probability of 0.90 instead of 0.50.
Chosen with cross-validation (age F1 0.790 → 0.799), then checked once on the
held-out split (0.780 → 0.810, no young deer lost, false alarms 14 → 5).

The shipped models use this recipe, trained on all 4,879 labelled photos. As a
final check, the same recipe trained without the 716-photo held-out test split
scored on it:

| Held-out test split (716 photos) | Age F1 | Antler F1 | Mean |
|---|---|---|---|
| one model | 0.784 [0.658, 0.883] | 0.840 [0.794, 0.876] | 0.812 [0.742, 0.869] |
| ensemble of 3 | 0.810 [0.674, 0.919] | 0.853 [0.813, 0.884] | 0.832 [0.753, 0.892] |

95% ranges from resampling whole grid cells. Working from raw photos instead of
the dataset's boxes changed F1 by −0.002 (validation split).

**Known limitations**
- **Young deer outside June–September are rarely recognised** (age F1 below 0.1):
  once their spots fade, yearlings look like small adults; the `age_reliable`
  column marks these photos. A person shown the same crops scored at chance (19 /
  40), and size relative to other deer at the camera did not help either
  (`reports/competition/winter_age_findings.md`).
- **Infrared (night) photos** are harder for age (spots are faint).
- 119 of the 1,464 `ANTLERED` labels (8%) are January–May photos without
  visible antlers (most likely bucks after shedding); antlers that are not
  visible cannot be detected.
- The labels describe a 3-photo burst; in a photo with several deer, the
  classified deer may not be the one the label refers to.

## How fast?

**Standard setup: Kaggle, NVIDIA T4 (16 GB), 4 CPU cores**, PyTorch 2.11 + CUDA 13,
ONNX Runtime 1.32, clean install from source (`kaggle/ohdeer_benchmark.ipynb`):

| Run | Photos | Total time | Photos / second |
|---|---|---|---|
| raw photos, ensemble (default) | 1,000 | 72 s | **14.0** (17.7 after start-up) |
| raw photos, `--fast` | 1,000 | 48 s | **20.9** (24.2) |
| given boxes (`--boxes`), ensemble | 1,000 | 32 s | **31.1** (38.0) |
| CPU only, raw photos, ensemble | 100 | 118 s | 0.85 |
| CPU only, raw photos, `--fast` | 100 | 64 s | 1.6 |

Total time is what a user waits: starting Python, loading the models, reading the
JPEGs, detection, cropping, classification, metadata and summaries. Start-up takes
about 15 s; the number in brackets is the speed after it. Without `--boxes`, about
half the time goes to the deer detector.

**Older hardware:** GTX 1050 Ti (4 GB, 2016; CUDA 12 builds), 717 photos: ensemble
3.8 photos/s, `--fast` 6.9, peak GPU memory 1.0 GB. CPU only, Intel i5-3470 (4 cores,
2012), 50 photos: 0.40 / 0.54.

How it is kept fast without changing results (each change checked to leave all
717 validation decisions identical):
- each photo is decoded once, for both the detector and the crops;
- the next batch is read on CPU threads while the GPU works on the current one;
- models are built without computing throw-away random weights (loading 9 s → 2 s);
- weights are stored in 16 bits (classifiers 111 → 53 MB each);
- half precision is used only on GPUs that are fast at it (T4, RTX and newer);
  GTX 10-series cards compute in full precision, which is faster there.

## How it works

```
photo ─► EXIF metadata
      └► deer detector (MegaDetector V6, RT-DETR, ONNX Runtime) ─► most confident deer
         └► crop + 15% padding, 384 px, letterboxed
            └► ConvNeXt-Tiny ×3 (age head + antler head), probabilities averaged
               └► thresholds, review flag ─► CSV row
```

| Module | Job |
|---|---|
| `ohdeer/cli.py` | the `ohdeer` command |
| `ohdeer/pipeline.py` | runs the steps per batch of photos; defines the output columns |
| `ohdeer/detect.py` | deer detector |
| `ohdeer/crop.py` | the classifier's input, exactly as in training |
| `ohdeer/classify.py` | the classifier ensemble |
| `ohdeer/exif.py` | camera metadata |
| `ohdeer/quality.py` | day / night and the image-quality flag |
| `ohdeer/summaries.py` | visits and per-camera summaries (deer per day, buck:doe, fawn:doe) |
| `ohdeer/weights.py` | finding, downloading and verifying weights |
| `ohdeer/config.json` | every threshold and setting |

**Adding a prediction:** write a function that takes the photo (or its crop) and
returns a dict of new columns, call it in `pipeline.describe` (per photo) or
`pipeline.crop_and_measure` (per deer), and add the column names to `FIELDS`.
`ohdeer/quality.py` is a worked example.

## Repository layout

| Folder | Contents |
|---|---|
| `ohdeer/` | the tool (the only part `pip install` installs) |
| `tests/` | tests of the tool: synthetic photos and stand-in models, no data or weights needed |
| `kaggle/` | training and evaluation notebooks, run on Kaggle GPUs: grouped cross-validation (`ohdeer_cv`), training the shipped models and the one-time held-out check (`ohdeer_final`), the foundation-model probe (`ohdeer_fm_probe`), the speed benchmark (`ohdeer_benchmark`). The `.py` file is the source; `build_notebook.py` turns it into the `.ipynb` |
| `src/` | data preparation (manifest, grouped splits and CV folds), detector export and check, and the studies behind the decisions: error analysis, winter age (size and blind tests), image-quality flags, benchmark, figures |
| `reports/competition/` | the findings, with the numbers behind the decisions in this README |
| `reports/kaggle_runs/` | the summaries the Kaggle notebooks wrote (CV, final check, foundation models, T4 benchmark) |
| `data/` | empty: where to put the competition data to rerun the research code (`data/README.md`) |

## Development

```
pip install -e ".[gpu,dev]"
pytest
```

The tests use synthetic photos and stand-in models, so they need neither the
competition data nor the weights.

## Licences

- Code: MIT (see `LICENSE`).
- Deer detector: MegaDetector V6 `MDV6-apa-rtdetr-c` by Microsoft AI for Good,
  Apache-2.0 weights, run from an ONNX export; no AGPL code is used.
- Classifier: ConvNeXt-Tiny (torchvision, ImageNet weights, BSD-3-Clause),
  fine-tuned on Snapshot Wisconsin photos.

Photos and labels: Snapshot Wisconsin, Wisconsin Department of Natural Resources, and its volunteers.
