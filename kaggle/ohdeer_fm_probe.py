# %% [markdown]
# # Oh Deer · Do foundation models see winter age?
#
# After their spots fade (from about October), young deer look like does: our
# classifier finds 1–2% of them, and a person shown the same crops scored 19 / 40
# (chance). Can large pretrained models do better? Research only: nothing here
# ships in the tool (too slow for the speed / efficiency criteria).
#
# | Probe | Model (licence) | How |
# |---|---|---|
# | zero-shot | SigLIP 2 so400m (Apache-2.0) | image vs the texts "young fawn" / "adult doe" |
# | small classifier on features | SigLIP 2 and DINOv2-base (Apache-2.0) | logistic regression on image features, competition CV folds (grouped by grid cell) |
# | ask a vision-language model | Qwen2.5-VL-7B-Instruct (Apache-2.0) | "young or adult?": probability from the answer's first word, on the **crop** and on the **whole photo** (context: other deer, scene) |
#
# Photos: October–May, antlerless (young vs does), train + val only (test
# locked). Feature probes use all of them; the VLM a subset (all young + 3×
# as many does) plus the 40 blind-test crops. Our CV ensemble's out-of-fold
# probabilities are scored on exactly the same photos.
#
# ## Setup on Kaggle
# 1. **Add data:** competition `snapshot-wi-oh-deer`; dataset `oh-deer-support` (new version with
#    `oof_ensemble_3seeds.csv` and `blind40.csv` added).
# 2. **Settings:** Accelerator **GPU T4 x2**; **Internet on** (the models download from Hugging Face).
# 3. **Save Version → Save & Run All** (~45–60 min).

# %%
import os

RUN_MODE = os.environ.get("OH_DEER_RUN_MODE", "full")  # "smoke" or "full"
MODELS = {
    "siglip": "google/siglip2-so400m-patch14-384",
    "dino": "facebook/dinov2-base",
    "vlm": "Qwen/Qwen2.5-VL-7B-Instruct",
}
VLM_DOES_PER_YOUNG = 3
PROMPT = ("This trail-camera photo shows a white-tailed deer{where}. Is it a young deer (born this year, "
          "a fawn) or an adult? Answer with one word: young or adult.")
SIGLIP_TEXTS = ["a trail camera photo of a young white-tailed deer fawn",
                "a trail camera photo of an adult female white-tailed deer, a doe"]
if RUN_MODE == "smoke":
    MODELS = {"siglip": "google/siglip2-base-patch16-224", "dino": "facebook/dinov2-small",
              "vlm": "HuggingFaceTB/SmolVLM-256M-Instruct"}
    SMOKE = {"young": 12, "does": 24}

# %%
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoModelForImageTextToText, AutoProcessor

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
ON_KAGGLE = Path("/kaggle/input").exists()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
print(f"torch {torch.__version__} | {DEVICE} x{torch.cuda.device_count()} | run mode {RUN_MODE}")

if ON_KAGGLE:
    INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
    find = lambda name: next(INPUT.rglob(name))  # noqa: E731
    MANIFEST, FOLDS, OOF, BLIND = (find(n) for n in
                                   ["manifest.csv", "cv_folds.csv", "oof_ensemble_3seeds.csv", "blind40.csv"])
    PHOTOS = {p.name: p for p in INPUT.rglob("SSWI*.jpg")}
else:
    ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data" / "processed").exists())
    WORK = ROOT / "outputs" / "kaggle_local"
    MANIFEST, FOLDS = ROOT / "data/processed/manifest.csv", ROOT / "data/processed/cv_folds.csv"
    OOF = ROOT / "outputs/kaggle/cv_ensemble/oof_ensemble_3seeds.csv"
    BLIND = ROOT / "kaggle/oh-deer-support/blind40.csv"
    PHOTOS = {p.name: p for p in (ROOT / "data/raw/Snapshot_WI-Oh_Deer_Photos/Deer").glob("SSWI*.jpg")}
OUT = WORK / ("fm_probe_smoke" if RUN_MODE == "smoke" else "fm_probe")
OUT.mkdir(parents=True, exist_ok=True)


def load(model_class, name, **kwargs):
    """Model in half precision, spread over the available GPUs (dtype keyword differs across transformers versions)."""
    extra = {"device_map": "auto"} if DEVICE == "cuda" else {}
    try:
        return model_class.from_pretrained(name, dtype=DTYPE, **extra, **kwargs).eval()
    except TypeError:
        return model_class.from_pretrained(name, torch_dtype=DTYPE, **extra, **kwargs).eval()

# %%
# ---- Photos: October-May, antlerless, train + val -------------------------------------
m = pd.read_csv(MANIFEST).merge(pd.read_csv(FOLDS), on="filename")
m = m.merge(pd.read_csv(OOF)[["filename", "prob_young"]].rename(columns={"prob_young": "ours"}), on="filename")
W = m[~m["month"].between(6, 9) & m["class_label"].isin(["antlerless_young", "antlerless_adult"])].copy()
W["young"] = (W["class_label"] == "antlerless_young").astype(int)
blind = pd.read_csv(BLIND)
if RUN_MODE == "smoke":
    W = pd.concat([W[W.young == 1].sample(SMOKE["young"], random_state=0),
                   W[W.young == 0].sample(SMOKE["does"], random_state=0),
                   W[W.filename.isin(blind.filename)]]).drop_duplicates("filename")
W = W.reset_index(drop=True)
young = W[W.young == 1]
vlm_set = set(young.filename) | set(W[W.young == 0].sample(min(len(W) - len(young), VLM_DOES_PER_YOUNG * len(young)),
                                                            random_state=0).filename) | set(blind.filename)
W["in_vlm"] = W["filename"].isin(vlm_set)
W["in_blind"] = W["filename"].isin(blind.filename)
print(f"winter antlerless photos: {len(W)} ({W.young.sum()} young) | VLM subset {W.in_vlm.sum()} | "
      f"blind test {W.in_blind.sum()}")


def crop(row, size=384, padding=0.15):
    image = Image.open(PHOTOS[row.filename]).convert("RGB")
    w, h = image.size
    x1, y1 = row.bbox_origin_x - row.bbox_width * padding, row.bbox_origin_y - row.bbox_height * padding
    x2 = row.bbox_origin_x + row.bbox_width * (1 + padding)
    y2 = row.bbox_origin_y + row.bbox_height * (1 + padding)
    box = (max(0, x1) * w, max(0, y1) * h, min(1, x2) * w, min(1, y2) * h)
    c = image.crop(tuple(round(v) for v in box))
    scale = size / max(c.size)
    return c.resize((max(1, round(c.width * scale)), max(1, round(c.height * scale))), Image.LANCZOS)


def full_photo(row, longest=896):
    image = Image.open(PHOTOS[row.filename]).convert("RGB")
    scale = longest / max(image.size)
    return image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)

# %%
# ---- SigLIP 2: zero-shot and image features; DINOv2: image features ------------------------
@torch.no_grad()
def image_features(model, processor, rows, method=None, batch=32):
    feats = []
    for i in range(0, len(rows), batch):
        images = [crop(r) for r in rows.iloc[i:i + batch].itertuples()]
        inputs = processor(images=images, return_tensors="pt").to(model.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(DTYPE)
        out = getattr(model, method)(**inputs) if method else model(**inputs).pooler_output
        out = out.pooler_output if hasattr(out, "pooler_output") else out  # some versions return an output object
        feats.append(out.float().cpu())
    return torch.cat(feats).numpy()


start = time.perf_counter()
siglip, siglip_proc = load(AutoModel, MODELS["siglip"]), AutoProcessor.from_pretrained(MODELS["siglip"])
F_siglip = image_features(siglip, siglip_proc, W, method="get_image_features")
with torch.no_grad():
    text = siglip_proc(text=SIGLIP_TEXTS, padding="max_length", max_length=64, return_tensors="pt").to(siglip.device)
    T = siglip.get_text_features(**text)
    T = (T.pooler_output if hasattr(T, "pooler_output") else T).float().cpu().numpy()
img = F_siglip / np.linalg.norm(F_siglip, axis=1, keepdims=True)
T = T / np.linalg.norm(T, axis=1, keepdims=True)
sims = img @ T.T
W["siglip_zero_shot"] = 1 / (1 + np.exp(-(sims[:, 0] - sims[:, 1]) * 100))
del siglip
dino, dino_proc = load(AutoModel, MODELS["dino"]), AutoProcessor.from_pretrained(MODELS["dino"])
F_dino = image_features(dino, dino_proc, W)
del dino
torch.cuda.empty_cache()
print(f"features: {(time.perf_counter() - start) / 60:.1f} min")


def cv_probe(features):
    """Logistic regression on image features, out-of-fold with the competition folds (grouped by grid cell)."""
    p = np.zeros(len(W))
    for fold in sorted(W["cv_fold"].unique()):
        train, test = (W["cv_fold"] != fold).to_numpy(), (W["cv_fold"] == fold).to_numpy()
        if W.loc[train, "young"].nunique() < 2:
            continue
        scaler = StandardScaler().fit(features[train])
        clf = LogisticRegression(class_weight="balanced", C=0.1, max_iter=3000)
        clf.fit(scaler.transform(features[train]), W.loc[train, "young"])
        p[test] = clf.predict_proba(scaler.transform(features[test]))[:, 1]
    return p


W["siglip_probe"] = cv_probe(F_siglip)
W["dino_probe"] = cv_probe(F_dino)

# %%
# ---- Vision-language model: ask "young or adult?" -------------------------------------------
vlm_kwargs = {"min_pixels": 128 * 28 * 28, "max_pixels": 640 * 28 * 28} if "Qwen" in MODELS["vlm"] else {}
vlm_proc = AutoProcessor.from_pretrained(MODELS["vlm"], **vlm_kwargs)
vlm = load(AutoModelForImageTextToText, MODELS["vlm"])
tok = vlm_proc.tokenizer
answer_ids = {word: sorted({tok.encode(v, add_special_tokens=False)[0] for v in (word, word.capitalize(),
                                                                                  " " + word)})
              for word in ("young", "adult")}
print("answer token ids:", answer_ids)


@torch.no_grad()
def ask(image, where):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(where=where)}]}]
    text = vlm_proc.apply_chat_template(messages, add_generation_prompt=True)
    inputs = vlm_proc(text=[text], images=[image], return_tensors="pt").to(vlm.device)
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(DTYPE)
    logits = vlm(**inputs).logits[0, -1].float()
    score = {w: torch.logsumexp(logits[ids], dim=0) for w, ids in answer_ids.items()}
    return float(torch.sigmoid(score["young"] - score["adult"]))


start = time.perf_counter()
sub = W[W["in_vlm"]]
W["vlm_crop"], W["vlm_photo"] = np.nan, np.nan
for n, row in enumerate(sub.itertuples()):
    W.loc[row.Index, "vlm_crop"] = ask(crop(row), " (cropped close around the deer)")
    W.loc[row.Index, "vlm_photo"] = ask(full_photo(row), " (the whole camera frame; judge the deer, use any other deer for size)")
    if n % 100 == 0:
        print(f"  VLM {n}/{len(sub)} ({(time.perf_counter() - start) / 60:.1f} min)")
print(f"VLM: {(time.perf_counter() - start) / 60:.1f} min")
W.to_csv(OUT / "scores.csv", index=False)

# %%
# ---- Results ----------------------------------------------------------------------------------
def score(rows, column):
    y, p = rows["young"].to_numpy(), rows[column].to_numpy()
    if y.sum() == 0 or y.sum() == len(y) or np.isnan(p).any():
        return "–", "–"
    return f"{average_precision_score(y, p):.3f}", f"{roc_auc_score(y, p):.3f}"


def blind_correct(column):
    """Blind-test style: call the 20 highest-scoring of the 40 'young' (half are young), count correct answers."""
    b = W[W["in_blind"]]
    if b[column].isna().any() or len(b) < 2:
        return "–"
    called = b[column].rank(ascending=False, method="first") <= b["young"].sum()
    return f"{int((called == (b['young'] == 1)).sum())} / {len(b)}"


rows = [("our CV ensemble (trained image classifier)", "ours"), ("SigLIP 2 zero-shot", "siglip_zero_shot"),
        ("SigLIP 2 features + logistic regression", "siglip_probe"), ("DINOv2 features + logistic regression",
                                                                      "dino_probe"),
        (f"{MODELS['vlm'].split('/')[-1]}, crop", "vlm_crop"),
        (f"{MODELS['vlm'].split('/')[-1]}, whole photo", "vlm_photo")]
vlm_rows = W[W["in_vlm"]]
lines = [f"# Do foundation models see winter age? ({RUN_MODE})", "",
         f"October–May antlerless deer, train + val: {len(W)} photos, {W.young.sum()} young "
         f"(random AP {W.young.mean():.3f}). VLM subset: {len(vlm_rows)} photos, {vlm_rows.young.sum()} young "
         f"(random AP {vlm_rows.young.mean():.3f}). Blind test: the 40 crops a person scored 19 / 40 on.", "",
         "| method | AP (all) | AUC (all) | AP (VLM subset) | AUC (VLM subset) | blind test |",
         "|---|---|---|---|---|---|"]
for label, column in rows:
    all_ap, all_auc = score(W, column) if not W[column].isna().any() else ("–", "–")
    sub_ap, sub_auc = score(vlm_rows, column)
    lines.append(f"| {label} | {all_ap} | {all_auc} | {sub_ap} | {sub_auc} | {blind_correct(column)} |")
lines += ["", "AUC 0.5 = random; blind test: 20 / 40 expected by chance."]
(OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
