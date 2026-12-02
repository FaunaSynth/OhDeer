"""Finding the deer: MegaDetector V6 (RT-DETR, Apache-2.0 weights) run with ONNX Runtime.

The model was exported once from PyTorch-Wildlife (src/export_detector.py), so
the tool needs neither PyTorch-Wildlife nor its AGPL dependencies. It detects
animals, people and vehicles; the photos here contain deer, so "animal" = deer.

Input: the photo stretched to 640 x 640, RGB scaled to 0..1 (as in PyTorch-Wildlife).
Output per photo: detections sorted by score, boxes as fractions of the photo,
in the same convention as the dataset: (x, y, width, height), (x, y) = top-left.
"""

import sys

import numpy as np
from PIL import Image

SIZE = 640
CLASSES = {0: "animal", 1: "person", 2: "vehicle"}


def to_input(image):
    """Decoded RGB image -> CHW float32 array, stretched to 640 x 640."""
    array = np.asarray(image.resize((SIZE, SIZE), Image.BILINEAR), dtype=np.float32) / 255
    return array.transpose(2, 0, 1)


def load(photo_path):
    """Decode a photo once for detection. Returns ((CHW array, (width, height)), full image or None).
    The JPEG is decoded at reduced scale when that keeps >= 640 px (only photos >= 1280 px on both sides);
    otherwise it is decoded in full, and that full image is returned for the crops to reuse."""
    from .crop import draft_scale

    image = Image.open(photo_path)
    width, height = image.size  # true size (draft may reduce the decoded one)
    if draft_scale(width, height, (SIZE, SIZE)) == 1:
        full = image.convert("RGB")
        return (to_input(full), (width, height)), full
    image.draft("RGB", (SIZE, SIZE))
    return (to_input(image.convert("RGB")), (width, height)), None


def prepare(photo_path):
    """Photo -> (CHW float32 array, (width, height))."""
    return load(photo_path)[0]


class Detector:
    def __init__(self, model_path, device):
        if device == "cuda":
            # onnxruntime-gpu uses the CUDA / cuDNN libraries that ship with PyTorch;
            # importing torch first loads them into the process.
            import torch  # noqa: F401
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise ImportError("the deer detector needs ONNX Runtime: pip install \"ohdeer[gpu]\" "
                              "(NVIDIA GPU) or \"ohdeer[cpu]\"; or pass --boxes") from error
        if device == "cuda" and hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()  # finds CUDA / cuDNN in the nvidia-* pip packages (ONNX Runtime >= 1.21)
            except Exception:  # noqa: BLE001 - the session below falls back to the CPU and warns
                pass
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        if device == "cuda" and "CUDAExecutionProvider" not in self.session.get_providers():
            print("warning: the detector runs on the CPU: onnxruntime-gpu found no usable CUDA "
                  "(it needs the same CUDA major version as PyTorch, and an NVIDIA GPU it supports)",
                  file=sys.stderr)

    def detect(self, prepared, min_score=0.1):
        """prepared: list of prepare() results -> list (per photo) of detections, best first:
        {"label": "animal", "score": 0.97, "box": (x, y, width, height)} with fractions of the photo."""
        images = np.stack([p[0] for p in prepared])
        sizes = np.array([p[1] for p in prepared], dtype=np.int64)
        labels, boxes, scores = self.session.run(None, {"images": images, "orig_target_sizes": sizes})
        results = []
        for lab, box, score, (w, h) in zip(labels, boxes, scores, sizes):
            keep = np.flatnonzero(score >= min_score)
            keep = keep[np.argsort(-score[keep])]
            results.append([
                {"label": CLASSES.get(int(lab[k]), str(lab[k])), "score": float(score[k]),
                 "box": (max(0.0, box[k][0] / w), max(0.0, box[k][1] / h),
                         (min(float(w), box[k][2]) - max(0.0, box[k][0])) / w,
                         (min(float(h), box[k][3]) - max(0.0, box[k][1])) / h)}
                for k in keep])
        return results
