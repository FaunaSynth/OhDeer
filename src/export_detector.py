"""Export MegaDetector V6 (Apache-2.0 RT-DETR variant) to ONNX, once.

Run in the throwaway export environment, not the main one:

    .venv-export\\Scripts\\python.exe src\\export_detector.py

Why: the PytorchWildlife package that runs MegaDetector depends on AGPL code
(ultralytics, yolov5). The Apache-licensed RT-DETR weights themselves don't
need it. Exported to ONNX, the detector runs in ohdeer with onnxruntime (MIT)
alone: no PyTorch-Wildlife, no AGPL code in the tool.

The exported graph includes RT-DETR's post-processor (no NMS needed):
    inputs  images            float32 (N, 3, 640, 640), RGB 0..1, photo resized (stretched) to 640x640
            orig_target_sizes int64   (N, 2) = (width, height) of the original photo
    outputs labels (N, 300) int64 (0 animal, 1 person, 2 vehicle), boxes (N, 300, 4) float32
            x1 y1 x2 y2 in original-photo pixels, scores (N, 300) float32

Writes outputs/detector/MDV6-apa-rtdetr-c.onnx and checks it against PyTorch on a few photos.
"""

import warnings
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

warnings.filterwarnings("ignore")
from PytorchWildlife.models import detection as pw  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUT = PROJECT_DIR / "outputs" / "detector" / "MDV6-apa-rtdetr-c.onnx"
PHOTOS = PROJECT_DIR / "data" / "raw" / "Snapshot_WI-Oh_Deer_Photos" / "Deer"
CHECK = ["SSWI000000007580756A.jpg", "SSWI000000024794338A.jpg", "SSWI000000021183073C.jpg"]


def prepare(path):
    image = Image.open(path).convert("RGB")
    w, h = image.size
    x = np.asarray(image.resize((640, 640), Image.BILINEAR), dtype=np.float32) / 255
    return x.transpose(2, 0, 1), (w, h)


def main():
    detector = pw.MegaDetectorV6Apache(device="cpu", pretrained=True, version="MDV6-apa-rtdetr-c")
    model = detector.model.eval()
    OUT.parent.mkdir(parents=True, exist_ok=True)

    images = torch.rand(2, 3, 640, 640)
    sizes = torch.tensor([[1600, 1200], [800, 600]])
    torch.onnx.export(model, (images, sizes), str(OUT), dynamo=False, opset_version=17,
                      input_names=["images", "orig_target_sizes"], output_names=["labels", "boxes", "scores"],
                      dynamic_axes={"images": {0: "N"}, "orig_target_sizes": {0: "N"},
                                    "labels": {0: "N"}, "boxes": {0: "N"}, "scores": {0: "N"}})
    print(f"wrote {OUT} ({OUT.stat().st_size / 2**20:.1f} MB)")

    # Same photos through PyTorch and ONNX Runtime: the top detections must agree.
    session = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
    batch = [prepare(PHOTOS / name) for name in CHECK]
    x = np.stack([b[0] for b in batch])
    s = np.array([b[1] for b in batch], dtype=np.int64)
    with torch.no_grad():
        t_labels, t_boxes, t_scores = (v.numpy() for v in model(torch.from_numpy(x), torch.from_numpy(s)))
    o_labels, o_boxes, o_scores = session.run(None, {"images": x, "orig_target_sizes": s})
    for i, name in enumerate(CHECK):
        k, j = int(np.argmax(t_scores[i])), int(np.argmax(o_scores[i]))
        print(f"{name}: torch top {t_labels[i][k]} {t_scores[i][k]:.4f} {np.round(t_boxes[i][k], 1)} | "
              f"onnx top {o_labels[i][j]} {o_scores[i][j]:.4f} {np.round(o_boxes[i][j], 1)}")
    print(f"max |score diff| {np.abs(t_scores - o_scores).max():.2e}, max |box diff| {np.abs(t_boxes - o_boxes).max():.3f} px")


if __name__ == "__main__":
    main()
