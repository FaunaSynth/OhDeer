"""The classifier: ConvNeXt-Tiny with an age head and an antler head, averaged over an ensemble."""

import numpy as np
import torch
from torch import nn
from torchvision.models import convnext_tiny

TASKS = ("age", "antler")


class DeerClassifier(nn.Module):
    """Same layout and parameter names as the training code (src/model.py), so checkpoints load directly.
    No pretrained weights are downloaded: every weight comes from the checkpoint."""

    def __init__(self):
        super().__init__()
        backbone = convnext_tiny(weights=None)
        self.encoder = nn.Sequential(backbone.features, backbone.avgpool,
                                     backbone.classifier[0], backbone.classifier[1])
        self.heads = nn.ModuleDict({task: nn.Linear(768, 1) for task in TASKS})

    def forward(self, images):
        features = self.encoder(images)
        return {task: head(features).squeeze(1) for task, head in self.heads.items()}


def resolve_device(device):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but no CUDA GPU is available")
    return device


def fast_half_precision(device):
    """Half precision only where the GPU computes it fast (compute capability >= 7: T4, RTX and newer).
    Pascal cards (GTX 10 series) run fp16 several times slower than fp32: there fp32 is faster and exact."""
    return device == "cuda" and torch.cuda.get_device_capability()[0] >= 7


class Ensemble:
    """Mean of the members' sigmoid probabilities."""

    def __init__(self, checkpoints, config, device):
        self.device = device
        self.half = fast_half_precision(device)
        self.models = []
        for path in checkpoints:
            # Build the network as an empty skeleton (no random initial weights to compute and throw away),
            # then attach the trained weights; stored in fp16, computed in fp32 (or fp16 on modern GPUs).
            with torch.device("meta"):
                model = DeerClassifier()
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), assign=True)
            self.models.append(model.float().to(device).eval())
        norm = config["normalise"]
        self.mean = torch.tensor(norm["mean"]).view(1, 3, 1, 1)
        self.std = torch.tensor(norm["std"]).view(1, 3, 1, 1)

    def to_tensor(self, crops):
        batch = np.stack([np.asarray(image, dtype=np.float32) / 255 for image in crops])
        return ((torch.from_numpy(batch).permute(0, 3, 1, 2) - self.mean) / self.std).to(self.device)

    @torch.no_grad()
    def predict(self, crops):
        """crops: list of PIL images -> {task: mean probability, shape (n,)}."""
        x = self.to_tensor(crops)
        members = {task: [] for task in TASKS}
        for model in self.models:
            # Half precision on modern GPUs, as during training and validation (T4).
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.half):
                logits = model(x)
            for task in TASKS:
                members[task].append(torch.sigmoid(logits[task].float()).cpu().numpy())
        return {task: np.mean(members[task], axis=0) for task in TASKS}
