"""Inference module for the pneumonia chest X-ray classifier.

This file knows nothing about Flask. It loads the artefacts exported from Colab
(best_model.pth, config.json, classes.json), rebuilds the exact preprocessing used
for evaluation in the notebook, and returns a prediction for one image.
"""
import io
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB


class InvalidInputError(ValueError):
    """Raised when an upload cannot be used as a chest X-ray image."""


def build_model(arch: str) -> nn.Module:
    """Rebuild the same architecture as build_model() in the notebook, without downloading weights."""
    if arch == "resnet50":
        m = models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, 2)
        return m
    if arch == "densenet121":
        m = models.densenet121(weights=None)
        m.classifier = nn.Linear(m.classifier.in_features, 2)
        return m
    raise ValueError(f"Unsupported architecture in config.json: {arch}")


class PneumoniaClassifier:
    def __init__(self, artifact_dir: Path = ARTIFACT_DIR):
        artifact_dir = Path(artifact_dir)
        with open(artifact_dir / "config.json") as f:
            self.config = json.load(f)
        with open(artifact_dir / "classes.json") as f:
            self.classes = json.load(f)
        if self.classes != self.config["classes"]:
            raise RuntimeError("classes.json and config.json disagree on label order")

        self.device = torch.device("cpu")
        self.model = build_model(self.config["architecture"])
        state = torch.load(artifact_dir / "best_model.pth", map_location=self.device)
        self.model.load_state_dict(state)
        self.model.eval()

        size = self.config["img_size"]
        # Identical to eval_tf in the notebook
        self.transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(self.config["mean"], self.config["std"]),
        ])
        self.threshold = float(self.config["threshold"])
        self.temperature = float(self.config["temperature"])

    @staticmethod
    def load_image(data: bytes, filename: str = "") -> Image.Image:
        """Validate raw upload bytes and return an RGB PIL image."""
        if filename:
            ext = Path(filename).suffix.lower()
            if ext not in ALLOWED_EXTENSIONS:
                raise InvalidInputError(
                    "This file has no extension. Please upload a PNG or JPEG chest X-ray." if not ext
                    else f"Unsupported file type '{ext}'. Please upload a PNG or JPEG chest X-ray.")
        if not data:
            raise InvalidInputError("The uploaded file is empty. Please choose a chest X-ray image.")
        if len(data) > MAX_FILE_BYTES:
            raise InvalidInputError("The file is larger than 10 MB. Please upload a smaller image.")
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except (UnidentifiedImageError, OSError):
            raise InvalidInputError("The file could not be read as an image. It may be corrupted.")
        return img.convert("RGB")

    @torch.no_grad()
    def predict_image(self, img: Image.Image) -> dict:
        start = time.perf_counter()
        x = self.transform(img).unsqueeze(0).to(self.device)
        logits = self.model(x)
        raw = F.softmax(logits, dim=1)[0]
        calibrated = F.softmax(logits / self.temperature, dim=1)[0]
        elapsed_ms = (time.perf_counter() - start) * 1000

        p_raw = float(raw[1])          # same quantity as evaluate() in the notebook
        p_cal = float(calibrated[1])   # temperature-scaled probability
        # The threshold was chosen on raw validation probabilities, so it is applied to p_raw
        label_idx = 1 if p_raw >= self.threshold else 0
        label = self.classes[label_idx]
        confidence = p_cal if label_idx == 1 else 1.0 - p_cal
        return {
            "label": label,
            "confidence": confidence,
            "prob_pneumonia_raw": p_raw,
            "prob_pneumonia_calibrated": p_cal,
            "threshold": self.threshold,
            "inference_ms": elapsed_ms,
        }

    def predict_bytes(self, data: bytes, filename: str = "") -> dict:
        return self.predict_image(self.load_image(data, filename))

    def predict_path(self, path) -> dict:
        path = Path(path)
        return self.predict_bytes(path.read_bytes(), path.name)
