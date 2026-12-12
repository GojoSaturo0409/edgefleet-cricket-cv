"""DINOv2 linear-probe view classifier (M2 upgrade over the colour heuristic).

Frozen `facebook/dinov2-small` CLS + mean-patch features (768-d) -> logistic-regression head over VIEWS.
Training: `scripts/train_view_probe.py` on human-labelled frames (+ high-confidence heuristic pseudo-labels).
The head is stored as a small torch checkpoint {"W", "b", "mu", "sd", "views", "backbone"}.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

from cricketcv import VIEWS

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


class DinoFeatures:
    def __init__(self, backbone: str = "facebook/dinov2-small", device: str = "cuda"):
        from transformers import AutoModel

        self.device = device if torch.cuda.is_available() or device == "cpu" else "cpu"
        self.model = AutoModel.from_pretrained(backbone).eval().to(self.device)
        if self.device != "cpu":
            self.model.half()

    def preprocess(self, bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        return ((rgb.astype(np.float32) / 255.0 - _MEAN) / _STD).transpose(2, 0, 1)

    @torch.no_grad()
    def __call__(self, frames_bgr: list[np.ndarray]) -> np.ndarray:
        x = torch.from_numpy(np.stack([self.preprocess(f) for f in frames_bgr])).to(self.device)
        if self.device != "cpu":
            x = x.half()
        h = self.model(pixel_values=x).last_hidden_state.float()
        return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1).cpu().numpy()


class ProbeViewClassifier:
    name = "probe"

    def __init__(self, weights: str, device: str = "cuda"):
        ck = torch.load(weights, map_location="cpu", weights_only=False)
        self.W, self.b = np.asarray(ck["W"]), np.asarray(ck["b"])
        self.mu, self.sd = np.asarray(ck["mu"]), np.asarray(ck["sd"])
        self.views = list(ck.get("views", VIEWS))
        self.feat = DinoFeatures(ck.get("backbone", "facebook/dinov2-small"), device)

    def predict_proba(self, frames_bgr: list[np.ndarray]) -> np.ndarray:
        z = (self.feat(frames_bgr) - self.mu) / self.sd
        logits = z @ self.W.T + self.b
        logits -= logits.max(1, keepdims=True)
        p = np.exp(logits)
        return p / p.sum(1, keepdims=True)

    def predict_batch(self, frames_bgr: list[np.ndarray]) -> list[tuple[str, float]]:
        P = self.predict_proba(frames_bgr)
        return [(self.views[int(p.argmax())], float(p.max())) for p in P]

    def predict(self, bgr_small: np.ndarray) -> tuple[str, float]:
        p = self.predict_proba([bgr_small])[0]
        k = int(p.argmax())
        return self.views[k], float(p[k])
