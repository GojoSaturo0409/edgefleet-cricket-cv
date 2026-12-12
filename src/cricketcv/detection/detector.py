"""Ultralytics YOLO detector + BoT-SORT tracker wrapper.

Works with COCO weights (person class only, roles come from geometry) or with our fine-tuned 5-role detector
(`role_classes: true`), in which case the per-class scores become the detector's role probabilities.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cricketcv import ROLES


@dataclass
class Detections:
    xyxy: np.ndarray       # (N,4)
    conf: np.ndarray       # (N,)
    track_id: np.ndarray   # (N,) int, -1 if untracked
    role_probs: np.ndarray # (N,5) detector role probabilities (uniform for COCO weights)


def resolve_weights(name: str) -> str:
    """Look for weights in ULTRALYTICS_WEIGHTS / weights/ before letting Ultralytics download them."""
    p = Path(name)
    if p.exists():
        return str(p)
    for d in (os.environ.get("ULTRALYTICS_WEIGHTS"), "weights", "weights/pretrained"):
        if d and (Path(d) / name).exists():
            return str(Path(d) / name)
    return name


class PersonTracker:
    def __init__(self, weights: str, tracker_cfg: str, imgsz: int = 1280, conf: float = 0.25, iou: float = 0.6,
                 half: bool = True, device: str = "cuda:0", role_classes: bool = False):
        from ultralytics import YOLO

        self.model = YOLO(resolve_weights(weights))
        self.tracker_cfg = tracker_cfg
        self.kw = dict(imgsz=imgsz, conf=conf, iou=iou, half=half and device != "cpu", device=device,
                       verbose=False, persist=True, tracker=tracker_cfg,
                       agnostic_nms=role_classes)  # one box per person, not one per role the detector considered
        self.role_classes = role_classes
        if not role_classes:
            self.kw["classes"] = [0]  # COCO person
        self._id_offset = 0
        self._max_id = 0

    def reset(self) -> None:
        """Start fresh tracks (called at shot boundaries). IDs stay globally unique across shots."""
        self._id_offset = self._max_id + 1
        pred = getattr(self.model, "predictor", None)
        if pred is not None and getattr(pred, "trackers", None):
            for t in pred.trackers:
                t.reset()

    def __call__(self, frame: np.ndarray) -> Detections:
        r = self.model.track(frame, **self.kw)[0]
        b = r.boxes
        n = 0 if b is None else len(b)
        if n == 0:
            return Detections(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int), np.zeros((0, len(ROLES))))
        xyxy = b.xyxy.cpu().numpy()
        conf = b.conf.cpu().numpy()
        tid = b.id.cpu().numpy().astype(int) if b.id is not None else np.full(n, -1)
        tid = np.where(tid >= 0, tid + self._id_offset, -1)
        if len(tid):
            self._max_id = max(self._max_id, int(tid.max()))
        if self.role_classes:
            cls = b.cls.cpu().numpy().astype(int)
            # Soft one-hot from the class confidence (Ultralytics NMS keeps only the top class).
            rp = np.full((n, len(ROLES)), 0.0)
            for i, (c, s) in enumerate(zip(cls, conf)):
                rp[i] = (1 - s) / (len(ROLES) - 1)
                rp[i, c] = s
        else:
            rp = np.full((n, len(ROLES)), 1.0 / len(ROLES))
        keep = tid >= 0  # untracked low-confidence boxes are dropped from outputs
        return Detections(xyxy[keep], conf[keep], tid[keep], rp[keep])
