"""View classification: fpv / wide_field / closeup / replay / graphics.

`HeuristicViewClassifier` (M1) uses colour statistics and the pitch-strip finder. `ProbeViewClassifier` (M2) is a
linear probe on frozen DINOv2 features trained on our labelled frames + the rebuilt FPV dataset.
"""
from __future__ import annotations

import numpy as np

from cricketcv.roles.pitch import find_pitch, masks


class HeuristicViewClassifier:
    name = "heuristic"

    def predict(self, bgr_small: np.ndarray) -> tuple[str, float]:
        H, W = bgr_small.shape[:2]
        grass, _ = masks(bgr_small)
        g = grass.mean()
        p = find_pitch(bgr_small)
        if p is not None and g > 0.25 and p.score > 0.45:
            # FPV: pitch strip starts in the upper half and is taller than ~35% of the frame.
            if p.top < 0.55 * H and (p.bottom - p.top) > 0.35 * H:
                return "fpv", float(min(1.0, 0.5 + p.score / 2))
        if g > 0.45:
            return "wide_field", float(min(1.0, g))
        # Low grass: close-up of a person, crowd, or graphics. Graphics are saturated, flat, high-contrast.
        sat = bgr_small.max(axis=2).astype(int) - bgr_small.min(axis=2).astype(int)
        edges = np.abs(np.diff(bgr_small.mean(axis=2), axis=1)).mean()
        if (sat > 120).mean() > 0.35 and edges < 6:
            return "graphics", 0.5
        return "closeup", 0.5

    def predict_batch(self, frames_bgr: list[np.ndarray]) -> list[tuple[str, float]]:
        return [self.predict(f) for f in frames_bgr]


def build_view_classifier(cfg) -> HeuristicViewClassifier:
    if cfg.segmentation.view_classifier == "probe":
        from cricketcv.segmentation.view_probe import ProbeViewClassifier

        return ProbeViewClassifier(cfg.segmentation.view_probe_weights, device=cfg.device)
    return HeuristicViewClassifier()
