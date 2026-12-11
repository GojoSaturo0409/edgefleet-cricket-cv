"""Shot boundary detection.

M1: HSV-histogram difference between consecutive downscaled frames (fast, no model). M2 swaps in TransNetV2.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass
class Shot:
    shot_id: int
    start: int   # inclusive frame
    end: int     # exclusive frame
    view: str = "unknown"
    view_conf: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def frame_hist(bgr_small: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [16, 4, 4], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(h, h).flatten()


def boundaries_from_hists(hists: np.ndarray, threshold: float, min_len: int) -> list[int]:
    """Return cut indices (first frame of each new shot). Uses Bhattacharyya distance + local adaptivity."""
    n = len(hists)
    if n < 2:
        return []
    d = np.array([cv2.compareHist(hists[i - 1], hists[i], cv2.HISTCMP_BHATTACHARYYA) for i in range(1, n)])
    d = np.concatenate([[0.0], d])
    # Adaptive: a cut must beat the threshold AND stand out from its +/- 8-frame neighbourhood
    # (handles gradual camera pans that slowly drift the histogram).
    cuts, last = [], 0
    for i in range(1, n):
        lo, hi = max(1, i - 8), min(n, i + 9)
        neigh = np.delete(d[lo:hi], i - lo)
        if d[i] > threshold and d[i] > 3 * (np.median(neigh) + 1e-3) and i - last >= min_len:
            cuts.append(i)
            last = i
    return cuts


def shots_from_cuts(cuts: list[int], n_frames: int) -> list[Shot]:
    edges = [0, *cuts, n_frames]
    return [Shot(i, edges[i], edges[i + 1]) for i in range(len(edges) - 1) if edges[i + 1] > edges[i]]
