"""Pitch-strip finder for the front-pitch view (FPV).

The pitch is a light-brown, low-saturation strip surrounded by green outfield, roughly vertical and centred in
an FPV frame. We threshold in HSV, keep the largest blob that touches the central column, and fit its centre
line x(y) and half-width w(y) per row. Everything is in the frame's own pixels; nothing is hard-coded per video.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Pitch:
    top: float            # y of the far (striker's) end of the visible strip
    bottom: float         # y of the near (bowler's) end (may be the frame bottom)
    cx_coef: np.ndarray   # np.polyfit coefficients for centre x as a function of y (deg 1)
    hw_coef: np.ndarray   # half-width as a function of y (deg 1; perspective widens it toward the camera)
    area_frac: float
    score: float          # 0..1 confidence that this really is a pitch strip

    def cx(self, y: float) -> float:
        return float(np.polyval(self.cx_coef, y))

    def hw(self, y: float) -> float:
        return max(float(np.polyval(self.hw_coef, y)), 1.0)

    def to_pitch_coords(self, x: float, y: float) -> tuple[float, float]:
        """(u, v): u = lateral offset in pitch half-widths at that row; v = 0 far end .. 1 near end."""
        v = (y - self.top) / max(self.bottom - self.top, 1.0)
        yc = float(np.clip(y, self.top, self.bottom))
        return (x - self.cx(yc)) / self.hw(yc), v


def grass_stats(hsv: np.ndarray) -> tuple[float, float]:
    """Dominant outfield hue/saturation of this frame. Sunlit or dry grass drifts to yellow (H~25), lush
    grass sits at H~35-45: fixed thresholds split one or the other, so both masks are relative to this."""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    cand = (h >= 22) & (h <= 90) & (s >= 60) & (v >= 40)
    if cand.mean() < 0.05:
        return 38.0, 120.0
    hist = np.bincount(h[cand].ravel(), minlength=180).astype(float)
    hist = np.convolve(hist, np.ones(5) / 5, mode="same")
    gh = float(np.argmax(hist))
    near = cand & (np.abs(h.astype(np.int16) - int(gh)) <= 6)
    return gh, float(np.median(s[near])) if near.any() else 120.0


def masks(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gh, gs = grass_stats(hsv)
    h, s, v = hsv[..., 0].astype(np.int16), hsv[..., 1].astype(np.int16), hsv[..., 2].astype(np.int16)
    grass = (h >= gh - 6) & (h <= 90) & (s >= 50) & (v >= 40)
    # Light brown / beige / straw pitch: warmer hue and clearly less saturated than this frame's grass, bright.
    warm = ((h >= 5) & (h <= min(32.0, gh - 6))) | ((h >= 160) & (h <= 179))
    pitch = warm & (s >= 20) & (s <= max(60.0, 0.85 * gs)) & (v >= 110)
    # Very worn/pale pitches can be almost grey-white: accept low-sat bright pixels too.
    pitch |= (s < 35) & (v >= 150) & (v <= 235)
    return grass.astype(np.uint8), (pitch & ~grass).astype(np.uint8)


def find_pitch(bgr: np.ndarray, min_area_frac: float = 0.01) -> Pitch | None:
    H, W = bgr.shape[:2]
    grass, pitch = masks(bgr)
    pitch = cv2.morphologyEx(pitch, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    pitch = cv2.morphologyEx(pitch, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(pitch, 8)
    best, best_score = None, 0.0
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area_frac * H * W:
            continue
        cx = cent[i][0]
        if abs(cx - W / 2) > 0.22 * W:          # must sit near the centre column
            continue
        if h < 0.25 * H or w > 0.6 * W:         # tall and not frame-wide (rules out sky/stands/graphics)
            continue
        elong = h / max(w, 1)
        fill = area / max(w * h, 1)
        # Surrounded by grass on both sides?
        band_l = grass[y:y + h, max(0, x - w // 2):x].mean() if x > 0 else 0.0
        band_r = grass[y:y + h, x + w:min(W, x + w + w // 2)].mean() if x + w < W else 0.0
        sc = min(elong / 2.0, 1.0) * 0.35 + min(fill / 0.6, 1.0) * 0.2 + min(band_l, band_r) * 0.45
        if sc > best_score:
            best, best_score = i, sc
    if best is None:
        return None
    ys, xs = np.nonzero(lab == best)
    rows = np.unique(ys)
    if len(rows) < 10:
        return None
    # Robust per-row centre and half-width (percentiles ignore players standing on the strip).
    step = max(1, len(rows) // 40)
    ry, rcx, rhw = [], [], []
    for r in rows[::step]:
        xr = xs[ys == r]
        if len(xr) < 3:
            continue
        lo, hi = np.percentile(xr, [5, 95])
        ry.append(r); rcx.append((lo + hi) / 2); rhw.append((hi - lo) / 2)
    if len(ry) < 5:
        return None
    ry, rcx, rhw = map(np.asarray, (ry, rcx, rhw))
    cx_coef = np.polyfit(ry, rcx, 1)
    hw_coef = np.polyfit(ry, rhw, 1)
    top, bottom = float(np.percentile(ys, 1)), float(np.percentile(ys, 99))
    return Pitch(top, bottom, cx_coef, hw_coef, len(ys) / (H * W), float(best_score))
