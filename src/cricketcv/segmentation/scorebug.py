"""Score-bug (broadcast scoreboard overlay) localisation, OCR parsing, and masking.

The score bug is used ONLY to create weak labels (score/overs deltas between deliveries). At inference the video
model sees the frame with this region blacked out (`mask_scorebug`), so it cannot read the answer off the screen.

Localisation is automatic per video: the score bug is the persistent, text-dense, temporally static band near the
top or bottom of the frame. We find it from ~200 frames sampled across the video (median edge map x low temporal
variance), then take the largest connected box in the top/bottom 30% of the frame.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ScoreBugBox:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float

    def as_tuple(self) -> tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2, self.y2


def locate_scorebug(frames: list[np.ndarray]) -> ScoreBugBox | None:
    """frames: BGR frames sampled across the video (same size)."""
    if len(frames) < 10:
        return None
    H, W = frames[0].shape[:2]
    grays = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]).astype(np.float32)
    edges = np.stack([cv2.Canny(g.astype(np.uint8), 80, 200) > 0 for g in grays]).mean(0)  # edge persistence
    std = grays.std(0)
    # Persistent overlay pixels: edges present in many frames, but texture not fully static (digits change).
    persist = (edges > 0.35).astype(np.uint8)
    band = np.zeros_like(persist)
    band[: int(0.3 * H)] = 1
    band[int(0.7 * H):] = 1
    persist &= band
    persist = cv2.dilate(persist, np.ones((5, 15), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(persist, 8)
    best, best_sc = None, 0.0
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if w < 0.12 * W or h < 0.02 * H or h > 0.2 * H:
            continue
        sc = a * (1.0 + float(std[y:y + h, x:x + w].mean() < 40))
        if sc > best_sc:
            best, best_sc = (x, y, x + w, y + h), sc
    if best is None:
        return None
    x1, y1, x2, y2 = best
    pad = int(0.01 * H)
    return ScoreBugBox(max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad), float(best_sc))


def mask_region(img: np.ndarray, box: tuple[int, int, int, int] | None) -> np.ndarray:
    if box is None:
        return img
    x1, y1, x2, y2 = box
    out = img.copy()
    out[y1:y2, x1:x2] = 0
    return out


# ------------------------------------------------------------------------------------------- OCR parsing
SCORE_RE = re.compile(r"(?<![\d.])(\d{1,3})\s*[-/]\s*(\d{1,2})(?![\d.])")   # 145-3 or 145/3
OVERS_RE = re.compile(r"(?<![\d/])(\d{1,2})\.([0-5])(?!\d)")                   # 12.4
OVERS_ALT_RE = re.compile(r"(?:OV(?:ERS?)?|OVR)\s*[:]?\s*(\d{1,2})(?:\.([0-5]))?", re.I)


@dataclass
class ScoreState:
    runs: int
    wkts: int
    balls: int | None      # legal balls bowled in the innings (overs*6 + balls), None if unreadable
    raw: str

    def key(self) -> tuple:
        return self.runs, self.wkts, self.balls


def parse_scorebug_text(text: str) -> ScoreState | None:
    t = text.replace("O", "0").replace("o", "0") if re.search(r"\d[Oo]|[Oo]\d", text) else text
    t = t.replace("|", " ").replace(",", ".")
    m = SCORE_RE.search(t)
    if not m:
        return None
    runs, wkts = int(m.group(1)), int(m.group(2))
    if wkts > 10:
        return None
    balls = None
    rest = t[: m.start()] + " " + t[m.end():]
    mo = OVERS_RE.search(rest)
    if mo:
        balls = int(mo.group(1)) * 6 + int(mo.group(2))
    else:
        ma = OVERS_ALT_RE.search(rest)
        if ma:
            balls = int(ma.group(1)) * 6 + int(ma.group(2) or 0)
    return ScoreState(runs, wkts, balls, text)


class ScoreBugOCR:
    def __init__(self, gpu: bool = True, model_dir: str | None = None):
        import easyocr

        self.reader = easyocr.Reader(["en"], gpu=gpu, model_storage_directory=model_dir, verbose=False)

    def read(self, crop: np.ndarray) -> ScoreState | None:
        h = crop.shape[0]
        if h < 48:  # upscale small bugs: EasyOCR struggles below ~20 px text height
            s = 48 / h
            crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        res = self.reader.readtext(crop, detail=0, paragraph=False, allowlist="0123456789-/.() OVERSovers")
        return parse_scorebug_text(" ".join(res))
