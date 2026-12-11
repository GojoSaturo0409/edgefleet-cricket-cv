"""Umpire-signal stream, rule baseline: COCO-17 keypoints -> per-frame gesture scores -> window-level probs.

Signals (Laws of Cricket, Law 2.13):
  wide     both arms stretched out horizontally
  six      both arms raised straight above the head
  four     one arm waved from side to side across the chest (temporal: wrist oscillates)
  leg_bye  hand touches a raised knee
  out      index finger raised above the head (one arm up)
  no_ball  one arm extended horizontally (static)
"""
from __future__ import annotations

import numpy as np

GESTURES = ["none", "wide", "leg_bye", "four", "six", "out", "no_ball"]
G = {g: i for i, g in enumerate(GESTURES)}
NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP, LKN, RKN, LAN, RAN = 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16


def normalise(kp: np.ndarray) -> np.ndarray | None:
    """kp: (17,3) x,y,conf in pixels -> (17,3) centred on mid-hip, scaled by torso length, conf kept."""
    k = kp.copy().astype(float)
    if min(k[LSH, 2], k[RSH, 2], k[LHIP, 2], k[RHIP, 2]) < 0.3:
        return None
    hip = (k[LHIP, :2] + k[RHIP, :2]) / 2
    sh = (k[LSH, :2] + k[RSH, :2]) / 2
    torso = np.linalg.norm(sh - hip)
    if torso < 1e-3:
        return None
    k[:, :2] = (k[:, :2] - hip) / torso
    return k  # image y points down: above the shoulders means y < sh_y


def _sig(x: float, k: float = 8.0) -> float:
    return float(1 / (1 + np.exp(-k * x)))


def frame_scores(k: np.ndarray) -> np.ndarray:
    """Static per-frame scores in [0,1] for each gesture (no temporal info). k: normalised (17,3)."""
    s = np.zeros(len(GESTURES))
    ok = lambda *ids: all(k[i, 2] > 0.3 for i in ids)  # noqa: E731
    sh_y = (k[LSH, 1] + k[RSH, 1]) / 2
    head_y = k[NOSE, 1] if k[NOSE, 2] > 0.3 else sh_y - 0.45
    if ok(LWR, RWR, LEL, REL):
        lw, rw = k[LWR, :2], k[RWR, :2]
        # six: both wrists well above the head, roughly above the shoulders laterally
        s[G["six"]] = _sig(head_y - 0.2 - lw[1]) * _sig(head_y - 0.2 - rw[1]) * _sig(1.2 - abs(lw[0] - rw[0]), 4)
        # wide: both wrists near shoulder height, far apart horizontally on opposite sides
        lvl = _sig(0.35 - abs(lw[1] - k[LSH, 1])) * _sig(0.35 - abs(rw[1] - k[RSH, 1]))
        spread = _sig(abs(lw[0] - rw[0]) - 2.2, 4)
        s[G["wide"]] = lvl * spread
        # one arm up (out) vs one arm horizontal (no_ball / four pose)
        up = [_sig(head_y - 0.2 - w[1]) for w in (lw, rw)]
        down = [_sig(w[1] - (sh_y + 0.6)) for w in (lw, rw)]
        s[G["out"]] = max(up[0] * down[1], up[1] * down[0])
        horiz = [_sig(0.3 - abs(w[1] - sh_y)) * _sig(abs(w[0]) - 1.2, 4) for w in (lw, rw)]
        s[G["no_ball"]] = max(horiz[0] * down[1], horiz[1] * down[0])
    if ok(LKN, RKN, LWR, RWR):
        # leg bye: one knee raised clearly above the other and a wrist close to that knee
        for kn, other in ((LKN, RKN), (RKN, LKN)):
            raised = _sig(k[other, 1] - k[kn, 1] - 0.35)
            touch = max(_sig(0.45 - np.linalg.norm(k[w, :2] - k[kn, :2])) for w in (LWR, RWR))
            s[G["leg_bye"]] = max(s[G["leg_bye"]], raised * touch)
    s[G["none"]] = max(0.0, 1.0 - s[1:].max())
    return s


def four_wave_score(seq: list[np.ndarray | None], fps: float) -> float:
    """Temporal four signal: a wrist at chest height sweeping across the body >= 2 times within ~2 s."""
    best = 0.0
    for w in (LWR, RWR):
        xs = [k[w, 0] for k in seq if k is not None and k[w, 2] > 0.3 and abs(k[w, 1] - (k[LSH, 1] + 0.6)) < 0.9]
        if len(xs) < max(6, int(0.4 * fps)):
            continue
        x = np.asarray(xs)
        x = x - np.median(x)
        amp = np.percentile(x, 90) - np.percentile(x, 10)
        crossings = np.sum(np.diff(np.sign(x[np.abs(x) > 0.25])) != 0)
        best = max(best, _sig(amp - 1.0, 4) * min(1.0, crossings / 2.0))
    return best


def classify_sequence(seq: list[np.ndarray | None], fps: float, smooth_s: float = 0.5
                      ) -> tuple[np.ndarray, int | None]:
    """seq: per-sampled-frame normalised keypoints (None if no umpire pose). Returns (probs over GESTURES,
    index into seq of the strongest signal or None)."""
    valid = [k for k in seq if k is not None]
    if not valid:
        p = np.zeros(len(GESTURES)); p[G["none"]] = 1.0
        return p, None
    S = np.stack([frame_scores(k) if k is not None else np.eye(len(GESTURES))[0] for k in seq])
    win = max(1, int(smooth_s * fps))
    kern = np.ones(win) / win
    Ss = np.stack([np.convolve(S[:, j], kern, mode="same") for j in range(S.shape[1])], 1)
    peak = Ss[:, 1:].max(0)  # strongest sustained evidence per gesture
    four = four_wave_score(seq, fps)
    peak[G["four"] - 1] = max(peak[G["four"] - 1], four)
    # A waved arm looks like a static horizontal arm in single frames: if it waves, it's a four, not a no-ball.
    peak[G["no_ball"] - 1] *= (1 - four)
    scores = np.concatenate([[max(0.05, 1 - peak.max())], peak])
    probs = scores / scores.sum()
    j = int(np.argmax(peak)) + 1
    sig_idx = int(np.argmax(Ss[:, j])) if peak.max() > 0.2 else None
    return probs, sig_idx
