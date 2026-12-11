"""Role refinement: detector probs x geometry prior -> per-track temporal vote -> per-frame Hungarian assignment.

Three modes for the ablation (eval/role_ablation.csv):
  * "det"      - detector class argmax only
  * "geo"      - detector x geometry, per-frame Hungarian (no temporal smoothing)
  * "geo_temp" - + per-track vote (mean of per-frame probabilities over the track's life in the shot)
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from cricketcv import ROLES

R = {r: i for i, r in enumerate(ROLES)}
SINGLETONS = ["striker", "non_striker", "wicketkeeper"]


def assign_frame(probs: np.ndarray, max_umpires: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Hungarian assignment of roles for the N persons in a frame.

    probs: (N, 5) per-person role probabilities. Returns (role_idx[N], conf[N]).
    Columns: one per singleton role, `max_umpires` umpire slots, and N 'other' slots.
    """
    n = len(probs)
    if n == 0:
        return np.zeros(0, int), np.zeros(0)
    cols = [R[r] for r in SINGLETONS] + [R["umpire"]] * max_umpires + [R["other"]] * n
    cost = -np.log(np.clip(probs[:, cols], 1e-6, 1.0))
    rows, cidx = linear_sum_assignment(cost)
    role = np.full(n, R["other"])
    role[rows] = np.asarray(cols)[cidx]
    conf = probs[np.arange(n), role]
    return role, conf


def refine_shot(frames: list[dict], mode: str = "geo_temp", max_umpires: int = 2, temporal_weight: float = 0.7
                ) -> None:
    """In-place: frames = [{'tracks': [tid...], 'det_probs': (N,5), 'geo_probs': (N,5)}...] for one shot.

    Adds 'role' (N,) and 'role_conf' (N,) to each frame dict.
    """
    if mode == "det":
        for f in frames:
            dp = f["det_probs"]
            f["role"] = dp.argmax(1) if len(dp) else np.zeros(0, int)
            f["role_conf"] = dp.max(1) if len(dp) else np.zeros(0)
        return
    combined = []
    for f in frames:
        p = f["det_probs"] * f["geo_probs"]
        p = p / np.clip(p.sum(1, keepdims=True), 1e-9, None)
        combined.append(p)
    if mode == "geo_temp":
        acc: dict[int, list[np.ndarray]] = defaultdict(list)
        for f, p in zip(frames, combined):
            for tid, pi in zip(f["tracks"], p):
                acc[tid].append(pi)
        track_p = {t: np.mean(v, axis=0) for t, v in acc.items()}
        for i, f in enumerate(frames):
            if len(f["tracks"]):
                tp = np.stack([track_p[t] for t in f["tracks"]])
                combined[i] = temporal_weight * tp + (1 - temporal_weight) * combined[i]
    for f, p in zip(frames, combined):
        f["role"], f["role_conf"] = assign_frame(p, max_umpires)
