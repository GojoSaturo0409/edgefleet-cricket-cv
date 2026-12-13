"""Map stream outputs to delivery-outcome probabilities and combine streams.

Outcome classes (5-class view): normal, wide, leg_bye, boundary_four, boundary_six.
3-class brief view: wide / leg_bye / boundary (= four U six), plus normal.
"""
from __future__ import annotations

import numpy as np

from cricketcv import OUTCOMES
from cricketcv.activity.pose_rules import GESTURES

GESTURE_TO_OUTCOME = {"none": "normal", "wide": "wide", "leg_bye": "leg_bye", "four": "boundary_four",
                      "six": "boundary_six", "out": "normal", "no_ball": "normal"}


def gesture_to_outcome_probs(gp: np.ndarray) -> np.ndarray:
    out = np.zeros(len(OUTCOMES))
    for g, p in zip(GESTURES, gp):
        out[OUTCOMES.index(GESTURE_TO_OUTCOME[g])] += p
    return out / out.sum()


def combine(pose_p: np.ndarray | None, video_p: np.ndarray | None, fusion=None, min_signal_conf: float = 0.35
            ) -> tuple[str, float, np.ndarray]:
    """Return (outcome, confidence, probs). `fusion` is a fitted model with predict_proba on [video, pose]."""
    if fusion is not None and pose_p is not None and video_p is not None:
        p = fusion.predict_proba(np.concatenate([video_p, pose_p])[None])[0]
    elif pose_p is not None and video_p is not None:
        p = np.sqrt(pose_p * video_p)  # geometric mean before a fusion model is trained
        p = p / p.sum()
    else:
        p = pose_p if pose_p is not None else video_p
    p = np.asarray(p, float)
    k = int(np.argmax(p))
    if OUTCOMES[k] != "normal" and p[k] < min_signal_conf:
        k = OUTCOMES.index("normal")
    return OUTCOMES[k], float(p[k]), p


def leg_bye_stage(p: np.ndarray, p_leg_bye: float, threshold: float, corrects: tuple[str, ...] = ("normal",)) -> np.ndarray:
    """Second look at deliveries the main model calls normal (or another class in `corrects`): become leg_bye if a second model
    gives it > threshold.

    Every other prediction is returned untouched. The new leg_bye confidence is the
    second model's own probability, raised only as far as needed to be the largest class."""
    b = OUTCOMES.index("leg_bye")
    p = np.asarray(p, float)
    if OUTCOMES[int(np.argmax(p))] not in corrects or p_leg_bye <= threshold:
        return p
    q = p.copy()
    q[b] = 0.0
    q /= q.sum()
    c = min(max(float(p_leg_bye), q.max() / (1 + q.max()) + 1e-3), 0.999)
    q *= 1 - c
    q[b] = c
    return q


def to_three_class(outcome: str) -> str:
    return "boundary" if outcome in ("boundary_four", "boundary_six") else outcome


def weighted_lr(w: float, normal_factor: float = 1.0):
    """p ~ video * pose^w (and * normal_factor for "normal") written as a logistic regression on [log video, log pose]; w = 0 is the video model alone."""
    from sklearn.linear_model import LogisticRegression

    n = len(OUTCOMES)
    lr = LogisticRegression()
    lr.classes_, lr.n_features_in_ = np.arange(n), 2 * n
    lr.coef_, lr.intercept_ = np.hstack([np.eye(n), w * np.eye(n)]), np.log([normal_factor if o == "normal" else 1.0 for o in OUTCOMES])
    return lr


class LogFusion:
    """Late fusion: logistic regression on log-probabilities of [video, pose] (chosen on val; pickled)."""

    def __init__(self, lr):
        self.lr = lr

    def predict_proba(self, X):
        X = np.asarray(X)
        out = np.zeros((len(X), len(OUTCOMES)))
        out[:, self.lr.classes_] = self.lr.predict_proba(np.log(X + 1e-4))
        return out
