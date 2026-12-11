"""Geometry prior over roles for a detection in the FPV view, from its foot point relative to the pitch strip.

Pitch coordinates (see Pitch.to_pitch_coords): u = lateral offset in pitch half-widths, v = 0 at the far
(striker's) end of the visible strip and 1 at the near (bowler's) end.
"""
from __future__ import annotations

import numpy as np

from cricketcv import ROLES
from cricketcv.roles.pitch import Pitch

R = {r: i for i, r in enumerate(ROLES)}


def _g(x: float, mu: float, sd: float) -> float:
    return float(np.exp(-0.5 * ((x - mu) / sd) ** 2))


def geometry_prior(box: np.ndarray, pitch: Pitch | None, frame_h: int) -> np.ndarray:
    """Return an (unnormalised -> normalised) probability vector over ROLES for one xyxy box."""
    p = np.full(len(ROLES), 1e-3)
    if pitch is None:
        p[R["other"]] = 1.0
        return p / p.sum()
    x1, y1, x2, y2 = box
    fx, fy = (x1 + x2) / 2, y2
    u, v = pitch.to_pitch_coords(fx, fy)
    au = abs(u)
    L = max(pitch.bottom - pitch.top, 1.0)
    rel_h = (y2 - y1) / L
    near_edge = y2 >= frame_h - 2  # person cut off by the bottom of the frame (near end, close to camera)

    # Far end: striker at the popping crease, keeper just behind the stumps (slightly smaller v).
    p[R["striker"]] += _g(v, 0.07, 0.10) * _g(u, 0.0, 1.8)
    p[R["wicketkeeper"]] += _g(v, -0.04, 0.10) * _g(u, 0.0, 2.2)
    # Near end: umpire stands behind the stumps (|u| small), non-striker backs up beside them.
    near = _g(v, 0.95, 0.18) if not near_edge else 0.8
    p[R["umpire"]] += near * _g(au, 0.3, 0.9)
    p[R["non_striker"]] += near * _g(au, 1.9, 1.0)
    # Square-leg umpire: level with the far end, well off the pitch, usually stationary.
    p[R["umpire"]] += 0.7 * _g(v, 0.12, 0.2) * (1 / (1 + np.exp(-(au - 5.0))))
    # Fielders / bowler / everyone else.
    p[R["other"]] += 0.15 + 0.5 * (1 / (1 + np.exp(-(au - 3.5)))) * (1 - _g(v, 0.12, 0.2))
    # Tiny boxes far down the ground are fielders.
    if rel_h < 0.05:
        p[R["other"]] += 0.5
    return p / p.sum()
