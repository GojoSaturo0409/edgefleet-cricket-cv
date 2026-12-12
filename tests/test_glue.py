"""Unit tests for the glue code (no GPU, no model weights needed)."""
import json

import numpy as np
import pytest

from cricketcv import OUTCOMES, ROLES
from cricketcv.activity.outcome import combine, gesture_to_outcome_probs, to_three_class
from cricketcv.activity.pose_rules import GESTURES, classify_sequence, frame_scores, normalise
from cricketcv.io.writers import FrameWriter, validate_events, validate_frame
from cricketcv.roles.assign import assign_frame, refine_shot
from cricketcv.roles.geometry import geometry_prior
from cricketcv.roles.pitch import Pitch, find_pitch
from cricketcv.segmentation.shots import Shot, boundaries_from_hists, shots_from_cuts
from cricketcv.segmentation.windows import delivery_windows


# ------------------------------------------------------------------ schemas / writers
def _frame_rec():
    return {"frame": 3, "time_s": 0.12, "shot_id": 1, "view": "fpv", "delivery_id": 0,
            "persons": [{"track_id": 4, "role": "striker", "role_conf": 0.91, "det_conf": 0.88,
                         "bbox_xyxy": [812, 301, 861, 420]}]}


def test_frame_schema_and_writer(tmp_path):
    rec = _frame_rec()
    validate_frame(rec)
    fw = FrameWriter(tmp_path)
    fw.write(rec)
    fw.close()
    lines = (tmp_path / "frames.jsonl").read_text().splitlines()
    assert json.loads(lines[0]) == rec
    rows = (tmp_path / "frames.csv").read_text().splitlines()
    assert rows[0].startswith("frame,time_s,shot_id,view,delivery_id,track_id,role")
    assert len(rows) == 2


def test_frame_schema_rejects_bad_role():
    rec = _frame_rec()
    rec["persons"][0]["role"] = "bowler"
    with pytest.raises(Exception):
        validate_frame(rec)


def test_events_schema():
    ev = {"video": "x.mp4", "fps": 25.0, "n_frames": 100, "deliveries": [{
        "delivery_id": 0, "start_frame": 0, "end_frame": 50, "outcome": "boundary_six", "outcome_conf": 0.9,
        "probs": dict(zip(OUTCOMES, [0.025] * 4 + [0.9])), "stream_probs": {"video": None, "pose": None},
        "umpire_signal_frame": 40}]}
    validate_events(ev)


# ------------------------------------------------------------------ segmentation
def test_shot_boundaries_detects_hard_cut():
    rng = np.random.default_rng(0)
    a = np.abs(rng.normal(size=256)).astype(np.float32); a /= np.linalg.norm(a)
    b = np.abs(rng.normal(size=256)).astype(np.float32); b[:128] *= 8; b /= np.linalg.norm(b)
    hists = np.stack([a] * 30 + [b] * 30)
    cuts = boundaries_from_hists(hists, threshold=0.1, min_len=5)
    assert cuts == [30]
    shots = shots_from_cuts(cuts, 60)
    assert [(s.start, s.end) for s in shots] == [(0, 30), (30, 60)]


def test_delivery_windows():
    shots = [Shot(0, 0, 100, "fpv"), Shot(1, 100, 200, "closeup"), Shot(2, 200, 800, "wide_field"),
             Shot(3, 800, 900, "fpv"), Shot(4, 900, 950, "closeup")]
    w = delivery_windows(shots, fps=25, min_fpv_s=1.5, max_window_s=12)
    assert [(x.start, x.end) for x in w] == [(0, 300), (800, 950)]
    assert w[0].fpv_end == 100


# ------------------------------------------------------------------ roles
def _synthetic_fpv():
    img = np.zeros((360, 640, 3), np.uint8)
    img[:] = (40, 160, 40)                      # green grass (BGR)
    pts = np.array([[300, 60], [340, 60], [380, 360], [260, 360]])
    import cv2
    cv2.fillPoly(img, [pts], (120, 180, 210))  # beige pitch strip
    return img


def test_find_pitch_on_synthetic_frame():
    p = find_pitch(_synthetic_fpv())
    assert p is not None
    assert p.top < 80 and p.bottom > 340
    assert abs(p.cx(200) - 320) < 10


def test_geometry_prior_far_end_is_striker_or_keeper():
    p = Pitch(top=60, bottom=360, cx_coef=np.array([0.0, 320.0]), hw_coef=np.array([0.2, 8.0]), area_frac=.1,
              score=1.0)
    striker_box = np.array([310, 30, 330, 80])     # feet just below far end
    pr = geometry_prior(striker_box, p, 360)
    assert ROLES[int(np.argmax(pr))] in ("striker", "wicketkeeper")
    fielder = np.array([20, 150, 30, 170])
    assert ROLES[int(np.argmax(geometry_prior(fielder, p, 360)))] == "other"


def test_hungarian_one_striker_per_frame():
    s = ROLES.index("striker")
    probs = np.full((3, 5), 0.05)
    probs[:, s] = 0.8                            # everyone looks like the striker
    probs[1, ROLES.index("wicketkeeper")] = 0.6
    role, conf = assign_frame(probs)
    assert (role == s).sum() == 1


def test_temporal_vote_stabilises_flicker():
    s, k = ROLES.index("striker"), ROLES.index("wicketkeeper")
    frames = []
    for t in range(10):
        p = np.full((1, 5), 0.05)
        p[0, s if t != 5 else k] = 0.8           # one flickering frame
        frames.append({"tracks": [7], "det_probs": np.full((1, 5), 0.2), "geo_probs": p})
    refine_shot(frames, "geo_temp")
    assert all(int(f["role"][0]) == s for f in frames)
    frames2 = [dict(f) for f in frames]
    refine_shot(frames2, "geo")
    assert int(frames2[5]["role"][0]) == k       # without voting the flicker survives


# ------------------------------------------------------------------ gestures / outcomes
def _pose(lw, rw, lk=(-0.3, 1.6), rk=(0.3, 1.6)):
    k = np.zeros((17, 3)); k[:, 2] = 1.0
    k[0, :2] = (0, -1.5)                     # nose
    k[5, :2], k[6, :2] = (-0.5, -1.0), (0.5, -1.0)  # shoulders
    k[7, :2], k[8, :2] = (-0.9, -0.5), (0.9, -0.5)  # elbows
    k[11, :2], k[12, :2] = (-0.3, 0), (0.3, 0)       # hips
    k[13, :2], k[14, :2] = lk, rk
    k[9, :2], k[10, :2] = lw, rw
    return k


def test_rule_six_and_wide():
    six = frame_scores(_pose((-0.3, -2.3), (0.3, -2.3)))
    assert GESTURES[int(np.argmax(six))] == "six"
    wide = frame_scores(_pose((-2.0, -1.0), (2.0, -1.0)))
    assert GESTURES[int(np.argmax(wide))] == "wide"


def test_sequence_and_outcome_mapping():
    seq = [_pose((-0.3, -2.3), (0.3, -2.3))] * 10
    gp, idx = classify_sequence(seq, fps=12.5)
    assert GESTURES[int(np.argmax(gp))] == "six" and idx is not None
    op = gesture_to_outcome_probs(gp)
    outcome, conf, _ = combine(op, None)
    assert outcome == "boundary_six" and to_three_class(outcome) == "boundary"
    empty, idx = classify_sequence([None] * 5, fps=12.5)
    assert GESTURES[int(np.argmax(empty))] == "none" and idx is None


def test_normalise_rejects_missing_torso():
    k = np.zeros((17, 3))
    assert normalise(k) is None


def test_weighted_lr_is_video_only_at_zero():
    import pytest

    pytest.importorskip("sklearn")
    from cricketcv.activity.outcome import LogFusion, weighted_lr

    v, p = np.array([[.6, .1, .1, .1, .1]]), np.array([[.1, .6, .1, .1, .1]])
    X = np.hstack([v, p])
    assert np.allclose(LogFusion(weighted_lr(0.0)).predict_proba(X), v, atol=1e-3)
    q = v * p ** 0.5
    assert np.allclose(LogFusion(weighted_lr(0.5)).predict_proba(X), q / q.sum(), atol=1e-2)


def test_class_weights_ignore_absent_classes():
    import importlib.util
    from collections import Counter
    from pathlib import Path

    import pytest

    pytest.importorskip("torch")
    s = importlib.util.spec_from_file_location("tp", Path(__file__).parents[1] / "scripts/train_pose.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    w = m.class_weights(Counter({0: 1800, 1: 100, 2: 20}))
    assert (w[3:] == 0).all() and w[2] > w[1] > w[0] > 0
