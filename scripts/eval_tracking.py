#!/usr/bin/env python
"""Tracking metrics on hand-corrected TEST clips -> eval/tracking_metrics.json.

GT: data/labels/gt_tracks/<clip>.json (tools/annotation/make_track_pack.py; sparse: every `stride`-th frame).
The evaluated tracker runs densely over the whole clip exactly as in the pipeline (tracks reset at shot cuts from
the segmentation cache); predictions are scored on the GT frames only. MOTA / IDSW / IDF1 from
cricketcv.tracking.metrics (CLEAR-MOT and Ristani et al. definitions, IoU >= 0.5). HOTA is not computed (cut-line).

python scripts/eval_tracking.py --data $DATA [--tag botsort_reid] [key=value overrides of configs/infer.yaml]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cricketcv.config import load_config, seed_everything  # noqa: E402
from cricketcv.tracking.metrics import clear_mot, identity  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--config", default=str(ROOT / "configs/infer.yaml"))
    ap.add_argument("--tag", default="default")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    seed_everything(cfg.seed)
    from cricketcv.detection.detector import PersonTracker

    d, t = cfg.detection, cfg.tracking
    clips = sorted((ROOT / "data/labels/gt_tracks").glob("*.json"))
    if not clips:
        sys.exit("no GT clips in data/labels/gt_tracks")
    res, agg_gt, agg_pr = {}, {}, {}
    for cp in clips:
        g = json.loads(cp.read_text())
        tracker = PersonTracker(d.weights, t.tracker_cfg, d.imgsz, d.conf, d.iou, d.half, cfg.device, d.role_classes)
        seg_p = a.data / "seg" / f"{g['match']}.json"
        cuts = {s["start"] for s in json.loads(seg_p.read_text())["shots"]} if seg_p.exists() else set()
        gt = {int(f): ([b[0] for b in bs], np.array([b[1:] for b in bs], float).reshape(-1, 4))
              for f, bs in g["frames"].items()}
        pred = {}
        cap = cv2.VideoCapture(str(a.data / "raw" / f"{g['match']}.mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, g["start_frame"])
        for f in range(g["start_frame"], g["start_frame"] + g["n_frames"]):
            ok, img = cap.read()
            if not ok:
                break
            if t.reset_on_shot and f in cuts:
                tracker.reset()
            det = tracker(img)
            if f in gt:
                pred[f] = (det.track_id.tolist(), det.xyxy)
        cap.release()
        m = clear_mot(gt, pred) | identity(gt, pred)
        res[g["clip"]] = m
        print(g["clip"], {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}, flush=True)
        # Pool clips for the headline number: namespace IDs per clip so they never collide.
        for f, (ids, b) in gt.items():
            agg_gt[(g["clip"], f)] = ([f"{g['clip']}:{i}" for i in ids], b)
        for f, (ids, b) in pred.items():
            agg_pr[(g["clip"], f)] = ([f"{g['clip']}:{i}" for i in ids], b)
    overall = clear_mot(agg_gt, agg_pr) | identity(agg_gt, agg_pr)
    out_p = ROOT / "eval/tracking_metrics.json"
    allres = json.loads(out_p.read_text()) if out_p.exists() else {}
    allres[a.tag] = {"tracker_cfg": t.tracker_cfg, "weights": d.weights, "overall": overall, "per_clip": res}
    out_p.parent.mkdir(exist_ok=True)
    out_p.write_text(json.dumps(allres, indent=2))
    print("overall", overall)


if __name__ == "__main__":
    main()
