#!/usr/bin/env python
"""Umpire keypoint sequences for every labelled delivery window (input of the learned C2 stream).

For each window: frames after the FPV shot (follow-up, where the umpire signals), every `stride` frames; the
umpire candidate is the largest well-framed person (as in the pipeline). Saves normalised COCO-17 keypoints
(T,17,3) + frame indices to $DATA/pose_seq/<match>_<delivery>.npz.  Also converts SNOW umpire images into
single-frame sequences ($DATA/pose_seq_snow/*.npz) for pretraining.

python scripts/extract_pose_sequences.py --labels $DATA/labels/windows.csv --data $DATA [--snow $DATA/public/snow]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cricketcv.activity.pose_rules import normalise  # noqa: E402
from cricketcv.detection.detector import resolve_weights  # noqa: E402

SNOW_MAP = {"six": "six", "wide": "wide", "no_ball": "no_ball", "noball": "no_ball", "no ball": "no_ball",
            "out": "out", "no_action": "none", "noaction": "none", "no action": "none"}


def best_person(model, img, min_h_frac=0.3, device="cuda:0", imgsz=640):
    r = model(img, imgsz=imgsz, conf=0.3, classes=[0], device=device, half=True, verbose=False)[0]
    if r.keypoints is None or len(r.boxes) == 0:
        return None
    xyxy = r.boxes.xyxy.cpu().numpy()
    h = xyxy[:, 3] - xyxy[:, 1]
    i = int(np.argmax(h))
    if h[i] < min_h_frac * img.shape[0]:
        return None
    return np.concatenate([r.keypoints.xy[i].cpu().numpy(), r.keypoints.conf[i].cpu().numpy()[:, None]], 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="*", default=[])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--snow", type=Path)
    ap.add_argument("--stride", type=int, default=3, help="keep = configs/infer.yaml activity.pose_stride")
    ap.add_argument("--imgsz", type=int, default=640, help="keep = configs/infer.yaml activity.pose_imgsz")
    ap.add_argument("--shard", default="0/1", help="i/n: process matches with index %% n == i (multi-GPU)")
    ap.add_argument("--weights", default="yolo11m-pose.pt")
    a = ap.parse_args()
    from ultralytics import YOLO

    model = YOLO(resolve_weights(a.weights))
    out = a.data / "pose_seq"
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for p in a.labels for r in csv.DictReader(open(p))]
    rows.sort(key=lambda r: (r["match_id"], int(r["start_frame"])))
    si, sn = map(int, a.shard.split("/"))
    ms = sorted({r["match_id"] for r in rows})
    rows = [r for r in rows if ms.index(r["match_id"]) % sn == si]
    cap, cur = None, None
    for r in rows:
        f = out / f"{r['match_id']}_{int(r['delivery_id']):04d}.npz"
        if f.exists():
            continue
        if r["match_id"] != cur:
            cap = cv2.VideoCapture(str(a.data / "raw" / f"{r['match_id']}.mp4"))
            cur = r["match_id"]
        s, e = int(r["fpv_end"]), int(r["end_frame"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, s)
        kps, idx = [], []
        for i in range(s, e):
            ok = cap.grab()
            if not ok:
                break
            if (i - s) % a.stride:
                continue
            ok, img = cap.retrieve()
            kp = best_person(model, img, imgsz=a.imgsz) if ok else None
            k = normalise(kp) if kp is not None else None
            kps.append(k if k is not None else np.zeros((17, 3)))
            idx.append(i)
        np.savez_compressed(f, kp=np.asarray(kps, np.float32).reshape(-1, 17, 3), frames=np.asarray(idx))
    print("windows done:", len(rows), flush=True)

    if a.snow and si == 0:
        so = a.data / "pose_seq_snow"
        so.mkdir(parents=True, exist_ok=True)
        n = 0
        for p in a.snow.rglob("*"):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            # Class is in the file name (umpire_poses_train/model2_train/sixes_57.jpg); folders only give the split.
            name = p.stem.lower().replace("_", " ")
            cls = next((v for k, v in SNOW_MAP.items() if name.startswith(k.replace("_", " "))), None)
            if cls is None:
                continue
            img = cv2.imread(str(p))
            if img is None:
                continue
            kp = best_person(model, img, min_h_frac=0.2, imgsz=a.imgsz)
            k = normalise(kp) if kp is not None else None
            if k is None:
                continue
            split = "test" if "test" in str(p).lower() else "train"
            np.savez_compressed(so / f"{split}_{cls}_{n:05d}.npz", kp=k[None].astype(np.float32), label=cls)
            n += 1
        print("snow images ->", n, flush=True)
        if n == 0:
            sys.exit(f"no usable SNOW images under {a.snow}")


if __name__ == "__main__":
    main()
