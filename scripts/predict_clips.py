#!/usr/bin/env python
"""Predictions of trained video or umpire-signal models for another set of labelled windows -> <run>/pred_<name>.csv.

Same columns as the pred_val.csv written at training time, with each model's own temperature.
python scripts/predict_clips.py --labels val2.csv --clips packed/ --runs $RUNS/video/r7/seed* --name val2
python scripts/predict_clips.py --labels val2.csv --poses pose_seq/ --runs $RUNS/pose/main/seed* --name val2
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cricketcv import OUTCOMES  # noqa: E402
from cricketcv.activity.video_model import MEAN, STD  # noqa: E402


def read_clip(f: Path) -> torch.Tensor:
    im = cv2.imread(str(f))[:, :, ::-1]
    return torch.from_numpy(im.reshape(-1, im.shape[1], im.shape[1], 3).copy())


def video(runs: list[Path], files: list[Path], device: str, batch: int = 16, threads: int = 2) -> list[np.ndarray]:
    """Every clip is decoded once and goes through all models; normalisation (as in to_tensor) runs on the GPU."""
    from concurrent.futures import ThreadPoolExecutor

    from transformers import VideoMAEForVideoClassification

    meta = [json.loads((r / "meta.json").read_text()) for r in runs]
    assert all(m["labels"] == list(OUTCOMES) for m in meta)
    models = [VideoMAEForVideoClassification.from_pretrained(r).to(device).eval() for r in runs]
    out = [[] for _ in runs]
    mean, std = (torch.tensor(v, device=device).view(1, 1, 3, 1, 1) for v in (MEAN, STD))
    load = lambda i: torch.stack([read_clip(f) for f in files[i:i + batch]])  # noqa: E731
    todo = list(range(0, len(files), batch))
    with ThreadPoolExecutor(threads) as pool, torch.no_grad(), torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        ahead = [pool.submit(load, i) for i in todo[:4]]
        for n in range(len(todo)):
            x = ahead.pop(0).result().to(device)
            if n + 4 < len(todo):
                ahead.append(pool.submit(load, todo[n + 4]))
            x = (x.permute(0, 1, 4, 2, 3).float() / 255 - mean) / std
            for m, o in zip(models, out):
                o.append(m(pixel_values=x).logits.float().cpu())
    return [torch.softmax(torch.cat(o) / m["temperature"], -1).numpy() for o, m in zip(out, meta)]


def pose(run: Path, files: list[Path], device: str) -> np.ndarray:
    from omegaconf import OmegaConf
    from train_pose import D_IN, build_model, feats, gesture_to_outcome_probs, predict

    cfg = OmegaConf.create(json.loads((run / "meta.json").read_text())["cfg"])
    model = build_model(cfg, D_IN).to(device)
    model.load_state_dict(torch.load(run / "pose_gru.pt", map_location=device, weights_only=True))
    kp = [np.load(f)["kp"] for f in files]
    P = predict(model, [(feats(k if len(k) else np.zeros((1, 17, 3), np.float32)), 0) for k in kp], cfg, device)
    return np.array([gesture_to_outcome_probs(p) for p in P])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--clips", type=Path)
    ap.add_argument("--poses", type=Path)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--variant", default="m0", help="p0..p3: shifted clips of phase_clips.py")
    a = ap.parse_args()
    rows, files = [], []
    for r in csv.DictReader(open(a.labels)):
        stem = f"{r['match_id']}_{int(r['delivery_id']):04d}"
        f = a.clips / f"{stem}_{a.variant}.jpg" if a.clips else a.poses / f"{stem}.npz"
        if r["label"] in OUTCOMES and r["label_source"] != "unlabelled" and f.exists():
            rows.append(r)
            files.append(f)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    preds = video(a.runs, files, device) if a.clips else [pose(r, files, device) for r in a.runs]
    for run, P in zip(a.runs, preds):
        with open(run / f"pred_{a.name}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["match_id", "delivery_id", "label", *[f"p_{o}" for o in OUTCOMES]])
            w.writerows([r["match_id"], r["delivery_id"], r["label"], *np.round(p, 5)] for r, p in zip(rows, P))
        print(run, len(rows), flush=True)


if __name__ == "__main__":
    main()
