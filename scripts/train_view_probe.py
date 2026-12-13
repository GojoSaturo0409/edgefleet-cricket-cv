#!/usr/bin/env python
"""Train the DINOv2 linear-probe view classifier.

Labels (frame-level), concatenated:
  * reviewed labels  --labels CSV with columns match_id,frame,view   (from tools/annotation review packs)
  * pseudo labels  heuristic views from the segmentation cache ($DATA/seg/<match>.json): the middle frames of
                   long, confidently-labelled shots (view_conf >= --min-conf). Used for TRAIN matches only.
Model selection (C) on VAL matches; human labels are preferred for val, pseudo-labels are the fallback (and the
metric is then reported as "agreement with heuristic", not accuracy). Test matches are never touched.

python scripts/train_view_probe.py --data $DATA --out $WEIGHTS/view_probe.pt [--labels data/labels/views.csv]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cricketcv import VIEWS  # noqa: E402
from cricketcv.config import seed_everything  # noqa: E402
from cricketcv.segmentation.view_probe import DinoFeatures  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def splits() -> dict[str, str]:
    return {r["match_id"]: r["split"] for r in csv.DictReader(open(ROOT / "data/sources.csv"))}


def pseudo_labels(data: Path, match: str, min_conf: float, per_shot: int, min_len_s: float) -> list[tuple]:
    p = data / "seg" / f"{match}.json"
    if not p.exists():
        return []
    j = json.loads(p.read_text())
    fps = j["fps"]
    out = []
    for s in j["shots"]:
        if s["view"] not in VIEWS or s["view_conf"] < min_conf or (s["end"] - s["start"]) < min_len_s * fps:
            continue
        for k in range(per_shot):
            f = s["start"] + int((k + 1) * (s["end"] - s["start"]) / (per_shot + 1))
            out.append((match, f, s["view"], "pseudo"))
    return out


def grab(video: Path, frames: list[int], w: int, h: int) -> dict[int, np.ndarray]:
    cap, out = cv2.VideoCapture(str(video)), {}
    for f in sorted(set(frames)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if ok:  # same input domain as pass 1 of the pipeline (ffmpeg-downscaled small frames)
            out[f] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    cap.release()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--labels", type=Path, default=None)
    ap.add_argument("--backbone", default="facebook/dinov2-small")
    ap.add_argument("--min-conf", type=float, default=0.8)
    ap.add_argument("--per-shot", type=int, default=2)
    ap.add_argument("--min-len-s", type=float, default=1.5)
    ap.add_argument("--max-per-class-match", type=int, default=150)
    ap.add_argument("--small", default="256x144")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    seed_everything(a.seed)
    rng = random.Random(a.seed)
    sp = splits()
    W, H = map(int, a.small.split("x"))

    human = []
    if a.labels and a.labels.exists():
        human = [(r["match_id"], int(r["frame"]), r["view"], "human") for r in csv.DictReader(open(a.labels))
                 if r["view"] in VIEWS]
    human_val = [x for x in human if sp.get(x[0]) == "val"]
    rows = [x for x in human if sp.get(x[0]) == "train"]
    for m, s in sp.items():
        if s == "test":
            continue
        if s == "val" and human_val:
            continue
        pl = pseudo_labels(a.data, m, a.min_conf, a.per_shot, a.min_len_s)
        by = defaultdict(list)
        for x in pl:
            by[x[2]].append(x)
        for v, xs in by.items():  # cap so long matches / dominant views don't swamp the probe
            rng.shuffle(xs)
            rows += xs[: a.max_per_class_match]
    rows += human_val
    print("label counts:", Counter((sp[m], v, src) for m, _, v, src in rows))

    feat = DinoFeatures(a.backbone)
    by_match = defaultdict(list)
    for r in rows:
        by_match[r[0]].append(r)
    X, y, split, src = [], [], [], []
    for m, rs in by_match.items():
        video = a.data / "raw" / f"{m}.mp4"
        if not video.exists():
            continue
        imgs = grab(video, [r[1] for r in rs], W, H)
        keep = [r for r in rs if r[1] in imgs]
        for i in range(0, len(keep), 64):
            chunk = keep[i:i + 64]
            X.append(feat([imgs[r[1]] for r in chunk]))
            y += [VIEWS.index(r[2]) for r in chunk]
            split += [sp[m]] * len(chunk)
            src += [r[3] for r in chunk]
        print(f"features {m}: {len(keep)}", flush=True)
    X, y, split = np.concatenate(X), np.array(y), np.array(split)
    tr, va = split == "train", split == "val"
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Z = (X - mu) / sd

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, f1_score

    best = None
    for C in [0.01, 0.03, 0.1, 0.3, 1.0]:
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Z[tr], y[tr])
        f1 = f1_score(y[va], clf.predict(Z[va]), average="macro") if va.any() else 0.0
        print(f"C={C}: val macro-F1 {f1:.3f}")
        if best is None or f1 > best[0]:
            best = (f1, C, clf)
    f1, C, clf = best
    # Expand the head to all VIEWS (classes absent from training get a -inf-like bias).
    Wfull = np.zeros((len(VIEWS), Z.shape[1]), np.float32)
    bfull = np.full(len(VIEWS), -30.0, np.float32)
    if len(clf.classes_) > 2:
        for k, c in enumerate(clf.classes_):
            Wfull[c], bfull[c] = clf.coef_[k], clf.intercept_[k]
    else:  # binary sklearn head: logit(class1) = coef.z + b vs 0 for class0
        c0, c1 = clf.classes_
        Wfull[c0], bfull[c0] = 0.0, 0.0
        Wfull[c1], bfull[c1] = clf.coef_[0], clf.intercept_[0]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"W": Wfull, "b": bfull, "mu": mu.astype(np.float32), "sd": sd.astype(np.float32),
                "views": VIEWS, "backbone": a.backbone, "C": C}, a.out)
    val_src = "human" if human_val else "pseudo (agreement with heuristic)"
    rep = classification_report(y[va], clf.predict(Z[va]), labels=list(clf.classes_),
                                target_names=[VIEWS[c] for c in clf.classes_], output_dict=True, zero_division=0) \
        if va.any() else {}
    metrics = {"C": C, "val_macro_f1": f1, "val_labels": val_src, "n_train": int(tr.sum()), "n_val": int(va.sum()),
               "report": rep}
    (ROOT / "eval").mkdir(exist_ok=True)
    (ROOT / "eval" / "view_probe_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "report"}, indent=2))


if __name__ == "__main__":
    main()
