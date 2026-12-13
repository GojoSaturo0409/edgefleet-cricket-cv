#!/usr/bin/env python
"""Role-refinement ablation on person-checked TEST frames -> eval/role_ablation.csv (+ eval/role_metrics_<tag>.json).

Ground truth: $DATA/persons/labels/test/<match>_<frame>.txt for frames listed in $DATA/persons/verified.txt
(corrected in tools/annotation/make_role_pack.py). For every GT frame we re-run detection+tracking over its shot
(capped to +-context frames) so the temporal vote has real track history, then apply refine_shot() in each mode:
  det       detector class argmax only (with COCO weights this is "everyone is other")
  geo       detector x pitch-geometry prior, per-frame Hungarian
  geo_temp  + per-track temporal vote
Matching: Hungarian on IoU >= 0.5 between predicted and GT boxes; a matched pair counts as TP for the GT role iff
the roles agree. Unmatched predictions are FP for their role, unmatched GT are FN. Per-role P/R/F1 + macro-F1 over
the four non-'other' roles (and over all five).

python scripts/eval_roles.py --data $DATA --tag coco      [key=value overrides of configs/infer.yaml]
python scripts/eval_roles.py --data $DATA --tag finetuned detection.weights=$WEIGHTS/role_detector.pt detection.role_classes=true
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cricketcv import ROLES  # noqa: E402
from cricketcv.config import load_config, seed_everything  # noqa: E402
from cricketcv.roles.assign import refine_shot  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODES = ["det", "geo", "geo_temp", "vote"]   # vote = track vote + one-per-role assignment without geometry (shipped)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def load_gt(path: Path, W: int, H: int) -> tuple[np.ndarray, np.ndarray]:
    rows = [list(map(float, l.split())) for l in path.read_text().splitlines() if l.strip()]
    if not rows:
        return np.zeros((0, 4)), np.zeros(0, int)
    r = np.array(rows)
    cx, cy, w, h = r[:, 1] * W, r[:, 2] * H, r[:, 3] * W, r[:, 4] * H
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1), r[:, 0].astype(int)


def score(pred_xyxy, pred_role, gt_xyxy, gt_role, tp, fp, fn, thr=0.5) -> None:
    iou = iou_matrix(pred_xyxy, gt_xyxy)
    mp, mg = set(), set()
    if iou.size:
        r, c = linear_sum_assignment(-iou)
        for i, j in zip(r, c):
            if iou[i, j] >= thr:
                mp.add(i); mg.add(j)
                if gt_role[j] < 0:      # person whose role the annotator could not tell: neither right nor wrong
                    continue
                if pred_role[i] == gt_role[j]:
                    tp[gt_role[j]] += 1
                else:
                    fp[pred_role[i]] += 1; fn[gt_role[j]] += 1
    for i in range(len(pred_xyxy)):
        if i not in mp:
            fp[pred_role[i]] += 1
    for j in range(len(gt_xyxy)):
        if j not in mg and gt_role[j] >= 0:
            fn[gt_role[j]] += 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--config", default=str(ROOT / "configs/infer.yaml"))
    ap.add_argument("--tag", required=True, help="row label, e.g. coco / finetuned")
    ap.add_argument("--split", default="test")
    ap.add_argument("--context", type=int, default=150, help="max frames of track history on each side")
    ap.add_argument("--marked", action="store_true", help="development: score on the marked val people in "
                    "data/labels/role_boxes_model.csv instead of verified test images (writes role_ablation_val.csv)")
    ap.add_argument("--dump", type=Path, help="pickle the per-frame detections of every scored shot")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    cfg.roles.use_geometry = True   # the ablation needs the prior; mode "vote" ignores it
    seed_everything(cfg.seed)
    from cricketcv.pipeline import Analyzer

    root = a.data / "persons"
    verified = set((root / "verified.txt").read_text().split()) if (root / "verified.txt").exists() else set()
    gt_frames = defaultdict(list)  # match -> [frame]
    marks = defaultdict(dict)
    if a.marked:
        a.split = "val"
        for r in csv.DictReader(open(ROOT / "data/labels/role_boxes_model.csv")):
            if r["split"] == "val":
                marks[r["image"]][int(r["box"])] = ROLES.index(r["role"]) if r["role"] in ROLES else -1
        verified = set(marks)
    for lab in sorted((root / "labels" / a.split).glob("*.txt")):
        if lab.stem not in verified:
            continue
        m, f = lab.stem.rsplit("_", 1)
        gt_frames[m].append(int(f))
    if not gt_frames:
        sys.exit(f"no verified {a.split} frames in {root}")

    an = Analyzer(cfg)
    tp = {m: defaultdict(int) for m in MODES}
    fp = {m: defaultdict(int) for m in MODES}
    fn = {m: defaultdict(int) for m in MODES}
    n_frames, dump = 0, []
    for match, frames in gt_frames.items():
        seg = json.loads((a.data / "seg" / f"{match}.json").read_text())
        shot_of = {}
        for s in seg["shots"]:
            for f in frames:
                if s["start"] <= f < s["end"]:
                    shot_of[f] = s
        by_shot = defaultdict(list)
        for f, s in shot_of.items():
            by_shot[s["shot_id"]].append(f)
        cap = cv2.VideoCapture(str(a.data / "raw" / f"{match}.mp4"))
        for sid, fs in by_shot.items():
            s = shot_of[fs[0]]
            lo, hi = max(s["start"], min(fs) - a.context), min(s["end"], max(fs) + a.context + 1)
            an.tracker.reset(); an.new_shot()
            cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
            recs, idx = [], {}
            for i in range(lo, hi):
                ok, frame = cap.read()
                if not ok:
                    break
                dets = an.tracker(frame)
                recs.append({"tracks": dets.track_id.tolist(), "xyxy": dets.xyxy, "det_probs": dets.role_probs,
                             "geo_probs": an.geo_probs(frame, dets, s["view"], i)})
                idx[i] = len(recs) - 1
                H, W = frame.shape[:2]
            if a.dump:
                dump.append({"match": match, "view": s["view"], "hw": (H, W), "recs": recs, "gt": {
                    idx[f]: (*load_gt(root / "labels" / a.split / f"{match}_{f:07d}.txt", W, H), marks[f"{match}_{f:07d}"])
                    for f in fs if f in idx}})
            for mode in MODES:
                rs = copy.deepcopy(recs)
                if mode == "vote":
                    for r in rs:
                        r["geo_probs"] = np.ones_like(r["det_probs"])
                refine_shot(rs, "geo_temp" if mode == "vote" else mode, cfg.roles.max_umpires)
                for f in fs:
                    if f not in idx:
                        continue
                    name = f"{match}_{f:07d}"
                    gx, gr = load_gt(root / "labels" / a.split / f"{name}.txt", W, H)
                    if a.marked:
                        gr = np.array([marks[name].get(i, -1) for i in range(len(gx))], int)
                    r = rs[idx[f]]
                    score(r["xyxy"], np.asarray(r["role"]), gx, gr, tp[mode], fp[mode], fn[mode])
            n_frames += sum(f in idx for f in fs)
            print(f"{match} shot {sid}: {len(fs)} GT frames ({hi - lo} decoded)", flush=True)
        cap.release()

    if a.dump:
        a.dump.write_bytes(pickle.dumps(dump))
    out_rows, metrics = [], {"tag": a.tag, "split": a.split, "frames": n_frames, "weights": cfg.detection.weights}
    for mode in MODES:
        per = {}
        for k, role in enumerate(ROLES):
            p = tp[mode][k] / max(tp[mode][k] + fp[mode][k], 1)
            r = tp[mode][k] / max(tp[mode][k] + fn[mode][k], 1)
            per[role] = {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9),
                         "support": tp[mode][k] + fn[mode][k]}
        key4 = [x for x in ROLES if x != "other"]
        row = {"detector": a.tag, "mode": mode, **{f"f1_{x}": round(per[x]["f1"], 4) for x in ROLES},
               "macro_f1_roles": round(float(np.mean([per[x]["f1"] for x in key4])), 4),
               "macro_f1_all": round(float(np.mean([per[x]["f1"] for x in ROLES])), 4), "frames": n_frames}
        out_rows.append(row)
        metrics[mode] = per
        print(row)
    ev = ROOT / "eval"
    ev.mkdir(exist_ok=True)
    sfx = "_val" if a.marked else ""
    (ev / f"role_metrics_{a.tag}{sfx}.json").write_text(json.dumps(metrics, indent=2))
    path = ev / f"role_ablation{sfx}.csv"
    old = [r for r in csv.DictReader(open(path))] if path.exists() else []
    old = [r for r in old if r["detector"] != a.tag]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(old + out_rows)


if __name__ == "__main__":
    main()
