#!/usr/bin/env python
"""Model-assisted person/role pre-labels for the detector dataset (YOLO format), split by match.

For each match with a segmentation cache ($DATA/seg/<match>.json): sample N frames from FPV shots (stratified
over the video) + M frames from other views, detect persons with COCO YOLO11x at 1280, assign roles with the
pitch-geometry prior + Hungarian assignment (FPV only; other views -> 'other'), and write

  $DATA/persons/images/<split>/<match>_<frame>.jpg
  $DATA/persons/labels/<split>/<match>_<frame>.txt      (class cx cy w h, normalised; classes = ROLES order)
  $DATA/persons/autolabel_meta.csv                       (per-frame stats, view, pitch score)

The human-correction tool (tools/annotation/role_review.html via make_role_pack.py) edits these labels.

python scripts/autolabel_persons.py --data $DATA --fpv-per-match 90 --other-per-match 20
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cricketcv import ROLES  # noqa: E402
from cricketcv.detection.detector import resolve_weights  # noqa: E402
from cricketcv.roles.assign import assign_frame  # noqa: E402
from cricketcv.roles.geometry import geometry_prior  # noqa: E402
from cricketcv.roles.pitch import find_pitch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def sample_frames(seg: dict, n_fpv: int, n_other: int, rng: np.random.Generator) -> list[tuple[int, str]]:
    fpv, other = [], []
    for s in seg["shots"]:
        L = s["end"] - s["start"]
        if L < 10:
            continue
        if s["view"] == "fpv":
            # 2 frames per FPV shot: run-up (players set) and just after release
            fpv += [(s["start"] + int(0.35 * L), "fpv"), (s["start"] + int(0.75 * L), "fpv")]
        elif s["view"] in ("wide_field", "closeup"):
            other.append((s["start"] + L // 2, s["view"]))
    pick = lambda xs, n: [xs[i] for i in sorted(rng.choice(len(xs), min(n, len(xs)), replace=False))] if xs else []  # noqa: E731
    return pick(fpv, n_fpv) + pick(other, n_other)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--weights", default="yolo11x.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--fpv-per-match", type=int, default=90)
    ap.add_argument("--other-per-match", type=int, default=20)
    ap.add_argument("--matches", help="comma-separated subset")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    from ultralytics import YOLO

    model = YOLO(resolve_weights(a.weights))
    rng = np.random.default_rng(a.seed)
    sources = {r["match_id"]: r for r in csv.DictReader(open(ROOT / "data" / "sources.csv"))}
    keep = set(a.matches.split(",")) if a.matches else None
    out = a.data / "persons"
    meta_rows = []
    for seg_path in sorted((a.data / "seg").glob("*.json")):
        mid = seg_path.stem
        if keep and mid not in keep or mid not in sources:
            continue
        split = sources[mid]["split"]
        seg = json.loads(seg_path.read_text())
        frames = sample_frames(seg, a.fpv_per_match, a.other_per_match, rng)
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(a.data / "raw" / f"{mid}.mp4"))
        for fi, view in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, img = cap.read()
            if not ok:
                continue
            H, W = img.shape[:2]
            r = model(img, imgsz=a.imgsz, conf=0.25, classes=[0], device=a.device, half=True, verbose=False)[0]
            xyxy = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
            pitch_score = 0.0
            if view == "fpv" and len(xyxy):
                s = 640 / W
                p = find_pitch(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
                if p is not None:
                    p.top, p.bottom = p.top / s, p.bottom / s
                    p.cx_coef = np.array([p.cx_coef[0], p.cx_coef[1] / s])
                    p.hw_coef = np.array([p.hw_coef[0], p.hw_coef[1] / s])
                    pitch_score = p.score
                probs = np.stack([geometry_prior(b, p, H) for b in xyxy])
                roles, _ = assign_frame(probs)
            else:
                roles = np.full(len(xyxy), ROLES.index("other"))
            name = f"{mid}_{fi:07d}"
            cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            with open(out / "labels" / split / f"{name}.txt", "w") as f:
                for (x1, y1, x2, y2), c in zip(xyxy, roles):
                    f.write(f"{int(c)} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} "
                            f"{(y2 - y1) / H:.6f}\n")
            meta_rows.append([name, mid, split, fi, view, len(xyxy), round(pitch_score, 3),
                              *[int((roles == k).sum()) for k in range(len(ROLES))]])
        cap.release()
        print(f"{mid} ({split}): {len(frames)} frames", flush=True)
    meta = out / "autolabel_meta.csv"
    new = not meta.exists()
    with open(meta, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["image", "match_id", "split", "frame", "view", "n_persons", "pitch_score", *ROLES])
        w.writerows(meta_rows)
    (out / "dataset.yaml").write_text(
        f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names: {json.dumps({i: r for i, r in enumerate(ROLES)})}\n")
    print("done", len(meta_rows), "images")


if __name__ == "__main__":
    main()
