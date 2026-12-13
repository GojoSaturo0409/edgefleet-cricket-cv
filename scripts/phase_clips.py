#!/usr/bin/env python
"""Model clips of labelled val windows with all frames shifted inside their segments, one packed JPEG per phase (<match>_<id>_p<k>.jpg).

A knee tap lasts about a second; one clip has a frame only every 0.8 s or so after the ball. See LegByeModel.phases.
python scripts/phase_clips.py --labels val2_x.csv --data $D --out $D/phases --workers 20
"""
import argparse
import csv
import sys
from itertools import groupby
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cricketcv import OUTCOMES  # noqa: E402
from cricketcv.activity.video_model import mask_resize, read_frames, sample_indices  # noqa: E402

PHASES = (0.125, 0.375, 0.625, 0.875)


def work(job) -> int:
    rows, data, out, box = job
    for r in rows:
        stem = f"{r['match_id']}_{int(r['delivery_id']):04d}"
        dst = [out / f"{stem}_p{k}.jpg" for k in range(len(PHASES))]
        if all(d.exists() for d in dst):
            continue
        idx = [sample_indices(int(r["start_frame"]), int(r["fpv_end"]), int(r["end_frame"]), phase=p) for p in PHASES]
        uniq = np.unique(np.concatenate(idx))
        c = mask_resize(read_frames(data / "raw" / f"{r['match_id']}.mp4", uniq), box)
        for i, d in zip(idx, dst):
            x = c[np.searchsorted(uniq, i)]
            tmp = d.with_suffix(".tmp.jpg")
            cv2.imwrite(str(tmp), x.reshape(-1, x.shape[2], 3)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
            tmp.rename(d)
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    for x in ("labels", "data", "out"):
        ap.add_argument(f"--{x}", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    R = [r for r in csv.DictReader(open(a.labels)) if r["split"] == a.split and r["label"] in OUTCOMES and r["label_source"] != "unlabelled"]
    boxes = {}
    for m in {r["match_id"] for r in R}:
        for x in csv.DictReader(open(a.data / "weak_labels" / f"{m}.csv")):
            if x.get("scorebug_box"):
                boxes[m] = tuple(int(v) for v in x["scorebug_box"].split(","))
                break
    jobs = []
    for m, g in groupby(sorted(R, key=lambda r: (r["match_id"], int(r["start_frame"]))), key=lambda r: r["match_id"]):
        g = list(g)
        jobs += [(g[i:i + 10], a.data, a.out, boxes.get(m)) for i in range(0, len(g), 10)]
    n = 0
    with Pool(a.workers, maxtasksperchild=3) as p:
        for i, k in enumerate(p.imap_unordered(work, jobs)):
            n += k
            if i % 20 == 0:
                print(f"{n}/{len(R)}", flush=True)
    print(f"PHASES DONE {n} windows", flush=True)


if __name__ == "__main__":
    main()
