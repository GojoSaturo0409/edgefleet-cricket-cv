#!/usr/bin/env python
"""Pack cached training clips (2.4 MB .npy each) as one JPEG per clip (~0.2 MB), so that a slow disk can feed several training jobs.

Normal train windows keep one variant, the other classes three; val and test keep the unjittered clip. train_video.py reads the
packed clips when they exist.
python scripts/pack_clips.py --labels windows.csv --src CLIP_CACHE --out PACKED --workers 8
"""
import argparse
import csv
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np


def one(a) -> int:
    src, dst = a
    if dst.exists() or not src.exists():
        return int(dst.exists())
    c = np.load(src)
    tmp = dst.with_name(dst.stem + ".tmp.jpg")
    cv2.imwrite(str(tmp), c.reshape(-1, c.shape[2], 3)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    tmp.rename(dst)
    return 1


def main() -> None:
    ap = argparse.ArgumentParser()
    for x in ("labels", "src", "out"):
        ap.add_argument(f"--{x}", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for r in csv.DictReader(open(a.labels)):
        if r["label"] in ("wicket", "no_ball") or (r["split"] != "train" and r.get("label_source") == "unlabelled" and r["split"] == "val"):
            continue
        for v in range(3 if r["split"] == "train" and r["label"] != "normal" else 1):
            n = f"{r['match_id']}_{int(r['delivery_id']):04d}_m{v}"
            jobs.append(((a.src / f"{n}.npy").resolve(), a.out / f"{n}.jpg"))
    jobs.sort(key=lambda j: j[0].stat().st_ino if j[0].exists() else 0)   # close to disk order
    with Pool(a.workers) as p:
        ok = 0
        for i, n in enumerate(p.imap(one, jobs, chunksize=8)):
            ok += n
            if i % 2000 == 0:
                print(i, "of", len(jobs), flush=True)
    print(f"packed {ok} of {len(jobs)}")


if __name__ == "__main__":
    main()
